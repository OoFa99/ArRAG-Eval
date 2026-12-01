from collections.abc import Iterator
from itertools import chain
import re
from typing import List

import numpy as np

from src.retrieval.embedding_inputs import EmbeddingInputs, EmbeddingRole


CHUNKING_FORMATS = {
    "fixed": "section-aware-fixed-words-v1",
    "sentence": "section-paragraph-sentences-words-v1",
    "semantic": "section-paragraph-semantic-words-v1",
}
SEMANTIC_SIMILARITY_THRESHOLD = 0.72
_WORD = re.compile(r"\S+")
_PARAGRAPH_BREAK = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
_SENTENCE_END = re.compile(r"""[.!?؟]+["'»”’\)\]]*(?=\s|$)|\r?\n""")
Span = tuple[int, int]


def validate_chunk_window(chunk_size: int, overlap: int) -> None:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Expected 0 <= overlap < chunk_size")


def _fixed_word_spans(text: str, start: int, end: int, chunk_size: int, overlap: int) -> Iterator[Span]:
    words = list(_WORD.finditer(text, start, end))
    for i in range(0, len(words), chunk_size - overlap):
        yield words[i].start(), words[min(i + chunk_size, len(words)) - 1].end()


def _sentence_spans(text: str, start: int, end: int, chunk_size: int, overlap: int) -> Iterator[Span]:
    boundaries = chain((match.end() for match in _SENTENCE_END.finditer(text, start, end)), (end,))
    for boundary in boundaries:
        raw = text[start:boundary]
        sentence = raw.strip()
        if sentence:
            left = start + len(raw) - len(raw.lstrip())
            right = left + len(sentence)
            if len(sentence.split()) <= chunk_size:
                yield left, right
            else:
                yield from _fixed_word_spans(text, left, right, chunk_size, overlap)
        start = boundary


def fit_embedding_spans(
    text: str, start: int, end: int, inputs: EmbeddingInputs, role: EmbeddingRole, *, normalize=None,
) -> Iterator[tuple[int, int, str]]:
    """Split oversized inputs at source boundaries and measure each piece again."""
    raw = text[start:end]
    original = raw.strip()
    start += len(raw) - len(raw.lstrip())
    end = start + len(original)
    prepared = normalize(original) if normalize is not None else original
    if not prepared:
        return
    if inputs.count_tokens([prepared], role)[0] <= inputs.max_tokens:
        yield start, end, prepared
        return
    if end - start == 1:
        raise ValueError(f"A single character and the embedding prompt exceed the {inputs.max_tokens}-token limit.")

    middle = (start + end) // 2
    sentence_ends = (match.end() for match in _SENTENCE_END.finditer(text, start, end) if match.end() < end)
    split = min(sentence_ends, key=lambda offset: abs(offset - middle), default=None)
    if split is None:
        word_ends = (match.end() for match in _WORD.finditer(text, start, end) if match.end() < end)
        split = min(word_ends, key=lambda offset: abs(offset - middle), default=middle)

    yield from fit_embedding_spans(text, start, split, inputs, role, normalize=normalize)
    yield from fit_embedding_spans(text, split, end, inputs, role, normalize=normalize)


def _adjacent_similarities(embeddings) -> Iterator[float]:
    for first, second in zip(embeddings[:-1], embeddings[1:]):
        yield float(np.dot(first, second))


def _semantic_spans(text: str, sentences: list[Span], chunk_size: int, encoder, embedding_inputs) -> Iterator[Span]:
    if len(sentences) < 2:
        yield from sentences
        return

    fragments = [text[start:end] for start, end in sentences]
    embeddings = (
        embedding_inputs.encode(fragments, "query") if embedding_inputs is not None
        else encoder.encode(fragments, normalize_embeddings=True)
    )
    similarities = _adjacent_similarities(embeddings)
    start, end = sentences[0]
    word_count = len(fragments[0].split())
    for (next_start, next_end), fragment, similarity in zip(sentences[1:], fragments[1:], similarities, strict=True):
        next_words = len(fragment.split())
        if (
            next_start < end or word_count + next_words > chunk_size
            or similarity < SEMANTIC_SIMILARITY_THRESHOLD
        ):
            yield start, end
            start = next_start
            word_count = 0
        end = next_end
        word_count += next_words
    yield start, end


def chunk_spans(
    text: str, start: int, end: int, *, strategy: str, chunk_size: int, overlap: int, encoder=None,
    embedding_inputs: EmbeddingInputs | None = None,
) -> Iterator[Span]:
    """Split a section into source spans with the selected, validated chunk recipe."""
    if strategy == "fixed":
        yield from _fixed_word_spans(text, start, end, chunk_size, overlap)
        return

    paragraph_ends = chain(((match.start(), match.end()) for match in _PARAGRAPH_BREAK.finditer(text, start, end)),
                           ((end, end),))
    for paragraph_end, next_start in paragraph_ends:
        sentences = _sentence_spans(text, start, paragraph_end, chunk_size, overlap)
        if strategy == "sentence":
            yield from sentences
        else:
            if embedding_inputs is not None:
                sentences = (
                    (left, right) for a, b in sentences
                    for left, right, _ in fit_embedding_spans(text, a, b, embedding_inputs, "query")
                )
            yield from _semantic_spans(text, list(sentences), chunk_size, encoder, embedding_inputs)
        start = next_start

# ========================= STRATEGY A =========================
def chunk_fixed_size(text: str, 
                     chunk_size: int = 512, 
                     overlap: int = 50, 
                     tokenizer=None) -> List[str]:
    """ Splits the input text into chunks of a specified size with optional overlap."""
    validate_chunk_window(chunk_size, overlap)
    if tokenizer is None:
        # Default to simple whitespace tokenization if no tokenizer is provided
        tokens = text.split()
    else:
        tokens = tokenizer.encode(text) if hasattr(tokenizer, 'encode') else text.split()
    
    chunks = []
    start = 0
    
    while start < len(tokens):
        chunk_tokens = tokens[start:start + chunk_size]
        # Convert back to text
        if hasattr(tokenizer, 'decode'):
            chunk_text = tokenizer.decode(chunk_tokens)
        else:
            chunk_text = ' '.join(chunk_tokens)
        
        chunks.append(chunk_text.strip())
        start += chunk_size - overlap  # slide with overlap
    
    return chunks

# ========================= STRATEGY B =========================
def chunk_semantic(text: str,
                    embedding_model=None,
                    similarity_threshold: float = 0.7,
                    min_chunk_size: int = 3) -> List[str]:
    """Semantic chunking: embed sentences and split when similarity drops or size exceeds limit."""
    
    if embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            embedding_model = SentenceTransformer('intfloat/multilingual-e5-small')  # Good for Arabic
        except ImportError:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers")
        
    # 1. Split into sentences (fallback to simple splitter if no Arabic-specific tool)
    sentences = re.split(r'[.!؟\n]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 2:
        return [text]
    
    # 2. Compute embeddings
    # 3. Find breakpoints using cosine similarity
    chunks = []
    start = 0
    
    embeddings = embedding_model.encode(sentences, normalize_embeddings=True)
    for i, similarity in enumerate(_adjacent_similarities(embeddings), start=1):
        if similarity < similarity_threshold:
            # Big semantic shift → create chunk
            chunk_text = ' '.join(sentences[start:i])
            if len(chunk_text.split()) >= min_chunk_size or i - start >= min_chunk_size:
                chunks.append(chunk_text)
            start = i
    
    # Last chunk
    if start < len(sentences):
        chunks.append(' '.join(sentences[start:]))
    
    return chunks

# ========================= STRATEGY C =========================
def chunk_document_structure(text: str) -> List[str]:
    """
    Structure-aware chunking (headings, sections).
    Works especially well with Wikipedia / Markdown / HTML-like text.
    """
    # Common Arabic + English heading patterns
    heading_pattern = re.compile(
        r'^(#{1,6})\s+(.+)$|^(\d+\.)\s+(.+)$|^([أ-يa-zA-Z].{0,100}?[:：])\s*$',
        re.MULTILINE
    )
    
    # Find all structural breaks
    positions = []
    for match in heading_pattern.finditer(text):
        positions.append(match.start())
    
    positions = sorted(set([0] + positions + [len(text)]))
    
    chunks = []
    for i in range(len(positions) - 1):
        start = positions[i]
        end = positions[i + 1]
        chunk = text[start:end].strip()
        if chunk and len(chunk) > 50:  # avoid tiny fragments
            chunks.append(chunk)
    
    # Fallback if no structure detected
    if not chunks:
        return [text]
    
    return chunks

# ========================= STRATEGY D =========================
def chunk_hybrid_semantic():
    pass
