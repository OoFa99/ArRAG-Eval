"""Create searchable Wikipedia chunks that can be traced to source text."""

from collections.abc import Iterator
import re

from src.chunking.records import IndexedChunk
from src.chunking.strategies import CHUNKING_FORMATS, chunk_spans, fit_embedding_spans, validate_chunk_window
from src.data.preprocessing import preprocess_text
from src.retrieval.embedding_inputs import EmbeddingInputs


_HEADING = re.compile(
    r"^[ \t]*(?:(?P<marks>={2,6})[ \t]*(?P<wiki>.*?)[ \t]*(?P=marks)"
    r"|#{1,6}[ \t]+(?P<markdown>[^\r\n]+?))[ \t]*\r?$",
    re.MULTILINE,
)


def _sections(text: str) -> Iterator[tuple[int, int, str | None]]:
    start = 0
    section = None
    for heading in _HEADING.finditer(text):
        yield start, heading.start(), section
        start = heading.end()
        section = (heading.group("wiki") or heading.group("markdown") or "").strip() or None
    yield start, len(text), section


def wikipedia_chunks(
    wiki, *, chunk_size: int, overlap: int, strategy: str = "fixed", encoder=None,
    embedding_inputs: EmbeddingInputs | None = None,
) -> Iterator[IndexedChunk]:
    """Split raw article text, then normalize each passage for retrieval."""
    validate_chunk_window(chunk_size, overlap)
    if strategy not in CHUNKING_FORMATS:
        raise ValueError(f"Unknown chunk strategy: {strategy!r}")
    if strategy == "semantic" and encoder is None and embedding_inputs is None:
        raise ValueError("Semantic chunking requires an embedding encoder")

    snapshot = getattr(getattr(wiki, "info", None), "config_name", None)
    for article in wiki:
        article_id = str(article["id"])
        document_id = f"wikipedia:{snapshot or 'unknown'}:{article_id}"
        text = article["text"]
        article_metadata = {
            "article_id": article_id,
            "title": article["title"],
            "url": article["url"],
            "snapshot": snapshot,
            "revision_id": article.get("revision_id"),
        }
        chunk_index = 0
        for section_start, section_end, section in _sections(text):
            for start, end in chunk_spans(
                text, section_start, section_end,
                strategy=strategy, chunk_size=chunk_size, overlap=overlap, encoder=encoder,
                embedding_inputs=embedding_inputs,
            ):
                if embedding_inputs is None:
                    passages = [(start, end, preprocess_text(text[start:end]))]
                else:
                    passages = fit_embedding_spans(
                        text, start, end, embedding_inputs, "document", normalize=preprocess_text,
                    )
                for left, right, normalized in passages:
                    if not normalized:
                        continue
                    yield IndexedChunk(
                        document_id, chunk_index, normalized,
                        {
                            **article_metadata,
                            "section": section,
                            "start_char": left,
                            "end_char": right,
                            "original_text": text[left:right],
                        },
                    )
                    chunk_index += 1


def index_wikipedia(store, chunks: list[IndexedChunk]) -> None:
    """Complete and verify the collection for these prepared article chunks."""
    if "wikipedia_corpus" in store.added_documents:
        raise ValueError(
            f"Collection {store.collection_name!r} contains the legacy Wikipedia index. "
            "Use a fresh collection for article-level provenance."
        )
    store.ensure_chunks(chunks)
