"""Create searchable Wikipedia chunks that can be traced to source text."""

from collections.abc import Iterator
import re

from src.chunking.records import IndexedChunk
from src.data.preprocessing import preprocess_text


_HEADING = re.compile(
    r"^[ \t]*(?:(?P<marks>={2,6})[ \t]*(?P<wiki>.*?)[ \t]*(?P=marks)"
    r"|#{1,6}[ \t]+(?P<markdown>[^\r\n]+?))[ \t]*\r?$",
    re.MULTILINE,
)
_WORD = re.compile(r"\S+")


def _sections(text: str) -> Iterator[tuple[int, int, str | None]]:
    start = 0
    section = None
    for heading in _HEADING.finditer(text):
        yield start, heading.start(), section
        start = heading.end()
        section = (heading.group("wiki") or heading.group("markdown") or "").strip() or None
    yield start, len(text), section


def wikipedia_chunks(wiki, *, chunk_size: int, overlap: int) -> Iterator[IndexedChunk]:
    """Split raw article text, then normalize each passage for retrieval."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Expected 0 <= overlap < chunk_size")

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
            words = list(_WORD.finditer(text, section_start, section_end))
            for i in range(0, len(words), chunk_size - overlap):
                start = words[i].start()
                end = words[min(i + chunk_size, len(words)) - 1].end()
                original = text[start:end]
                normalized = preprocess_text(original)
                if normalized:
                    yield IndexedChunk(
                        document_id, chunk_index, normalized,
                        {
                            **article_metadata,
                            "section": section,
                            "start_char": start,
                            "end_char": end,
                            "original_text": original,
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
