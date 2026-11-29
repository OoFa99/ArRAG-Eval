from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndexedChunk:
    """Search text and source information for one position in a document."""

    document_id: str
    chunk_index: int
    text: str
    provenance: dict[str, Any] | None = None
