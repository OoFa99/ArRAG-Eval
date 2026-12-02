"""Remove repeated evidence before passing retrieved passages to the model."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from src.data.preprocessing import preprocess_text


EVIDENCE_FORMAT = "dedup-v1"
MIN_OVERLAP_FRACTION = 0.8


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    text: str

    def slice(self, left: int, right: int) -> str:
        return self.text[left - self.start:right - self.start]


def _source_span(chunk: dict[str, Any]) -> tuple[tuple, SourceSpan] | None:
    info = chunk.get("provenance")
    if not isinstance(info, dict) or not info.get("article_id"):
        return None

    source = tuple(info.get(field) for field in ("article_id", "snapshot", "revision_id", "url"))
    start, end, text = (info.get(field) for field in ("start_char", "end_char", "original_text"))
    if (
        any(value is not None and not isinstance(value, (str, int)) for value in source)
        or type(start) is not int or type(end) is not int or not isinstance(text, str)
        or not 0 <= start < end or len(text) != end - start
    ):
        return None
    return source, SourceSpan(start, end, text)


def _uncovered_ranges(candidate: SourceSpan, kept: list[SourceSpan]) -> list[tuple[int, int]]:
    overlaps = []
    for span in kept:
        left, right = max(candidate.start, span.start), min(candidate.end, span.end)
        if left < right and candidate.slice(left, right) == span.slice(left, right):
            overlaps.append((left, right))

    uncovered = []
    cursor = candidate.start
    for left, right in sorted(overlaps):
        if cursor < left:
            uncovered.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < candidate.end:
        uncovered.append((cursor, candidate.end))
    return uncovered


def _trim_to_new_evidence(
    chunk: dict[str, Any], span: SourceSpan, left: int, right: int,
) -> tuple[dict[str, Any], SourceSpan]:
    # The embedding-budget split can place a boundary inside a word.
    while left > span.start and not any(character.isspace() for character in span.slice(left - 1, left + 1)):
        left -= 1
    while right < span.end and not any(character.isspace() for character in span.slice(right - 1, right + 1)):
        right += 1

    raw = span.slice(left, right)
    original = raw.strip()
    start = left + len(raw) - len(raw.lstrip())
    end = start + len(original)
    trimmed = {
        **chunk,
        "text": preprocess_text(original),
        "provenance": {**chunk["provenance"], "start_char": start, "end_char": end, "original_text": original},
    }
    return trimmed, SourceSpan(start, end, original)


def deduplicate_evidence(chunks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first occurrence and trim redundant edges from later source spans."""
    seen_ids = set()
    seen_text = set()
    kept_spans = defaultdict(list)
    result = []

    for chunk in chunks:
        chunk_id = chunk["id"]
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        if chunk["text"] in seen_text:
            continue

        source_span = _source_span(chunk)
        if source_span is not None:
            source, span = source_span
            uncovered = _uncovered_ranges(span, kept_spans[source])
            if not uncovered:
                continue

            new_characters = sum(right - left for left, right in uncovered)
            span_length = span.end - span.start
            fraction_covered = (span_length - new_characters) / span_length
            left, right = uncovered[0][0], uncovered[-1][1]
            if fraction_covered >= MIN_OVERLAP_FRACTION and (left, right) != (span.start, span.end):
                chunk, span = _trim_to_new_evidence(chunk, span, left, right)
                if not chunk["text"] or chunk["text"] in seen_text:
                    continue
            kept_spans[source].append(span)

        seen_text.add(chunk["text"])
        result.append(chunk)

    return result
