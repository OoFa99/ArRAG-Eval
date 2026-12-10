"""Pin Arabic Wikipedia article text and map verified ARCD answer spans to chunks."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from datasets import Dataset, DatasetInfo, load_from_disk
from sentence_transformers import SentenceTransformer

from experiments.audit_arcd_coverage import anchored_matches, audit, words_with_offsets
from experiments.compare_hybrid_normalization import FIXTURE, MODEL, REVISION, ROOT, digest
from experiments.resolve_arcd_titles import api, revision_text
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.wikipedia_chunks import wikipedia_chunks
from src.retrieval.embedding_inputs import EmbeddingInputs
from src.retrieval.qdrant_store import _indexed_chunk_id

LEDGER = ROOT / "reports" / "arcd_title_resolution.jsonl"
CACHE = ROOT / "data_store" / "arcd_pinned_articles.jsonl"
CHUNK_SIZE = 512
OVERLAP = 50
LOCAL_SHORT_REVIEWS = {"160056640602", "786844059060", "990778242153", "699469331476"}
LOCAL_ALIAS_REVIEW = "848158292770"
STANDALONE_EXCLUSIONS = {
    "179655997933": "The question does not name what happened to the Prophet.",
    "34726994654": "The question does not identify the meeting.",
    "900949308377": "The question does not identify the historical period or the movements intended.",
    "915809551212": "The question does not specify the term the lexicographer discussed.",
    "300161729024": "The question does not identify the club.",
    "869732503780": "The question does not identify which assembly is meant.",
    "682462526697": "The antecedent of that is missing.",
    "756448933619": "The question does not identify the intended encounter.",
    "522524661457": "The question does not identify which historical alliance is meant.",
    "453683227910": "The question does not identify the person appointed.",
    "546905537732": "The question does not identify the caravan.",
    "879386231826": "The question does not identify whose mother is meant.",
    "551434047330": "The question does not name the revolution.",
    "121591221310": "The question does not identify the person criticized.",
    "540027486507": "The person and statement are missing.",
    "776785899394": "The question does not identify the celebration.",
}
ANNOTATION_EXCLUSIONS = {
    "478315331713": "The question asks for Europe's share of Europe's population; the source uses world population.",
    "692657989749": "The annotation and source give GDP per capita; the question asks for total GDP.",
    "352762645360": "The source and annotation say 1922; Türkiye's Ministry of Foreign Affairs records 1923.",
}
SHORT_REVIEWS = {
    "160056640602": (
        "89a9230dc1696769c0333b8c3e816011fb0fd862578bbba45f1a0c80df26cb5d",
        "The passage gives the destination immediately after describing the unification of tribes.",
    ),
    "786844059060": (
        "17a4e798e5e74171a4e0f2a286e0a63ff79a32b3c53851d5fd5685374adaab65",
        "The passage directly defines the zodiac.",
    ),
    "990778242153": (
        "17a4e798e5e74171a4e0f2a286e0a63ff79a32b3c53851d5fd5685374adaab65",
        "The passage directly defines the zodiac; this question text duplicates another ARCD record.",
    ),
    "699469331476": (
        "19f516606eba245cb01329399de3e873ae9e4548e2ef3258dfbe8d5e5df56469",
        "The passage gives Jordan's independence year in the relevant historical context.",
    ),
    "806688589308": (
        "98e0ff042cd33d5a9a876b757dbe8033805bef0c391324acfd935ab4e190a3c9",
        "The passage gives the date Hosni Mubarak began his presidency.",
    ),
    "856982050108": (
        "01c7b2078b01db4645777b5f8bf50faeb4b004afe25a916ea4448f9b2424f4ce",
        "The passage lists the requested examples of islands.",
    ),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def selected_candidates(wiki, arcd):
    """Rebuild the local audit selection and join the reviewed live evidence."""
    local = audit(wiki, arcd, read_jsonl(FIXTURE))["questions"]
    candidates = {}
    for row in local:
        if row["id"] == LOCAL_ALIAS_REVIEW:
            aliases = [candidate for candidate in row["candidates"] if candidate["answer_spans"]]
            if len(aliases) != 1:
                raise ValueError("The locally reviewed alias no longer has exactly one candidate.")
            article_id = aliases[0]["article_id"]
        elif row["outcome"] in {"pilot_verified", "normalized_context_verified"} or row["id"] in LOCAL_SHORT_REVIEWS:
            article_id = row["article_id"]
        else:
            continue
        candidates[row["id"]] = {"origin": "local_audit", "article_id": str(article_id)}
    if len(candidates) != 35:
        raise ValueError("The local audit no longer agrees with the 35 reviewed candidates.")

    prior_alignment = {}
    for row in read_jsonl(LEDGER):
        if row["evidence_status"] != "long_context_match" and row.get("manual_review", {}).get("decision") != "confirmed":
            continue
        if row["arcd_id"] in candidates:
            raise ValueError(f"Candidate appears in both source cohorts: {row['arcd_id']}")
        article_id = str(row["page_id"])
        previous = prior_alignment.setdefault(article_id, row)
        if (row["revision_id"], row["rendered_text_sha256"]) != (
            previous["revision_id"], previous["rendered_text_sha256"],
        ):
            raise ValueError(f"The live ledger contains conflicting revisions or hashes for {article_id}.")
        candidates[row["arcd_id"]] = {"origin": "live_resolution", "article_id": article_id}
    if len(candidates) != 64:
        raise ValueError("The combined audit must contain the same 64 unique candidate question IDs.")
    return candidates, prior_alignment


def fetch_articles(article_ids, previous):
    """Keep prior revision IDs; resolve the local snapshot articles by Wikimedia page ID."""
    pins = {
        article_id: {
            "id": article_id, "title": row["canonical_title"],
            "revision_id": row["revision_id"], "revision_timestamp": row["revision_timestamp"],
            "pin_source": "title_resolution",
        }
        for article_id, row in previous.items()
    }
    remaining = sorted(article_ids - pins.keys())
    for start in range(0, len(remaining), 20):
        batch = remaining[start:start + 20]
        pages = api(action="query", pageids="|".join(batch), prop="revisions", rvprop="ids|timestamp")["query"]["pages"]
        for page in pages:
            article_id = str(page.get("pageid", ""))
            revisions = page.get("revisions", [])
            if page.get("ns") != 0 or article_id not in batch or not revisions or page.get("redirect"):
                raise ValueError(f"No current article revision for local-source page {article_id or page.get('title')!r}.")
            revision = revisions[0]
            pins[article_id] = {
                "id": article_id, "title": page["title"], "revision_id": revision["revid"],
                "revision_timestamp": revision["timestamp"], "pin_source": "local_audit_repin",
            }

    if set(pins) != article_ids:
        raise ValueError("Wikipedia did not return one article pin for each expected page.")
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    articles = []
    for article_id in sorted(pins):
        entry = pins[article_id]
        text = revision_text(entry["revision_id"])
        text_hash = digest(text)
        article = {
            **entry, "url": f"https://ar.wikipedia.org/?oldid={entry['revision_id']}",
            "fetched_at_utc": fetched_at, "text_sha256": text_hash, "text": text,
        }
        if article_id in previous:
            article["prior_render_matches"] = text_hash == previous[article_id]["rendered_text_sha256"]
        articles.append(article)
    return articles


def validated_articles(path, expected_ids, previous):
    articles = read_jsonl(path)
    ids = [row["id"] for row in articles]
    if len(set(ids)) != len(ids) or set(ids) != expected_ids:
        raise ValueError("The pinned cache does not have exactly one record per expected article.")
    for row in articles:
        if not row["text"].strip() or digest(row["text"]) != row["text_sha256"]:
            raise ValueError(f"Cache content differs from its recorded hash: {row['id']}")
        if row["id"] in previous and row["revision_id"] != previous[row["id"]]["revision_id"]:
            raise ValueError(f"Expected the ledger's pinned revision for article {row['id']}")
    return sorted(articles, key=lambda row: row["id"])


def chunk_corpus(articles, embeddings):
    corpus_key = digest(json.dumps([
        (article["id"], article["revision_id"], article["text_sha256"]) for article in articles
    ]))
    corpus = Dataset.from_list(articles, info=DatasetInfo(config_name=f"arcd-pinned-v1-{corpus_key[:16]}"))
    by_article = defaultdict(list)
    seen_ids = set()
    raw = {article["id"]: article for article in articles}
    for chunk in wikipedia_chunks(
        corpus, strategy="fixed", chunk_size=CHUNK_SIZE, overlap=OVERLAP, embedding_inputs=embeddings,
    ):
        source = chunk.provenance
        article = raw[source["article_id"]]
        start, end = source["start_char"], source["end_char"]
        chunk_id = _indexed_chunk_id(chunk)
        if (
            source["revision_id"] != article["revision_id"] or chunk_id in seen_ids
            or not 0 <= start < end <= len(article["text"])
            or article["text"][start:end] != source["original_text"]
        ):
            raise ValueError(f"Invalid chunk provenance: {chunk_id}")
        seen_ids.add(chunk_id)
        by_article[article["id"]].append({"chunk_id": chunk_id, "start_char": start, "end_char": end})
    return corpus_key, by_article


def map_questions(candidates, arcd, articles, chunks, review=False):
    source = {row["id"]: row for row in articles}
    words = {row["id"]: words_with_offsets(row["text"]) for row in articles}
    questions = {question["id"]: question for question in arcd}
    for question_id, metadata in candidates.items():
        question = questions[question_id]
        article = source[metadata["article_id"]]
        full = anchored_matches(question, words[article["id"]], window=6)
        short = [] if full else anchored_matches(question, words[article["id"]], window=3)
        spans = full or short
        article_chunks = chunks.get(article["id"], [])
        mappings = []
        split = False
        for left, right in spans:
            containing = [
                chunk for chunk in article_chunks if chunk["start_char"] <= left and right <= chunk["end_char"]
            ]
            mappings.append({"start_char": left, "end_char": right, "containing_chunks": containing})
            if not containing:
                start_chunk = any(chunk["start_char"] <= left < chunk["end_char"] for chunk in article_chunks)
                end_chunk = any(chunk["start_char"] < right <= chunk["end_char"] for chunk in article_chunks)
                split = split or (start_chunk and end_chunk)

        label_ids = list(dict.fromkeys(
            chunk["chunk_id"] for match in mappings for chunk in match["containing_chunks"]
        ))
        note = None
        reviewed_hash, reviewed_note = SHORT_REVIEWS.get(question_id, (None, None))
        if question_id in STANDALONE_EXCLUSIONS:
            status = "question_needs_context"
            note = STANDALONE_EXCLUSIONS[question_id]
        elif question_id in ANNOTATION_EXCLUSIONS:
            status = "annotation_needs_review"
            note = ANNOTATION_EXCLUSIONS[question_id]
        elif short and reviewed_hash != article["text_sha256"]:
            status = "short_context_review"
        elif not spans:
            status = "evidence_unresolved"
        elif label_ids:
            status = "chunk_mapped"
        elif split:
            status = "answer_split_across_chunks"
        else:
            status = "answer_not_in_chunks"

        row = {
            "type": "question", "id": question_id, "query_sha256": digest(question["question"]),
            **metadata, "revision_id": article["revision_id"], "status": status,
            "alignment": "long" if full else "short" if short else None,
            "spans": mappings, "relevant_chunk_ids": label_ids if status == "chunk_mapped" else [],
        }
        if note:
            row["review_note"] = note
        elif short and reviewed_hash == article["text_sha256"]:
            row["review_note"] = reviewed_note
        if review:
            row["for_review"] = {
                "question": question["question"],
                "answers": question["answers"]["text"],
                "excerpts": [article["text"][max(0, left - 75):right + 75] for left, right in spans],
            }
        yield row


def build_manifest(candidates, arcd, articles, embeddings, review=False):
    corpus_key, chunks = chunk_corpus(articles, embeddings)
    rows = list(map_questions(candidates, arcd, articles, chunks, review))
    counts = dict(Counter(row["status"] for row in rows))
    header = {
        "type": "manifest", "schema_version": 1, "corpus_sha256": corpus_key,
        "chunking": {"strategy": "fixed", "chunk_size_words": CHUNK_SIZE, "overlap_words": OVERLAP},
        "embedding": {
            "model": MODEL, "revision": REVISION, "max_tokens": embeddings.max_tokens,
            "query_prompt": embeddings.query_prompt, "passage_prompt": embeddings.passage_prompt,
        },
        "article_count": len(articles), "chunk_count": sum(map(len, chunks.values())),
        "question_count": len(rows), "status_counts": counts,
    }
    sources = [{**{key: data for key, data in row.items() if key != "text"}, "type": "article"} for row in articles]
    return [header, *sources, *rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--fetch", action="store_true", help="Create a new local article cache using Wikimedia.")
    parser.add_argument("--output", type=Path, help="Create the manifest JSONL at this path.")
    parser.add_argument("--review", action="store_true", help="Print evidence excerpts to stdout for review.")
    args = parser.parse_args()

    arcd = load_from_disk(str(args.arcd))["validation"]
    wiki = load_from_disk(str(args.wikipedia))
    candidates, prior_alignment = selected_candidates(wiki, arcd)
    expected_ids = {row["article_id"] for row in candidates.values()}
    if args.fetch:
        if args.cache.exists():
            raise FileExistsError(f"Article cache already exists: {args.cache}")
        write_jsonl(args.cache, fetch_articles(expected_ids, prior_alignment))
    articles = validated_articles(args.cache, expected_ids, prior_alignment)
    model = SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device="cpu")
    embeddings = EmbeddingInputs.resolve(model, MODEL)
    rows = build_manifest(candidates, arcd, articles, embeddings, args.review)
    if args.output:
        write_jsonl(args.output, [{key: value for key, value in row.items() if key != "for_review"} for row in rows])
    if not args.output or args.review:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
