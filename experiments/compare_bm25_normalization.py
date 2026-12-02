"""Compare Arabic BM25 tokenization rules on a fixed Wikipedia fixture."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_from_disk
from rank_bm25 import BM25Okapi

from src.data.preprocessing import normalize_arabic_characters, remove_diacritics

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "bm25_normalization.jsonl"
VARIANTS = ("current", "digit_folding", "distinct_yeh", "teh_marbuta_folding")
WORD = re.compile(r"[^\W_]+")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
TOP_K = 5


def tokenize(text: str, variant: str) -> list[str]:
    text = remove_diacritics(text)
    if variant == "distinct_yeh":
        text = re.sub(r"[أإآ]", "ا", text)
    else:
        text = normalize_arabic_characters(text)
    if variant == "digit_folding":
        text = text.translate(DIGITS)
    elif variant == "teh_marbuta_folding":
        text = text.replace("ة", "ه")
    return WORD.findall(text.casefold())


def load_fixture(wikipedia_path: Path):
    records = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    sources = {record["id"]: record for record in records if record["type"] == "passage"}
    queries = [record for record in records if record["type"] == "query"]
    wikipedia = load_from_disk(str(wikipedia_path))
    article_ids = {source["article_id"] for source in sources.values()}
    articles = {
        article_id: wikipedia[index]
        for index, article_id in enumerate(wikipedia["id"])
        if article_id in article_ids
    }
    passages = {}
    for passage_id, source in sources.items():
        article = articles[source["article_id"]]
        passage = article["text"][source["start"]:source["end"]]
        if hashlib.sha256(passage.encode()).hexdigest() != source["sha256"]:
            raise ValueError(f"Wikipedia passage differs from the fixture: {passage_id}")
        passages[passage_id] = passage

    for query in queries:
        for passage_id, anchor in query["evidence"].items():
            if anchor not in passages[passage_id]:
                raise ValueError(f"Evidence anchor missing for query {query['id']}: {passage_id}")
    return passages, queries


def rank(bm25: BM25Okapi, query_tokens: list[str], passage_ids: list[str]) -> list[str]:
    # Match the store's term filtering and keep corpus order for score ties.
    tokens = [token for token in query_tokens if token in bm25.idf]
    terms = set(tokens)
    candidates = [index for index, document in enumerate(bm25.doc_freqs) if terms.intersection(document)]
    if not candidates:
        return []
    scores = bm25.get_batch_scores(tokens, candidates)
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda match: match[1], reverse=True)
    return [passage_ids[index] for index, _ in ranked[:TOP_K]]


def compare(passages, queries):
    passage_ids = list(passages)
    results = {}
    for variant in VARIANTS:
        bm25 = BM25Okapi([tokenize(passage, variant) for passage in passages.values()])
        rows = []
        for query in queries:
            ranked = rank(bm25, tokenize(query["text"], variant), passage_ids)
            relevant_ranks = [index for index, item in enumerate(ranked, start=1) if item in query["evidence"]]
            rows.append({
                "id": query["id"],
                "category": query["category"],
                "ranked_passages": ranked,
                "recall": len(relevant_ranks) / len(query["evidence"]),
                "reciprocal_rank": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
            })
        results[variant] = {
            "recall_at_5": sum(row["recall"] for row in rows) / len(rows),
            "mrr_at_5": sum(row["reciprocal_rank"] for row in rows) / len(rows),
            "zero_match_queries": sum(not row["ranked_passages"] for row in rows),
            "queries": rows,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wikipedia", type=Path, default=ROOT / "data_store" / "wiki_ar")
    args = parser.parse_args()
    passages, queries = load_fixture(args.wikipedia)
    print(json.dumps({
        "passage_count": len(passages),
        "query_count": len(queries),
        "variants": compare(passages, queries),
    }, indent=2))


if __name__ == "__main__":
    main()
