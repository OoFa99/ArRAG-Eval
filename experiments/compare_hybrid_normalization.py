"""Compare BM25 normalization rules in hybrid retrieval on verified ARCD questions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from datasets import load_from_disk
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch

from experiments.compare_bm25_normalization import ROOT, tokenize
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.wikipedia_chunks import wikipedia_chunks
from src.retrieval.embedding_inputs import EmbeddingInputs
from src.retrieval.qdrant_store import VectorStoreQdrant

FIXTURE = ROOT / "tests" / "fixtures" / "hybrid_normalization.jsonl"
MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
VARIANTS = ("current", "digit_folding", "teh_marbuta_folding")
SEED = 42
SAMPLE_SIZE = 120
DISTRACTORS = 24
TOP_K = 5
RRF_K = 60


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def evidence_spans(question, article):
    """Align an annotated answer using a unique match of its surrounding words."""
    context = question["context"]
    words = list(re.finditer(r"\S+", context))
    spans = set()
    for answer, start in zip(question["answers"]["text"], question["answers"]["answer_start"], strict=True):
        end = start + len(answer)
        if not answer.strip() or start < 0 or context[start:end] != answer:
            continue
        before = [word.group() for word in words if word.end() <= start][-6:]
        after = [word.group() for word in words if word.start() >= end][:6]
        if len(before) + len(after) < 6:
            continue
        first = next(word.start() for word in words if word.end() > start)
        last = next(word.end() for word in reversed(words) if word.start() < end)
        # Retain punctuation attached to the annotated answer.
        left = re.escape(context[first:start])
        right = re.escape(context[end:last])
        prefix = "".join(re.escape(word) + r"\s+" for word in before)
        suffix = "".join(r"\s+" + re.escape(word) for word in after)
        answer_pattern = r"\s+".join(re.escape(word) for word in answer.split())
        pattern = prefix + left + f"(?P<answer>{answer_pattern})" + right + suffix
        matches = list(re.finditer(r"(?<!\S)" + pattern + r"(?!\S)", article))
        if len(matches) == 1:
            spans.add(matches[0].span("answer"))
    return [list(span) for span in sorted(spans)]


def prepare_fixture(wiki, arcd):
    sample = random.Random(SEED).sample(list(arcd), min(SAMPLE_SIZE, len(arcd)))
    titles = {}
    for index, title in enumerate(wiki["title"]):
        titles.setdefault(" ".join(title.split()), []).append(index)

    records = []
    source_indices = set()
    for question in sample:
        title = question["title"]
        row = {"type": "question", "id": question["id"], "title": title, "query_sha256": digest(question["question"])}
        indices = titles.get(" ".join(title.split()), [])
        if not indices:
            row["exclusion"] = "title_missing"
        elif len(indices) > 1:
            row["exclusion"] = "title_ambiguous"
        else:
            index = indices[0]
            article = wiki[index]
            spans = evidence_spans(question, article["text"])
            if spans:
                source_indices.add(index)
                row.update(article_id=article["id"], answer_spans=spans)
            else:
                row["exclusion"] = "answer_context_not_verified"
        records.append(row)

    pool = sorted(set(range(len(wiki))) - source_indices)
    distractors = random.Random(SEED + 1).sample(pool, min(DISTRACTORS, len(pool)))
    articles = []
    for index in sorted(source_indices.union(distractors)):
        article = wiki[index]
        articles.append({"type": "article", "id": article["id"], "sha256": digest(article["text"])})
    return [{"type": "snapshot", "config": wiki.info.config_name}, *articles, *records]


class PilotRanker:
    """Reuse the production BM25 and RRF methods with exact dense rankings."""

    hybrid_query_with_counts = VectorStoreQdrant.hybrid_query_with_counts

    def __init__(self, passages, dense, variant):
        self.corpus_ids = list(passages)
        self.corpus = list(passages.values())
        self._chunk_provenance = {}
        self.dense = dense
        self.variant = variant
        self.bm25 = BM25Okapi([self._tokenize_arabic(passage) for passage in self.corpus])
        self.lexical = {
            query: VectorStoreQdrant.bm25_query(self, query, top_k=2 * TOP_K)
            for query in dense
        }

    def _tokenize_arabic(self, text):
        return tokenize(text, self.variant)

    def query(self, query_text, top_k):
        return [{"id": passage_id, "text": ""} for passage_id in self.dense[query_text][:top_k]]

    def bm25_query(self, query_text, top_k):
        return self.lexical[query_text][:top_k]


def corpus_and_queries(wiki, arcd, fixture, embeddings):
    if wiki.info.config_name != fixture[0]["config"]:
        raise ValueError("Wikipedia snapshot config differs from the fixture.")
    article_indices = {article_id: index for index, article_id in enumerate(wiki["id"])}
    articles = [row for row in fixture if row["type"] == "article"]
    for row in articles:
        if digest(wiki[article_indices[row["id"]]]["text"]) != row["sha256"]:
            raise ValueError(f"Wikipedia article differs from the fixture: {row['id']}")
    corpus = wiki.select([article_indices[row["id"]] for row in articles])
    chunks_by_article = {}
    passages = {}
    for chunk in wikipedia_chunks(corpus, chunk_size=512, overlap=50, embedding_inputs=embeddings):
        provenance = chunk.provenance
        article_id = provenance["article_id"]
        start, end = provenance["start_char"], provenance["end_char"]
        passage_id = f"{chunk.document_id}:{start}:{end}"
        passages[passage_id] = chunk.text
        chunks_by_article.setdefault(article_id, []).append((passage_id, start, end))

    questions = {question["id"]: question for question in arcd}
    excluded = Counter()
    queries = []
    for row in fixture:
        if row["type"] != "question":
            continue
        question = questions[row["id"]]
        if digest(question["question"]) != row["query_sha256"]:
            raise ValueError(f"ARCD question differs from the fixture: {row['id']}")
        if "exclusion" in row:
            excluded[row["exclusion"]] += 1
            continue
        article = wiki[article_indices[row["article_id"]]]
        spans = evidence_spans(question, article["text"])
        if spans != row["answer_spans"]:
            raise ValueError(f"ARCD evidence differs from the fixture: {row['id']}")
        relevant = [
            passage_id for passage_id, start, end in chunks_by_article.get(row["article_id"], [])
            if any(start <= left and right <= end for left, right in spans)
        ]
        if not relevant:
            excluded["answer_span_not_in_chunk"] += 1
            continue
        queries.append({"id": row["id"], "text": question["question"], "relevant": relevant})
    return passages, queries, excluded


def run_comparison(wiki, arcd, fixture, embeddings):
    passages, queries, excluded = corpus_and_queries(wiki, arcd, fixture, embeddings)
    if not queries:
        raise ValueError("The fixture has no questions with verified evidence in the pilot chunks.")
    passage_ids = list(passages)
    texts = list(dict.fromkeys(query["text"] for query in queries))
    document_vectors = np.asarray(embeddings.encode(list(passages.values()), "document"))
    query_vectors = np.asarray(embeddings.encode(texts, "query"))
    dense = {
        text: [passage_ids[index] for index in np.argsort(-scores, kind="stable")[:2 * TOP_K]]
        for text, scores in zip(texts, query_vectors @ document_vectors.T, strict=True)
    }

    variants = {}
    for variant in VARIANTS:
        ranker = PilotRanker(passages, dense, variant)
        rows = []
        for query in queries:
            text = query["text"]
            fused, dense_count, bm25_count = ranker.hybrid_query_with_counts(text, top_k=TOP_K, k=RRF_K)
            ranked = [item["id"] for item in fused]
            ranks = [rank for rank, item in enumerate(ranked, start=1) if item in query["relevant"]]
            rows.append({
                **query, "dense": dense[text], "dense_count": dense_count, "bm25_count": bm25_count,
                "bm25": [item["id"] for item in ranker.lexical[text]],
                "hybrid": ranked, "first_relevant_rank": ranks[0] if ranks else None,
                "recall": len(ranks) / len(query["relevant"]),
                "reciprocal_rank": 1 / ranks[0] if ranks else 0.0,
            })
        variants[variant] = {
            "recall_at_5": float(np.mean([row["recall"] for row in rows])),
            "mrr_at_5": float(np.mean([row["reciprocal_rank"] for row in rows])),
            "zero_bm25_queries": sum(row["bm25_count"] == 0 for row in rows),
            "queries": rows,
        }
    return {"chunks": len(passages), "queries": len(queries), "excluded": dict(excluded), "variants": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    parser.add_argument("--prepare-fixture", action="store_true", help="Print fixture JSONL to stdout.")
    args = parser.parse_args()
    arcd = load_from_disk(str(args.arcd))["validation"]
    wiki = load_from_disk(str(args.wikipedia))
    if args.prepare_fixture:
        for row in prepare_fixture(wiki, arcd):
            print(json.dumps(row, ensure_ascii=False))
        return

    fixture = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device="cpu")
    embeddings = EmbeddingInputs.resolve(model, MODEL)
    print(json.dumps(run_comparison(wiki, arcd, fixture, embeddings), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
