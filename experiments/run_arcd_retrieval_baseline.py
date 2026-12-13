"""Compare BM25, dense, and hybrid retrieval on pinned ARCD chunk labels."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import random
import sys

from datasets import Dataset, DatasetInfo, load_from_disk
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from experiments.build_arcd_evidence_manifest import CACHE, read_jsonl, validated_articles, write_jsonl
from experiments.compare_hybrid_normalization import PilotRanker, ROOT, RRF_K, TOP_K, digest
from experiments.compare_bm25_normalization import tokenize
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.wikipedia_chunks import wikipedia_chunks
from src.retrieval.embedding_inputs import EmbeddingInputs
from src.retrieval.qdrant_store import _indexed_chunk_id

MANIFEST = ROOT / "reports" / "arcd_evidence_manifest.jsonl"
SEED = 42
DISTRACTORS_PER_GROUP = 20
DISTRACTOR_CHUNKS_PER_ARTICLE = 8
EMBED_BATCH_SIZE = 16
MODES = ("bm25", "dense", "hybrid")


def load_evaluation(wiki, arcd, cache_path):
    header, *records = read_jsonl(MANIFEST)
    article_refs = {record["id"]: record for record in records if record["type"] == "article"}
    articles = validated_articles(cache_path, set(article_refs), {})
    pins = [(row["id"], row["revision_id"], row["text_sha256"]) for row in articles]
    if digest(json.dumps(pins)) != header["corpus_sha256"] or len(articles) != header["article_count"]:
        raise ValueError("The article cache differs from the pinned evidence manifest.")
    for article in articles:
        reference = article_refs[article["id"]]
        if (article["revision_id"], article["text_sha256"]) != (reference["revision_id"], reference["text_sha256"]):
            raise ValueError(f"Evidence article provenance differs: {article['id']}")

    questions = {row["id"]: row["question"] for row in arcd}
    grouped = {}
    expected_chunks = {}
    for row in records:
        if row.get("status") != "chunk_mapped":
            continue
        text = questions[row["id"]]
        if digest(text) != row["query_sha256"]:
            raise ValueError(f"ARCD query differs from the manifest: {row['id']}")
        group = grouped.setdefault(text, {"arcd_ids": [], "relevant_chunk_ids": set()})
        group["arcd_ids"].append(row["id"])
        group["relevant_chunk_ids"].update(row["relevant_chunk_ids"])
        for span in row["spans"]:
            for chunk in span["containing_chunks"]:
                expected_chunks[chunk["chunk_id"]] = (
                    row["article_id"], row["revision_id"], chunk["start_char"], chunk["end_char"],
                )
    if len(grouped) != 39 or sum(len(group["arcd_ids"]) for group in grouped.values()) != 40:
        raise ValueError("Expected the 40 mapped records to represent 39 distinct questions.")
    for group in grouped.values():
        if not group["relevant_chunk_ids"] or group["relevant_chunk_ids"] - expected_chunks.keys():
            raise ValueError("A scored question has missing evidence chunk provenance.")
        group["relevant_chunk_ids"] = sorted(group["relevant_chunk_ids"])

    distractors = select_distractors(wiki, articles)
    return header, articles, expected_chunks, grouped, distractors


def title_terms(title):
    return {word for word in tokenize(title, "current") if len(word) >= 3}


def select_distractors(wiki, evidence_articles):
    """Choose related titles, then fill a separate control group by fixed-seed sampling."""
    evidence_ids = {row["id"] for row in evidence_articles}
    pool = {
        str(row["id"]): (index, title_terms(row["title"]))
        for index, row in enumerate(wiki.select_columns(["id", "title"]))
        if str(row["id"]) not in evidence_ids
    }
    frequency = Counter(word for _, words in pool.values() for word in words)
    selected = []
    for article in evidence_articles:
        words = title_terms(article["title"])
        candidates = [
            (sum(1 / frequency[word] for word in sorted(words & terms)), article_id)
            for article_id, (_, terms) in pool.items() if words & terms
        ]
        if candidates:
            _, article_id = min(candidates, key=lambda item: (-item[0], item[1]))
            index, _ = pool.pop(article_id)
            selected.append((index, "related_title", article["id"]))
        if len(selected) == DISTRACTORS_PER_GROUP:
            break

    if len(selected) != DISTRACTORS_PER_GROUP or len(pool) < DISTRACTORS_PER_GROUP:
        raise ValueError("The Wikipedia cache cannot supply both requested distractor groups.")
    for article_id in random.Random(SEED).sample(sorted(pool), DISTRACTORS_PER_GROUP):
        index, _ = pool[article_id]
        selected.append((index, "seeded_random", None))
    return selected


def build_pool(wiki, articles, header, expected_chunks, distractors, embeddings):
    snapshot = f"arcd-pinned-v1-{header['corpus_sha256'][:16]}"
    evidence = Dataset.from_list(articles, info=DatasetInfo(config_name=snapshot))
    settings = header["chunking"]
    options = {
        "strategy": settings["strategy"], "chunk_size": settings["chunk_size_words"],
        "overlap": settings["overlap_words"], "embedding_inputs": embeddings,
    }
    passages = {}
    provenance = {}
    distractor_rows = []

    def add_chunk(chunk, source):
        chunk_id = _indexed_chunk_id(chunk)
        if chunk_id in passages:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")
        details = {key: chunk.provenance[key] for key in ("article_id", "title", "revision_id", "start_char", "end_char")}
        passages[chunk_id] = chunk.text
        provenance[chunk_id] = {"type": "ranked_chunk", "chunk_id": chunk_id, "source": source, **details}

    for chunk in wikipedia_chunks(evidence, **options):
        add_chunk(chunk, "pinned_evidence_corpus")
    if len(passages) != header["chunk_count"]:
        raise ValueError("The corpus did not reproduce the evidence manifest's chunk count.")
    for chunk_id, expected in expected_chunks.items():
        actual = provenance[chunk_id]
        keys = ("article_id", "revision_id", "start_char", "end_char")
        if tuple(actual[key] for key in keys) != expected:
            raise ValueError(f"The baseline chunk differs from the evidence label: {chunk_id}")

    for index, group, related_to in distractors:
        article = wiki[index]
        count = 0
        for chunk in islice(wikipedia_chunks(wiki.select([index]), **options), DISTRACTOR_CHUNKS_PER_ARTICLE):
            add_chunk(chunk, group)
            count += 1
        if not count:
            raise ValueError(f"Distractor article has no indexable chunks: {article['id']}")
        distractor_rows.append({
            "type": "distractor_article", "article_id": str(article["id"]), "title": article["title"],
            "text_sha256": digest(article["text"]), "group": group, "related_to_article_id": related_to,
            "chunk_count": count,
        })
    return passages, provenance, distractor_rows


def embed_documents(embeddings, texts):
    batches = []
    for index in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[index:index + EMBED_BATCH_SIZE]
        batches.append(np.asarray(embeddings.encode(batch, "document")))
        done = index + len(batch)
        if done % 512 == 0 or done == len(texts):
            print(f"Embedded {done}/{len(texts)} passages.", file=sys.stderr, flush=True)
    return np.concatenate(batches)


def score(ranked, relevant):
    ranks = [rank for rank, chunk_id in enumerate(ranked, start=1) if chunk_id in relevant]
    return {
        "ranking": ranked,
        "recall_at_5": len(ranks) / len(relevant),
        "mrr_at_5": 1 / ranks[0] if ranks else 0.0,
        "first_relevant_rank": ranks[0] if ranks else None,
    }


def evaluate(passages, questions, embeddings):
    chunk_ids = list(passages)
    document_vectors = embed_documents(embeddings, list(passages.values()))
    query_vectors = np.asarray(embeddings.encode(list(questions), "query"))
    dense = {
        text: [chunk_ids[index] for index in np.argsort(-scores, kind="stable")[:2 * TOP_K]]
        for text, scores in zip(questions, query_vectors @ document_vectors.T, strict=True)
    }
    ranker = PilotRanker(passages, dense, "current")
    rows = []
    for text, question in questions.items():
        hybrid, dense_count, bm25_count = ranker.hybrid_query_with_counts(text, top_k=TOP_K, k=RRF_K)
        ranked = {
            "bm25": [row["id"] for row in ranker.lexical[text][:TOP_K]],
            "dense": dense[text][:TOP_K],
            "hybrid": [row["id"] for row in hybrid],
        }
        rows.append({
            "type": "question", "query_sha256": digest(text), **question,
            "candidate_counts": {"bm25": bm25_count, "dense": dense_count},
            "results": {mode: score(ranked[mode], question["relevant_chunk_ids"]) for mode in MODES},
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Create a UTF-8 result ledger at this path.")
    args = parser.parse_args()

    wiki = load_from_disk(str(args.wikipedia))
    arcd = load_from_disk(str(args.arcd))["validation"]
    header, articles, expected, questions, distractors = load_evaluation(wiki, arcd, args.cache)
    config = header["embedding"]
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_float32_matmul_precision("highest")
    encoder = SentenceTransformer(config["model"], revision=config["revision"], local_files_only=True, device=args.device)
    embeddings = EmbeddingInputs.resolve(
        encoder, config["model"], query_prompt=config["query_prompt"],
        passage_prompt=config["passage_prompt"], max_tokens=config["max_tokens"],
    )
    passages, provenance, distractor_rows = build_pool(wiki, articles, header, expected, distractors, embeddings)
    questions = evaluate(passages, questions, embeddings)
    chunk_ids = sorted({
        item for row in questions for mode in MODES for item in row["results"][mode]["ranking"]
    } | expected.keys())
    summary = {
        "type": "baseline", "schema_version": 1, "question_count": len(questions),
        "evidence_corpus_sha256": header["corpus_sha256"], "evidence_articles": len(articles),
        "distractor_snapshot": wiki.info.config_name, "distractor_articles": len(distractor_rows),
        "distractor_seed": SEED, "distractor_chunks_per_article_limit": DISTRACTOR_CHUNKS_PER_ARTICLE,
        "chunk_count": len(passages), "top_k": TOP_K, "branch_candidate_depth": 2 * TOP_K,
        "rrf_k": RRF_K, "bm25_tokenizer": "current", "dense_search": "exact_cosine",
        "device": args.device, "torch_version": str(torch.__version__),
        "embedding": config, "chunking": header["chunking"],
        "scores": {
            mode: {
                metric: sum(row["results"][mode][metric] for row in questions) / len(questions)
                for metric in ("recall_at_5", "mrr_at_5")
            }
            for mode in MODES
        },
    }
    rows = [summary, *distractor_rows, *(provenance[chunk_id] for chunk_id in chunk_ids), *questions]
    if args.output:
        write_jsonl(args.output, rows)
    else:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
