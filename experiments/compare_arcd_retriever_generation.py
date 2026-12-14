"""Compare BM25, dense, and hybrid answers with the same ARCD excerpt packer."""

import argparse
from pathlib import Path

from datasets import load_from_disk
from ollama import Client
from transformers import AutoTokenizer

from experiments import compare_arcd_passage_packing as packing
from experiments import run_arcd_generation_baseline as generation
from experiments.build_arcd_evidence_manifest import CACHE, read_jsonl, write_jsonl
from experiments.compare_hybrid_normalization import ROOT
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.preprocessing import preprocess_text

HYBRID_LEDGER = ROOT / "reports" / "arcd_passage_packing.jsonl"
METHODS = ("bm25", "dense", "hybrid")


def verified_hybrid_control(baseline):
    header, *rows = read_jsonl(HYBRID_LEDGER)
    settings = baseline["embedding"]
    if (
        header["type"] != "passage_packing_comparison"
        or header["evidence_corpus_sha256"] != baseline["evidence_corpus_sha256"]
        or header["retrieval_ledger_sha256"] != generation.digest(generation.BASELINE.read_text(encoding="utf-8"))
        or header["options"] != generation.OPTIONS
        or header["prompt_template"] != generation.PROMPT
        or header["answer_schema"] != generation.ANSWER_SCHEMA
        or header["think"] is not False
        or header["packing_token_ceiling"] != generation.CONTEXT_BUDGET
        or (header["packing_model"], header["packing_revision"]) != (settings["model"], settings["revision"])
    ):
        raise ValueError("Ranking, packing, or generation settings differ from the saved hybrid run.")
    controls = {row["query_sha256"]: row for row in rows if row.get("condition") == packing.STRATEGY}
    if len(rows) != len(controls) or len(controls) != baseline["question_count"]:
        raise ValueError("The hybrid result ledger must contain one row per frozen question.")
    return header, controls


def all_chunk_sources(wiki, cache, questions, hybrid_passages):
    needed = {
        chunk_id for question in questions for method in METHODS
        for chunk_id in question["results"][method]["ranking"]
    }
    refs = {
        row["chunk_id"]: row for row in read_jsonl(generation.BASELINE)
        if row["type"] == "ranked_chunk" and row["chunk_id"] in needed
    }
    if refs.keys() != needed:
        raise ValueError("The retrieval ledger lacks source offsets for some ranked chunks.")
    articles = {row["id"]: row for row in read_jsonl(cache)}
    missing = {row["article_id"] for row in refs.values()} - articles.keys()
    for index, article_id in enumerate(wiki["id"]):
        if article_id in missing:
            articles[article_id] = wiki[index]

    # generation.load_inputs checks the pinned and distractor article hashes before this step.
    sources = {}
    for chunk_id, ref in refs.items():
        article = articles[ref["article_id"]]
        start, end = ref["start_char"], ref["end_char"]
        if article.get("revision_id") != ref["revision_id"] or not 0 <= start < end <= len(article["text"]):
            raise ValueError(f"Source coordinates differ from the retrieval ledger: {chunk_id}")
        text = article["text"][start:end]
        if chunk_id in hybrid_passages and preprocess_text(text) != hybrid_passages[chunk_id]:
            raise ValueError(f"Packed source differs from the saved hybrid passage: {chunk_id}")
        sources[chunk_id] = packing.SourceChunk(ref["article_id"], ref["revision_id"], start, text)
    return sources


def prepare_comparison(questions, sources, tokenizer, controls):
    manifest = {row["id"]: row for row in read_jsonl(generation.MANIFEST) if row.get("status") == "chunk_mapped"}
    requests = []
    reused = []
    for index, question in enumerate(questions):
        identity = question["query_sha256"]
        gold = packing.gold_spans(question, manifest)
        previous = controls[identity]
        # Alternate the two new calls to avoid giving either method a fixed order.
        order = ("bm25", "dense", "hybrid") if index % 2 == 0 else ("dense", "bm25", "hybrid")
        for method in order:
            ranking = question["results"][method]["ranking"]
            excerpts, context = packing.pack_excerpts(question["question"], ranking, sources, tokenizer)
            supplied = [excerpt["chunk_id"] for excerpt in excerpts]
            prompt = generation.PROMPT.format(question=question["question"], evidence=context)
            ranked_spans = [
                sources[chunk_id].span(chunk_id, 0, len(sources[chunk_id].text)) for chunk_id in ranking
            ]
            request = {
                "type": "answer", "condition": method, "arcd_ids": question["arcd_ids"],
                "query_sha256": identity, "prompt_sha256": generation.digest(prompt),
                "source_ranking": ranking, "supplied_chunk_ids": supplied,
                "dropped_chunk_ids": [item for item in ranking if item not in supplied],
                "packing_token_count": generation.token_count(tokenizer, context),
                "full_answer_span_in_ranking": packing.retains_answer(ranked_spans, gold),
                "full_answer_span_retained": packing.retains_answer(excerpts, gold),
                "evidence_spans": excerpts, "reused": method == "hybrid",
            }
            if method == "hybrid":
                verified = (
                    "arcd_ids", "prompt_sha256", "source_ranking", "supplied_chunk_ids",
                    "dropped_chunk_ids", "packing_token_count", "full_answer_span_retained", "evidence_spans",
                )
                if any(previous[field] != request[field] for field in verified):
                    raise ValueError(f"Could not reproduce the saved hybrid prompt: {question['arcd_ids']}")
                outcomes = {
                    field: previous[field]
                    for field in (
                        "answer", "status", "exact_match", "token_f1", "error", "attempts",
                        "prompt_tokens", "completion_tokens", "elapsed_seconds",
                    )
                }
                reused.append({**request, **outcomes})
            requests.append((request, prompt, question["accepted"]))
    return requests, reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    wiki = load_from_disk(str(args.wikipedia))
    arcd = load_from_disk(str(args.arcd))["validation"]
    baseline, questions, hybrid_passages = generation.load_inputs(arcd, wiki, args.cache)
    control_header, controls = verified_hybrid_control(baseline)
    settings = baseline["embedding"]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], revision=settings["revision"], local_files_only=True,
    )
    sources = all_chunk_sources(wiki, args.cache, questions, hybrid_passages)
    requests, reused = prepare_comparison(questions, sources, tokenizer, controls)

    client = Client(host=generation.HOST, timeout=120.0)
    model = control_header["model"]
    if generation.installed_digest(client, model) != control_header["model_digest"]:
        raise ValueError("The installed model differs from the verified hybrid control.")
    header = {
        **control_header, "type": "retriever_generation_comparison", "conditions": list(METHODS),
        "planned_generations": len(requests) - len(reused), "comparison_rows": len(requests),
        "reused_hybrid_answers": len(reused),
        "hybrid_ledger_sha256": generation.digest(HYBRID_LEDGER.read_text(encoding="utf-8")),
    }
    if not args.resume:
        write_jsonl(args.output, [header, *reused])
    print(
        f"Verified {len(reused)} saved hybrid prompts. "
        f"Running or resuming {header['planned_generations']} new BM25 and dense calls.",
        flush=True,
    )
    generation.run_to_file(args.output, True, header, requests, client, model)


if __name__ == "__main__":
    main()
