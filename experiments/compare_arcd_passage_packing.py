"""Compare whole chunks and query-aware excerpts on the saved ARCD hybrid rankings."""

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re

from datasets import load_from_disk
from ollama import Client
from transformers import AutoTokenizer

from experiments import run_arcd_generation_baseline as generation
from experiments.build_arcd_evidence_manifest import CACHE, read_jsonl
from experiments.compare_hybrid_normalization import ROOT
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.preprocessing import preprocess_text

CONTROL = ROOT / "reports" / "arcd_generation_baseline.jsonl"
STRATEGY = "query_aware_excerpt"
STOPWORDS = frozenset("ما ماذا كيف متي هل من في علي الي عن هذا هذه هو هي كان كانت الذي التي كم ثم اي".split())
BOUNDARY = re.compile(r"[.!?؟؛]+(?=\s)|\n+|$")
WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class SourceChunk:
    article_id: str
    revision_id: int | None
    start_char: int
    text: str

    def span(self, chunk_id, start, end):
        return {
            "chunk_id": chunk_id, "article_id": self.article_id, "revision_id": self.revision_id,
            "start_char": self.start_char + start, "end_char": self.start_char + end,
        }


@dataclass(frozen=True)
class Excerpt:
    start: int
    end: int
    block: str
    tokens: int
    match_score: float

    def priority(self):
        return (-self.match_score, -self.tokens, self.start, self.end)


def load_chunk_sources(wiki, cache, questions, passages):
    ids = {chunk for question in questions for chunk in question["results"]["hybrid"]["ranking"]}
    chunks = {
        row["chunk_id"]: row for row in read_jsonl(generation.BASELINE)
        if row["type"] == "ranked_chunk" and row["chunk_id"] in ids
    }
    articles = {row["id"]: row for row in read_jsonl(cache)}
    missing = {row["article_id"] for row in chunks.values()} - articles.keys()
    for index, article_id in enumerate(wiki["id"]):
        if article_id in missing:
            articles[article_id] = wiki[index]

    sources = {}
    for chunk_id, row in chunks.items():
        article = articles[row["article_id"]]
        start, end = row["start_char"], row["end_char"]
        text = article["text"][start:end]
        if preprocess_text(text) != passages[chunk_id] or article.get("revision_id") != row["revision_id"]:
            raise ValueError(f"Excerpt source differs from the frozen passage: {chunk_id}")
        sources[chunk_id] = SourceChunk(row["article_id"], row["revision_id"], start, text)
    if set(sources) != ids:
        raise ValueError("The baseline is missing source coordinates for a hybrid candidate.")
    return sources


def sentence_spans(text):
    start = 0
    for boundary in BOUNDARY.finditer(text):
        end = boundary.end()
        segment = text[start:end]
        if segment.strip():
            yield start + len(segment) - len(segment.lstrip()), start + len(segment.rstrip())
        start = end


def excerpt_ranges(text):
    sentences = list(sentence_spans(text))
    if not sentences:
        return []
    ranges = {(sentences[0][0], sentences[-1][1])}
    for index, (start, end) in enumerate(sentences):
        for _, last_end in sentences[index:index + 3]:
            ranges.add((start, last_end))
        # Long sentences can exceed a quota on their own.
        words = list(WORD.finditer(text, start, end))
        for width in (24, 48):
            if len(words) <= width:
                continue
            offsets = range(0, len(words) - width + 1, width // 2)
            for offset in {*offsets, len(words) - width}:
                ranges.add((words[offset].start(), words[offset + width - 1].end()))
    return sorted(ranges)


def query_weights(question, sources):
    terms = {word for word in generation.normalized_tokens(question) if len(word) >= 2 or word.isdigit()} - STOPWORDS
    frequency = Counter()
    for source in sources:
        frequency.update(terms.intersection(generation.normalized_tokens(source.text)))
    return {word: 1.0 + math.log((len(sources) + 1) / (frequency[word] + 1)) for word in sorted(terms)}


def candidate_excerpts(rank, source, weights, tokenizer):
    choices = []
    for start, end in excerpt_ranges(source.text):
        text = preprocess_text(source.text[start:end])
        if not text:
            continue
        block = f"[Passage {rank}]\n{text}"
        tokens = generation.token_count(tokenizer, block)
        terms = set(generation.normalized_tokens(text))
        match_score = sum(weight for word, weight in weights.items() if word in terms)
        choices.append(Excerpt(start, end, block, tokens, match_score))
    return sorted(choices, key=Excerpt.priority)


def render(excerpts):
    return "\n\n".join(excerpt.block for excerpt in excerpts if excerpt is not None)


def pack_excerpts(question, ranking, sources, tokenizer):
    budget = generation.CONTEXT_BUDGET
    weights = query_weights(question, [sources[chunk_id] for chunk_id in ranking])
    options = [
        candidate_excerpts(rank, sources[chunk_id], weights, tokenizer)
        for rank, chunk_id in enumerate(ranking, start=1)
    ]
    # Leave a small allowance for tokenizer boundaries between rendered blocks.
    quota = budget // len(ranking) - 4
    selected = [next((candidate for candidate in choices if candidate.tokens <= quota), None) for choices in options]
    context = render(selected)
    if generation.token_count(tokenizer, context) > budget:
        raise ValueError("Initial excerpt allocation exceeded the packing ceiling.")

    # Fill spare room in retrieval order without removing another passage's allocation.
    for index, choices in enumerate(options):
        current = selected[index]
        current_count = generation.token_count(tokenizer, context)
        for candidate in choices:
            if current is not None and candidate.priority() >= current.priority():
                break
            if candidate.tokens > budget - current_count + (current.tokens if current else 0) + 4:
                continue
            proposed = [*selected[:index], candidate, *selected[index + 1:]]
            rendered = render(proposed)
            if generation.token_count(tokenizer, rendered) <= budget:
                selected, context = proposed, rendered
                break

    spans = []
    for chunk_id, excerpt in zip(ranking, selected, strict=True):
        if excerpt:
            spans.append(sources[chunk_id].span(chunk_id, excerpt.start, excerpt.end))
    if not spans:
        raise ValueError("No excerpts fit the experiment's packing ceiling.")
    return spans, context


def gold_spans(question, manifest):
    rows = [manifest[arcd_id] for arcd_id in question["arcd_ids"]]
    return [
        (row["article_id"], row["revision_id"], span["start_char"], span["end_char"])
        for row in rows for span in row["spans"]
    ]


def retains_answer(excerpts, gold):
    return any(
        excerpt["article_id"] == article and excerpt["revision_id"] == revision
        and excerpt["start_char"] <= start < end <= excerpt["end_char"]
        for excerpt in excerpts for article, revision, start, end in gold
    )


def requests_for_comparison(questions, passages, sources, tokenizer, controls, manifest):
    requests = []
    for question in questions:
        identity = question["query_sha256"]
        previous = controls[identity]
        ranking = question["results"]["hybrid"]["ranking"]
        kept, dropped, context, tokens = generation.pack(ranking, passages, tokenizer)
        old_prompt = generation.PROMPT.format(question=question["question"], evidence=context)
        if (
            generation.digest(old_prompt) != previous["prompt_sha256"] or kept != previous["supplied_chunk_ids"]
            or dropped != previous["dropped_chunk_ids"] or tokens != previous["packing_token_count"]
        ):
            raise ValueError(f"The saved whole-chunk control could not be reproduced: {question['arcd_ids']}")
        whole_spans = [sources[chunk_id].span(chunk_id, 0, len(sources[chunk_id].text)) for chunk_id in kept]

        excerpts, context = pack_excerpts(question["question"], ranking, sources, tokenizer)
        excerpt_ids = [excerpt["chunk_id"] for excerpt in excerpts]
        prompt = generation.PROMPT.format(question=question["question"], evidence=context)
        gold = gold_spans(question, manifest)
        control = {
            key: previous[key]
            for key in (
                "arcd_ids", "prompt_sha256", "supplied_chunk_ids", "dropped_chunk_ids", "packing_token_count",
                "labeled_chunk_in_prompt", "status", "answer", "exact_match", "token_f1",
                "prompt_tokens", "completion_tokens", "elapsed_seconds", "error",
            )
        }
        control.update(evidence_spans=whole_spans, full_answer_span_retained=retains_answer(whole_spans, gold))
        request = {
            "type": "answer", "condition": STRATEGY, "arcd_ids": question["arcd_ids"],
            "query_sha256": identity, "prompt_sha256": generation.digest(prompt),
            "source_ranking": ranking, "supplied_chunk_ids": excerpt_ids,
            "dropped_chunk_ids": [chunk for chunk in ranking if chunk not in excerpt_ids],
            "packing_token_count": generation.token_count(tokenizer, context),
            "labeled_chunk_in_source_ranking": previous["labeled_chunk_in_source_ranking"],
            "full_answer_span_retained": retains_answer(excerpts, gold),
            "evidence_spans": excerpts, "whole_chunk_control": control,
        }
        requests.append((request, prompt, question["accepted"]))
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    previous_header, *previous_rows = read_jsonl(CONTROL)
    if (
        previous_header["options"] != generation.OPTIONS or previous_header["prompt_template"] != generation.PROMPT
        or previous_header["answer_schema"] != generation.ANSWER_SCHEMA or previous_header["think"] is not False
        or previous_header["packing_token_ceiling"] != generation.CONTEXT_BUDGET
        or previous_header["retrieval_ledger_sha256"] != generation.digest(generation.BASELINE.read_text(encoding="utf-8"))
    ):
        raise ValueError("The current generation settings or rankings differ from the saved control.")
    controls = {row["query_sha256"]: row for row in previous_rows if row["condition"] == "retrieved"}
    wiki = load_from_disk(str(args.wikipedia))
    arcd = load_from_disk(str(args.arcd))["validation"]
    baseline, questions, passages = generation.load_inputs(arcd, wiki, args.cache)
    if len(controls) != len(questions):
        raise ValueError("The saved control does not cover the baseline questions.")
    settings = baseline["embedding"]
    if (settings["model"], settings["revision"]) != (previous_header["packing_model"], previous_header["packing_revision"]):
        raise ValueError("The baseline tokenizer differs from the saved control.")
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], revision=settings["revision"], local_files_only=True,
    )
    sources = load_chunk_sources(wiki, args.cache, questions, passages)
    manifest = {row["id"]: row for row in read_jsonl(generation.MANIFEST) if row.get("status") == "chunk_mapped"}
    requests = requests_for_comparison(questions, passages, sources, tokenizer, controls, manifest)

    model = previous_header["model"]
    client = Client(host=generation.HOST, timeout=120.0)
    if generation.installed_digest(client, model) != previous_header["model_digest"]:
        raise ValueError("The installed Ollama model digest differs from the saved control.")
    header = {
        **previous_header, "type": "passage_packing_comparison", "planned_generations": len(requests),
        "conditions": ["whole_chunk_control", STRATEGY],
        "control_ledger_sha256": generation.digest(CONTROL.read_text(encoding="utf-8")),
    }
    print(f"Reproduced {len(requests)} control prompts. Starting the excerpt comparison.", flush=True)
    generation.run_to_file(args.output, args.resume, header, requests, client, model)


if __name__ == "__main__":
    main()
