"""Audit why ARCD evidence did not align to the local Wikipedia snapshot."""

import argparse
from collections import Counter, defaultdict
from difflib import get_close_matches
import json
from pathlib import Path
import re
import unicodedata

from datasets import load_from_disk

from experiments.compare_hybrid_normalization import FIXTURE, prepare_fixture
from src.data.corpus_download import ARCD_CACHE_NAME, WIKIPEDIA_CACHE_NAME, dataset_cache_path
from src.data.preprocessing import normalize_arabic_characters


def words_with_offsets(text):
    """Normalize Unicode, spaces and punctuation while retaining raw source offsets."""
    cleaned = []
    offsets = []
    for offset, char in enumerate(text):
        for normalized in unicodedata.normalize("NFKC", char).casefold():
            if normalized == "ـ" or unicodedata.category(normalized) in {"Mn", "Cf"}:
                continue
            cleaned.append(normalized)
            offsets.append(offset)
    return [
        (match.group(), offsets[match.start()], offsets[match.end() - 1] + 1)
        for match in re.finditer(r"[^\W_]+", "".join(cleaned))
    ]


def title_key(title):
    return " ".join(word for word, _, _ in words_with_offsets(normalize_arabic_characters(title)))


def anchored_matches(question, article_words, window):
    """Find unique answer spans supported by adjacent normalized context tokens."""
    context = question["context"]
    context_words = words_with_offsets(context)
    context_tokens = [word for word, _, _ in context_words]
    article_tokens = [word for word, _, _ in article_words]
    matches = set()
    answers = question["answers"]
    for answer, start in zip(answers["text"], answers["answer_start"], strict=True):
        end = start + len(answer)
        if start < 0 or not answer.strip() or context[start:end] != answer:
            continue
        inside = [
            index for index, (_, left, right) in enumerate(context_words)
            if start <= left and right <= end
        ]
        if not inside or context_tokens[inside[0]:inside[-1] + 1] != [
            word for word, _, _ in words_with_offsets(answer)
        ]:
            continue
        first, last = inside[0], inside[-1] + 1
        left, right = max(0, first - window), min(len(context_words), last + window)
        if (first - left) + (right - last) < window:
            continue
        anchor = context_tokens[left:right]
        width = len(anchor)
        found = [
            index for index, word in enumerate(article_tokens)
            if word == anchor[0] and article_tokens[index:index + width] == anchor
        ]
        if len(found) == 1:
            index = found[0]
            matches.add((article_words[index + first - left][1], article_words[index + last - left - 1][2]))
    return sorted(matches)


def audit(wiki, arcd, fixture):
    if fixture != prepare_fixture(wiki, arcd):
        raise ValueError("The local sources do not reproduce the frozen pilot fixture.")
    wiki_indices = defaultdict(list)
    normalized_indices = defaultdict(list)
    for index, title in enumerate(wiki["title"]):
        wiki_indices[" ".join(title.split())].append(index)
        normalized_indices[title_key(title)].append(index)
    questions = {row["id"]: row for row in arcd}
    article_words = {}
    results = []

    for row in fixture:
        if row["type"] != "question":
            continue
        question = questions[row["id"]]
        title = row["title"]
        item = {"id": row["id"], "question": question["question"], "title": title}
        if "exclusion" not in row:
            results.append({
                **item, "outcome": "pilot_verified",
                "article_id": row["article_id"], "answer_spans": row["answer_spans"],
            })
            continue

        indices = wiki_indices[" ".join(title.split())]
        if len(indices) == 1:
            article = wiki[indices[0]]
            article_id = article["id"]
            if article_id not in article_words:
                article_words[article_id] = words_with_offsets(article["text"])
            words = article_words[article_id]
            long_matches = anchored_matches(question, words, window=6)
            short_matches = [] if long_matches else anchored_matches(question, words, window=3)
            if long_matches:
                outcome = "normalized_context_verified"
            elif short_matches:
                outcome = "short_context_review"
            else:
                outcome = "context_unresolved"
            results.append({
                **item, "outcome": outcome, "article_id": article_id,
                "answer_spans": long_matches or short_matches,
            })
            continue

        key = title_key(title)
        candidate_keys = [key] if key in normalized_indices else get_close_matches(
            key, normalized_indices, n=3, cutoff=0.82,
        )
        proposals = []
        for candidate_key in candidate_keys:
            for index in normalized_indices[candidate_key]:
                article = wiki[index]
                article_id = article["id"]
                if article_id not in article_words:
                    article_words[article_id] = words_with_offsets(article["text"])
                proposals.append({
                    "title": article["title"], "article_id": article_id,
                    "normalized_title_equal": key == candidate_key,
                    "answer_spans": anchored_matches(question, article_words[article_id], window=6),
                })
        results.append({
            **item, "outcome": "title_candidates_review" if proposals else "title_unresolved",
            "candidates": proposals,
        })

    return {"outcomes": dict(Counter(row["outcome"] for row in results)), "questions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--wikipedia", type=Path, default=dataset_cache_path(WIKIPEDIA_CACHE_NAME))
    args = parser.parse_args()
    fixture = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    wiki = load_from_disk(str(args.wikipedia))
    arcd = load_from_disk(str(args.arcd))["validation"]
    print(json.dumps(audit(wiki, arcd, fixture), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
