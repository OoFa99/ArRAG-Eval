"""Build an evidence-verified ARCD expansion with article-disjoint splits."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys

from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

from experiments.audit_arcd_coverage import anchored_matches, words_with_offsets
from experiments.build_arcd_evidence_manifest import CACHE as PILOT_CACHE
from experiments.build_arcd_evidence_manifest import OVERLAP, CHUNK_SIZE, chunk_corpus, read_jsonl, write_jsonl
from experiments.compare_hybrid_normalization import FIXTURE, MODEL, REVISION, ROOT, digest
from experiments.resolve_arcd_titles import resolve_titles, revision_text
from experiments.run_arcd_generation_baseline import normalized_tokens
from src.data.corpus_download import ARCD_CACHE_NAME, dataset_cache_path
from src.retrieval.embedding_inputs import EmbeddingInputs

CACHE = ROOT / "data_store" / "arcd_expanded_articles.jsonl"
PILOT_MANIFEST = ROOT / "reports" / "arcd_evidence_manifest.jsonl"
TITLE_HISTORY = ROOT / "reports" / "arcd_title_resolution.jsonl"
MAX_SCREENED = 200
TARGET_VERIFIED = 80
SEED = 73
STOPWORDS = frozenset("ما ماذا متي كيف من اين كم هو هي عن في الي كان كانت الذي التي هل اي علي".split())
MANUAL_EXCLUSIONS = {
    "577171301774": "The question asks for a birth date without identifying the person.",
    "708697573137": "The question does not identify the procedure.",
    "912839867109": "The question does not identify the group whose members it asks about.",
    "697729045959": "The question does not identify the organization or its sections.",
    "188260747433": "The question does not identify the poem or line.",
    "306170704708": "The question leaves both the speaker and the statement unnamed.",
    "764825066316": "The annotated fragment names participants but omits the event requested.",
    "905751319548": "The question does not identify the club.",
    "636383289840": "The question lacks the context that identifies the caravan and its mission.",
    "762798073678": "The question lacks the context that identifies which reconnaissance mission it refers to.",
    "36719092429": "The source describes the person as one of the best; the question asks for an unqualified best.",
    "221142147963": "The question omits the topic of Guevara's opinion.",
    "562307963806": "The question omits the specific procedure and the annotation is a clipped list.",
    "471623198503": "The question asks about both Syria and Palestine, while the passage explains the latter name.",
    "314378784131": "The question does not name the tournament.",
    "269044485533": "The annotation starts inside a list and omits the main description that precedes it.",
    "238442459361": "The question does not name the country elected to the council.",
    "319590745908": "The question does not identify the sport.",
    "996464490905": "The question does not identify the person who took part in the wars.",
    "150049042035": "The question omits the person and the topic.",
    "944845320992": "The question does not identify the person.",
    "911235385882": "The question does not identify the actor.",
    "266408686294": "The annotation gives Vienna's population, while the question asks for Austria's.",
    "947686445486": "The annotated answer starts after the verb that says he failed, which is the requested outcome.",
}
SHORT_APPROVALS = {
    "327633895126": "The passage explicitly states China's area and preserves the unit.",
    "623302809357": "The passage directly gives the World Cup's recurrence and its starting year.",
    "296998266811": "The passage explicitly identifies the euro as the most widely used currency in Europe.",
    "891314418070": "The passage gives the year the Emirate of Transjordan was founded.",
    "928735520035": "The introduction explicitly presents the term as another name for Christianity.",
    "252416474820": "The passage identifies a hadith as the source of the name.",
}
ALTERNATE_APPROVALS = {
    "362792193717": ((37740, 37743),),
    "229894899281": ((30512, 30540),),
    "891314418070": ((1717, 1721),),
}
CONTEXT_APPROVALS = {
    "73656955765": (1334, 1375, "The passage dates the breakup of the troupe to 1970."),
    "372624507010": (2562, 2578, "The passage names Mothering Sunday in the European Christian context."),
    "105673018704": (3714, 3729, "The title is explicitly attributed to Israeli usage."),
    "832968628894": (1797, 1806, "The passage gives the approximate number of the poet's poems."),
    "621483269597": (1600, 1621, "The passage identifies Genghis Khan as the founder of the named empire."),
    "14116812600": (5826, 5840, "The source directly characterizes Mubarak's rule."),
    "101765027998": (7479, 7509, "The narrative names the creature in the scene asked about."),
    "891889291512": (1574, 1579, "The year appears as the end of Genghis Khan's lifespan."),
    "180300657120": (3980, 3997, "The description directly applies to the Umayyad period."),
    "941920167348": (7668, 7716, "The passage names whom the Prophet met at Jerusalem."),
    "439340319273": (4217, 4228, "The source identifies Europe as a major theater of both wars."),
    "243469500443": (3627, 3679, "The introductory passage explicitly labels the official name."),
    "970657800921": (3233, 3246, "The text names Liverpool's stadium and describes its use for official matches."),
    "502597539832": (5258, 5270, "The closing date in the lifespan is explicitly given."),
    "301160767646": (1800, 1827, "The source dates the first settlement of the area."),
    "248723650065": (2988, 3006, "The introduction identifies the continent."),
    "843061378743": (1392, 1395, "The birth year is the first Gregorian date in the lifespan."),
    "689882889116": (2500, 2527, "The introduction labels the name as Ronaldo's nickname."),
    "570613924812": (6031, 6044, "The passage explicitly labels the Greek term."),
    "706866058145": (884, 894, "The introduction explicitly identifies the community as the second largest."),
    "98880741533": (3932, 3936, "A separate sentence explicitly states who revealed the Quran."),
}
MANUAL_ANSWERS = {
    "439340319273": "بشكل كبير في أوروبا",
    "945533866108": "نعم",
    "800696597076": "نعم",
}
REVIEW_CORPUS_SHA256 = "3bd7c98d8632a079b03fb1033b8e330e06b860a06b3057cfc200d096c01f7923"


def normalized_question(text):
    return " ".join(normalized_tokens(text))


def sample_questions(arcd, pilot_ids):
    groups = defaultdict(list)
    for row in arcd:
        if row["id"] not in pilot_ids:
            groups[" ".join(row["title"].split())].append(row)
    rng = random.Random(SEED)
    titles = sorted(groups)
    rng.shuffle(titles)
    queues = deque()
    for title in titles:
        options = sorted(groups[title], key=lambda row: row["id"])
        rng.shuffle(options)
        queues.append(deque(options))
    selected = []
    while queues and len(selected) < MAX_SCREENED:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def fetch_cache(questions, pilot):
    requested = [" ".join(question["title"].split()) for question in questions]
    resolutions = resolve_titles(requested)
    prior = {article["id"]: article for article in pilot}
    articles = {}
    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for lookup in resolutions.values():
        if lookup["title_status"] not in {"direct", "redirect"}:
            continue
        article_id = str(lookup["page_id"])
        if article_id in articles:
            continue
        if article_id in prior:
            article = prior[article_id]
            if digest(article["text"]) != article["text_sha256"]:
                raise ValueError(f"Pilot text hash differs for {article_id}.")
        else:
            revision = lookup["revision_id"]
            text = revision_text(revision)
            article = {
                "id": article_id, "title": lookup["canonical_title"], "revision_id": revision,
                "revision_timestamp": lookup["revision_timestamp"], "url": f"https://ar.wikipedia.org/?oldid={revision}",
                "text": text, "text_sha256": digest(text), "fetched_at_utc": saved_at,
            }
        articles[article_id] = {**article, "type": "article"}
        if len(articles) % 10 == 0:
            print(f"Pinned {len(articles)} articles.", file=sys.stderr, flush=True)
    return [
        {"type": "cache", "schema_version": 1, "seed": SEED, "question_ids": [q["id"] for q in questions]},
        *({"type": "title", "requested_title": title, **record} for title, record in sorted(resolutions.items())),
        *(articles[article_id] for article_id in sorted(articles)),
    ]


def load_cache(path, questions):
    header, *rows = read_jsonl(path)
    if header["seed"] != SEED or header["question_ids"] != [row["id"] for row in questions]:
        raise ValueError("The cached article set belongs to a different ARCD sample.")
    articles = [row for row in rows if row["type"] == "article"]
    if len({row["id"] for row in articles}) != len(articles):
        raise ValueError("The article cache contains conflicting page records.")
    for row in articles:
        if digest(row["text"]) != row["text_sha256"] or not row["revision_id"] or not row["text"].strip():
            raise ValueError(f"Pinned text or revision is invalid for article {row['id']}.")
    titles = {row["requested_title"]: row for row in rows if row["type"] == "title"}
    if set(titles) != {" ".join(row["title"].split()) for row in questions}:
        raise ValueError("The title cache does not cover every sampled question.")
    return articles, titles


def answer_kind(question, references):
    terms = set(normalized_tokens(question))
    if "متي" in terms or terms & {"عام", "سنة", "تاريخ"}:
        return "date_or_time"
    if terms & {"كم", "نسبة", "عدد", "مقدار"}:
        return "number"
    if terms & {"امثلة", "اهم", "انواع", "المؤسسات", "اذكر"} or any(x.count("،") >= 2 for x in references):
        return "list"
    if terms & {"اسم", "من", "اين", "لقب"}:
        return "name_or_place"
    return "other"


def accepted_answers(question, supported):
    answers = {}
    is_temporal = answer_kind(question["question"], question["answers"]["text"]) == "date_or_time"
    for raw in question["answers"]["text"]:
        tokens = normalized_tokens(raw)
        if not tokens or tuple(tokens) not in supported:
            continue
        answers.setdefault(" ".join(tokens), {"text": raw.strip(), "source": "arcd"})
        year = re.fullmatch(r"(?:(?:في )?(?:عام|العام|سنة|السنة) |في )([0-9]{4})", " ".join(tokens))
        if is_temporal and year:
            number = year.group(1)
            answers.setdefault(number, {"text": number, "source": "verified_year_shorthand"})
    if answers and question["id"] in MANUAL_ANSWERS:
        concise = MANUAL_ANSWERS[question["id"]]
        answers.setdefault(normalized_question(concise), {"text": concise, "source": "reviewed_concise"})
    return list(answers.values())


def evidence_records(spans, chunks, words):
    results = []
    for start, end in spans:
        inside = [index for index, (_, left, right) in enumerate(words) if start <= left and right <= end]
        if not inside:
            continue
        near_left = words[max(0, inside[0] - 2)][1]
        near_right = words[min(len(words) - 1, inside[-1] + 2)][2]
        labels = [
            chunk["chunk_id"] for chunk in chunks
            if chunk["start_char"] <= near_left and near_right <= chunk["end_char"]
        ]
        if labels:
            results.append({"start_char": start, "end_char": end, "chunk_ids": labels})
    return results


def alternate_spans(question, words, primary, chunks):
    terms = set(normalized_tokens(question["question"])) - STOPWORDS
    tokens = [word for word, _, _ in words]
    primary_ids = {label for span in primary for label in span["chunk_ids"]}
    primary_intervals = {(span["start_char"], span["end_char"]) for span in primary}
    candidates = {}
    for raw in question["answers"]["text"]:
        answer = [word for word, _, _ in words_with_offsets(raw)]
        if not answer:
            continue
        distinct_terms = terms - set(normalized_tokens(raw))
        if not distinct_terms:
            continue
        for index, word in enumerate(tokens):
            right = index + len(answer)
            if word != answer[0] or tokens[index:right] != answer:
                continue
            interval = (words[index][1], words[right - 1][2])
            if interval in primary_intervals:
                continue
            nearby = words[max(0, index - 18):right + 18]
            overlap = len(distinct_terms.intersection(normalized_tokens(" ".join(item[0] for item in nearby))))
            if overlap < min(2, len(distinct_terms)):
                continue
            for span in evidence_records([interval], chunks, words):
                if set(span["chunk_ids"]) - primary_ids:
                    candidates[interval] = (overlap, span)
    return [span for _, span in sorted(candidates.values(), key=lambda item: (-item[0], item[1]["start_char"]))[:2]]


def label_questions(questions, articles, titles, chunks, old_article_ids, pilot_texts, review):
    sources = {article["id"]: article for article in articles}
    token_cache = {}
    seen = set(pilot_texts)
    for question in questions:
        title = " ".join(question["title"].split())
        lookup = titles[title]
        question_id = question["id"]
        text_key = normalized_question(question["question"])
        row = {
            "type": "question", "id": question_id, "question_sha256": digest(question["question"]),
            "requested_title": question["title"], "title_status": lookup["title_status"],
        }
        if text_key in seen:
            yield {**row, "status": "duplicate_question"}
            continue
        article = sources.get(str(lookup["page_id"]))
        if article is None or lookup["title_status"] not in {"direct", "redirect"}:
            yield {**row, "status": "title_unresolved"}
            continue
        article_id = article["id"]
        if article_id not in token_cache:
            token_cache[article_id] = words_with_offsets(article["text"])
        words = token_cache[article_id]
        article_chunks = chunks.get(article_id, [])
        long = anchored_matches(question, words, window=6)
        short = [] if long else anchored_matches(question, words, window=3)
        confirmation = CONTEXT_APPROVALS.get(question_id)
        context_reviewed = [confirmation[:2]] if confirmation else []
        primary = evidence_records(long or short or context_reviewed, article_chunks, words)
        supported = {
            tuple(normalized_tokens(article["text"][span["start_char"]:span["end_char"]]))
            for span in primary
        }
        references = accepted_answers(question, supported)
        alternatives = alternate_spans(question, words, primary, article_chunks) if primary else []
        reviewed = []
        approved = ALTERNATE_APPROVALS.get(question_id, ())
        for span in alternatives:
            if (span["start_char"], span["end_char"]) in approved:
                reviewed.append({**span, "label_source": "manual_alternate"})
        if len(reviewed) != len(approved):
            raise ValueError(f"Reviewed alternate text differs for {question_id}.")

        if question_id in MANUAL_EXCLUSIONS:
            status = "manual_exclusion"
            row["review_note"] = MANUAL_EXCLUSIONS[question_id]
        elif not (long or short or context_reviewed):
            status = "context_unverified"
        elif not primary:
            status = "answer_not_in_chunk"
        elif not references:
            status = "reference_unverified"
        elif short and question_id not in SHORT_APPROVALS:
            status = "short_context_review"
        else:
            status = "verified"
            seen.add(text_key)

        row.update(
            status=status, article_id=article_id, revision_id=article["revision_id"],
            split=("development" if article_id in old_article_ids else "held_out") if status == "verified" else None,
            alignment="long" if long else "short" if short else "context_reviewed" if confirmation else None,
            primary_evidence=primary, reviewed_alternate_evidence=reviewed,
            pending_alternative_count=len(alternatives) - len(reviewed),
        )
        if status == "verified":
            if short:
                row["review_note"] = SHORT_APPROVALS[question_id]
            elif confirmation:
                row["review_note"] = confirmation[2]
            row["answer_type"] = answer_kind(question["question"], question["answers"]["text"])
            row["accepted_answers"] = references
            row["relevant_chunk_ids"] = sorted({chunk for item in [*primary, *reviewed] for chunk in item["chunk_ids"]})
        if review and primary:
            row["for_review"] = {
                "question": question["question"], "references": question["answers"]["text"],
                "primary": [
                    article["text"][max(0, span["start_char"] - 90):span["end_char"] + 90] for span in primary
                ],
                "alternatives": [
                    (span["start_char"], span["end_char"],
                     article["text"][max(0, span["start_char"] - 100):span["end_char"] + 100])
                    for span in alternatives
                ],
            }
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--fetch", action="store_true", help="Fetch pinned article text into a new local cache.")
    parser.add_argument("--output", type=Path, help="Create the benchmark JSONL at this path.")
    parser.add_argument("--review", action="store_true", help="Show material for question and evidence review.")
    args = parser.parse_args()

    arcd = load_from_disk(str(args.arcd))["validation"]
    pilot_questions = {row["id"] for row in read_jsonl(FIXTURE) if row["type"] == "question"}
    pilot_texts = {normalized_question(row["question"]) for row in arcd if row["id"] in pilot_questions}
    questions = sample_questions(arcd, pilot_questions)
    pilot = read_jsonl(PILOT_CACHE)
    previous_article_ids = {row["id"] for row in pilot} | {
        str(row["page_id"]) for row in read_jsonl(TITLE_HISTORY) if row.get("page_id") is not None
    }
    if args.fetch:
        if args.cache.exists():
            raise FileExistsError(f"Pinned cache already exists: {args.cache}")
        write_jsonl(args.cache, fetch_cache(questions, pilot))
    articles, titles = load_cache(args.cache, questions)
    model = SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device="cpu")
    embeddings = EmbeddingInputs.resolve(model, MODEL)
    corpus_hash, chunks = chunk_corpus(articles, embeddings)
    if REVIEW_CORPUS_SHA256 is not None and corpus_hash != REVIEW_CORPUS_SHA256:
        raise ValueError("Manual decisions apply to a different pinned corpus.")
    rows = list(label_questions(questions, articles, titles, chunks, previous_article_ids, pilot_texts, args.review))
    verified = [row for row in rows if row["status"] == "verified"]
    development = {row["article_id"] for row in verified if row["split"] == "development"}
    held_out = {row["article_id"] for row in verified if row["split"] == "held_out"}
    if (development | previous_article_ids) & held_out:
        raise ValueError("An article appears in both the development and held-out sets.")
    prior_slots = {row["query_sha256"] for row in read_jsonl(PILOT_MANIFEST) if row.get("status") == "chunk_mapped"}
    header = {
        "type": "benchmark_manifest", "schema_version": 1, "seed": SEED,
        "dataset": "ARCD", "split": "validation", "dataset_fingerprint": arcd._fingerprint,
        "question_ids": [question["id"] for question in questions], "target_verified": TARGET_VERIFIED,
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "verified_by_split": dict(Counter(row["split"] for row in verified)),
        "articles_by_split": {"development": len(development), "held_out": len(held_out)},
        "previous_development_question_count": len(prior_slots),
        "article_count": len(articles), "chunk_count": sum(map(len, chunks.values())), "corpus_sha256": corpus_hash,
        "chunking": {"strategy": "fixed", "chunk_size_words": CHUNK_SIZE, "overlap_words": OVERLAP},
        "embedding": {
            "model": MODEL, "revision": REVISION, "max_tokens": embeddings.max_tokens,
            "query_prompt": embeddings.query_prompt, "passage_prompt": embeddings.passage_prompt,
        },
    }
    pinned = [{key: value for key, value in article.items() if key != "text"} for article in articles]
    if args.output:
        write_jsonl(args.output, [
            header, *pinned, *({key: value for key, value in row.items() if key != "for_review"} for row in rows),
        ])
    if args.review or not args.output:
        for row in [header, *pinned, *rows]:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
