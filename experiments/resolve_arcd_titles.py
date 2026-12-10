"""Resolve the ARCD pilot's remaining title cases through Arabic Wikipedia."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from datasets import load_from_disk

from experiments.audit_arcd_coverage import anchored_matches, words_with_offsets
from experiments.compare_hybrid_normalization import FIXTURE, digest
from src.data.corpus_download import ARCD_CACHE_NAME, dataset_cache_path

API = "https://ar.wikipedia.org/w/api.php"
USER_AGENT = "ArRAG-Eval/0.1 (https://github.com/OoFa99/ArRAG-Eval)"
REVIEWED_LOCAL_ALIAS = "848158292770"
EXPECTED_CASES = 53

BLOCKS = frozenset("p li ul ol dl dd dt div section table tr th td caption br hr h1 h2 h3 h4 h5 h6".split())
SKIPPED = frozenset({"script", "style", "sup"})


class ArticleText(HTMLParser):
    """Keep visible article text, with boundaries between block elements."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skipped = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED:
            self.skipped.append(tag)
        elif not self.skipped and tag in BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skipped and tag == self.skipped[-1]:
            self.skipped.pop()
        elif not self.skipped and tag in BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipped:
            self.parts.append(data)


def api(**params):
    query = urlencode({"format": "json", "formatversion": 2, "maxlag": 5, **params})
    request = Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(3):
        delay = 2 ** attempt
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
            error = result.get("error")
            if error is None:
                time.sleep(0.25)
                return result
            if error["code"] not in {"maxlag", "ratelimited"} or attempt == 2:
                raise RuntimeError(f"Wikipedia API error: {error['code']}: {error.get('info')}")
        except HTTPError as error:
            if (error.code != 429 and not 500 <= error.code < 600) or attempt == 2:
                raise
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(min(delay, 30))


def selected_questions(arcd):
    records = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    pending = [
        row for row in records
        if row.get("exclusion") == "title_missing" and row["id"] != REVIEWED_LOCAL_ALIAS
    ]
    if len(pending) != EXPECTED_CASES or len({row["id"] for row in pending}) != EXPECTED_CASES:
        raise ValueError("The fixture does not contain the expected 53 unique unresolved title cases.")
    questions = {question["id"]: question for question in arcd}
    for row in pending:
        question = questions[row["id"]]
        if row["title"] != question["title"] or row["query_sha256"] != digest(question["question"]):
            raise ValueError(f"ARCD question differs from the fixture: {row['id']}")
    return [questions[row["id"]] for row in pending]


def resolve_titles(titles):
    ordered = list(dict.fromkeys(titles))
    resolved = {}
    for start in range(0, len(ordered), 20):
        batch = ordered[start:start + 20]
        query = api(
            action="query", titles="|".join(batch), redirects=1, prop="pageprops|revisions",
            ppprop="disambiguation", rvprop="ids|timestamp",
        )["query"]
        aliases = {row["from"]: row["to"] for row in query.get("normalized", [])}
        redirects = {row["from"]: row for row in query.get("redirects", [])}
        pages = {row["title"]: row for row in query["pages"]}

        for title in batch:
            normalized = aliases.get(title, title)
            canonical = normalized
            chain = []
            seen = set()
            while canonical in redirects and canonical not in seen:
                seen.add(canonical)
                step = redirects[canonical]
                chain.append(step)
                canonical = step["to"]

            page = pages.get(canonical, {})
            revision = next(iter(page.get("revisions", [])), {})
            if canonical in seen:
                status = "redirect_loop"
            elif not page or page.get("missing") or page.get("invalid"):
                status = "missing_or_invalid"
            elif page.get("ns") != 0:
                status = "outside_article_namespace"
            elif "disambiguation" in page.get("pageprops", {}):
                status = "ambiguous"
            else:
                status = "redirect" if chain else "direct"
                if "revid" not in revision:
                    raise ValueError(f"Wikipedia returned no revision for article {canonical!r}.")
            resolved[title] = {
                "title_status": status, "normalized_title": normalized, "canonical_title": canonical,
                "redirects": chain, "page_id": page.get("pageid"), "revision_id": revision.get("revid"),
                "revision_timestamp": revision.get("timestamp"),
            }
    return resolved


def revision_text(revision_id):
    page = api(action="parse", oldid=revision_id, prop="text|revid", disableeditsection=1)["parse"]
    if page["revid"] != revision_id:
        raise ValueError(f"Wikipedia returned revision {page['revid']} for {revision_id}.")
    parser = ArticleText()
    parser.feed(page["text"])
    parser.close()
    return "".join(parser.parts)


def check_questions(questions, review=False):
    resolutions = resolve_titles(question["title"] for question in questions)
    articles = {}
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for question in questions:
        metadata = resolutions[question["title"]]
        row = {
            "arcd_id": question["id"], "requested_title": question["title"], "checked_at_utc": checked_at,
            **metadata, "evidence_status": "title_unresolved",
        }
        if metadata["title_status"] in {"direct", "redirect"}:
            revision = metadata["revision_id"]
            if revision not in articles:
                rendered = revision_text(revision)
                articles[revision] = (sha256(rendered.encode()).hexdigest(), words_with_offsets(rendered), rendered)
            rendering_hash, words, rendering = articles[revision]
            spans = anchored_matches(question, words, window=6)
            short = [] if spans else anchored_matches(question, words, window=3)
            status = "long_context_match" if spans else "short_context_review" if short else "context_unresolved"
            row.update(evidence_status=status, rendered_text_sha256=rendering_hash, answer_spans=spans or short)
            if review and (spans or short):
                row["question_for_review"] = question["question"]
                row["answers_for_review"] = question["answers"]["text"]
                row["evidence_for_review"] = [
                    rendering[max(0, left - 85):right + 85] for left, right in spans or short
                ]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcd", type=Path, default=dataset_cache_path(ARCD_CACHE_NAME))
    parser.add_argument("--output", type=Path, help="Create a UTF-8 JSONL record at this path.")
    parser.add_argument("--review", action="store_true", help="Print matching excerpts to stdout for review.")
    args = parser.parse_args()
    questions = selected_questions(load_from_disk(str(args.arcd))["validation"])
    rows = list(check_questions(questions, review=args.review))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            for row in rows:
                public_row = {key: value for key, value in row.items() if not key.endswith("_for_review")}
                output.write(json.dumps(public_row, ensure_ascii=False) + "\n")
    if not args.output or args.review:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
