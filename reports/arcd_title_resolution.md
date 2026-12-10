# ARCD title resolution against Arabic Wikipedia

This follow-up checks the 53 ARCD questions that were still pending title resolution after the [local coverage audit](arcd_coverage_audit.md). It queries live Arabic Wikipedia in batches, follows confirmed redirects, and fetches the rendered revision identified by the lookup for each distinct resolved article. The earlier audit used a local 5,000-article `20231101.ar` snapshot. The two coverage counts use different source material.

## Method

1. Read the frozen pilot fixture and select its 54 missing-title cases, minus the one title alias accepted in the previous audit.
2. Resolve each distinct requested title through the Wikimedia API. Record the title, redirect chain, page ID, revision ID, revision timestamp, and lookup time.
3. Check the annotated answer and nearby words using the [coverage audit matcher](../experiments/audit_arcd_coverage.py). A longer match requires a unique normalized answer and surrounding text. A shorter match requires review. Disambiguation pages and articles outside the main namespace are unresolved.
4. Keep the lookup result separate from the evidence result. Answer spans in the [JSONL record](arcd_title_resolution.jsonl) are character offsets into the extracted rendered text. The rendering hash can detect changes if the same revision renders differently later.

Run from the repository root with the local ARCD cache and network access:

```sh
python -m experiments.resolve_arcd_titles
```

Use `--review` to print excerpts and `--output PATH` to create a separate JSONL record. See the [MediaWiki query documentation](https://www.mediawiki.org/wiki/API:Query) and [revision parsing documentation](https://www.mediawiki.org/wiki/API:Parsing_wikitext).

## Results

The December 10, 2026 lookup resolved all 30 distinct requested titles to 30 article revisions, covering all 53 questions.

| Title outcome | Questions | Distinct requested titles |
|---|---:|---:|
| Direct match | 51 | 28 |
| Redirect | 2 | 2 |
| Ambiguous or missing | 0 | 0 |

| Evidence outcome | Questions |
|---|---:|
| Unique longer answer-and-context match | 27 |
| Shorter match confirmed on review | 2 |
| Shorter match rejected on review | 1 |
| No qualifying context match | 23 |
| **Total with aligned evidence** | **29** |

Both redirects resolved the title but left the annotated evidence unresolved: `مسيحية` → `المسيحية` and `دونالد ترامب` → `دونالد ترمب`. The Liverpool article was absent from the local subset. Its live revision supports the annotated founding location.

Of the three shorter matches, the England and Yousra passages supported the annotated answers. The EXO passage contained the annotated year but described the band's founding rather than the seminar asked about in ARCD. The ledger records these decisions under `manual_review`.

These are **article-level alignments in the checked live revisions**. Long matches check the annotated source context. Questions with references such as “that event” still need review for whether they make sense on their own. The result does not add these pages to the local 2023 corpus or give them retrieval credit. The remaining 24 questions in this batch need passage or revision review.

## Next priority

Build a small evaluation corpus from a consistent set of pinned article revisions, map the verified answer spans to the chunks produced from those revisions, and review ambiguous questions before rerunning retrieval. Keep the 24 live context misses and the earlier 32 exact-title context misses as explicit follow-up cases.
