# ARCD evidence mapping on pinned Wikipedia revisions

The input contains 64 ARCD question records: 35 from the [local coverage audit](arcd_coverage_audit.md) and 29 from the [live title-resolution check](arcd_title_resolution.md). This batch pins source articles and produces chunk-level labels for the questions that qualify.

## Sources and mapping

For articles from the live lookup, the builder uses the revision IDs already recorded. For the local-audit articles, the original subset did not include revision IDs. The builder uses their Wikimedia page IDs to select a revision, records the exact revision, and realigns the original ARCD answer and surrounding words against that revision's rendered text. If an article appears in both groups, its previously recorded revision takes precedence. Before reusing a cache, the builder checks each article's text hash and the previously recorded live revision IDs.

The local cache stores the exact rendered text. The tracked manifest records the source URL, page and revision IDs, text hashes, chunking settings, and per-question evidence spans and chunk IDs. Offsets are zero-based, half-open character ranges in the cached text. Chunking uses the repository's fixed 512-word windows with 50-word overlap and the pinned multilingual E5 model's token limit. A chunk receives a label when it fully contains an aligned answer span from the same article revision. Overlapping chunks can both receive a label. Questions with unresolved or context-dependent evidence have no scored chunk IDs.

Build or verify the manifest from the local cache without network access:

```sh
python -m experiments.build_arcd_evidence_manifest
```

Use `--fetch` to create a cache when one is absent, `--review` to inspect answer context, or `--output PATH` to create a manifest file. A new fetch may select newer revisions for the local-audit group. Use the saved cache to reproduce this run.

## Results

The pinned corpus contains **41 articles and 2,853 chunks**. It retains 19 revisions from the live lookup, and all 19 rendered-text hashes match the earlier ledger. The remaining 22 articles were pinned by Wikimedia page ID and rechecked against their selected revisions.

| Final outcome | Local-audit candidates | Live-resolution candidates | Total |
|---|---:|---:|---:|
| One or more evidence chunks mapped | 22 | 18 | 40 |
| Question needs its original context | 5 | 11 | 16 |
| Annotation needs review | 3 | 0 | 3 |
| No verified answer context on the pinned text | 5 | 0 | 5 |
| **Total** | **35** | **29** | **64** |

The 40 mapped ARCD records cover **39 distinct question texts** and **32 distinct relevant chunks**. Six records qualified after review of a shorter answer context. Two records have evidence in more than one overlapping chunk. No candidate was excluded solely because its answer crossed a chunk boundary.

### Examples

- The two zodiac questions have the same wording and both map to the definition in the pinned article. Keep the duplicate visible in the manifest and count the shared wording once in a question-level benchmark.
- The Yousra article contains the annotated park name. The question asks where “the celebration” took place without identifying the celebration, so it receives no scored chunk.
- The Kuwait question asks for total GDP, while the annotation comes from a passage about GDP per capita. The Europe annotation uses world population as the denominator, while the question says Europe's population. Both records need annotation review.
- The annotated date for the creation of the Turkish Republic matches the pinned passage but conflicts with the date given by Türkiye’s Ministry of Foreign Affairs. The manifest keeps the record out of the scored set. [Republic Day statement](https://www.mfa.gov.tr/message-of-president-erdogan-on-the-republic-day.en.mfa)

The corpus was selected around known evidence and has no dedicated distractor sample. The next retrieval comparison should use the 39 distinct question texts, add a fixed distractor set, and report passage Recall@5 and MRR@5 on a frozen candidate corpus.
