# ARCD evidence coverage audit

The audit found article-level evidence for **35 of 120 questions (29.2%)**, up from 23 (19.2%). Seven questions passed the longer normalized context check. Manual review confirmed five more. The 85 remaining cases are unresolved evidence, so they are ineligible for retrieval scoring under this audit.

## Coverage

The runner rebuilt the frozen hybrid-pilot fixture from the local ARCD validation split and the 5,000-article Arabic Wikipedia `20231101.ar` subset. The regenerated fixture matched exactly, including all 23 original evidence records.

| Automated audit outcome | Questions | Result after manual review |
|---|---:|---|
| Already verified by the pilot | 23 | All retained |
| Long normalized answer context matched uniquely | 7 | All recovered |
| Short normalized answer context matched uniquely | 4 | All recovered after review |
| Title suggestions from spelling or similarity | 3 | One recovered after review |
| No candidate title found | 51 | Unresolved |
| Exact title found, context unresolved | 32 | Unresolved |

The audit allows Unicode compatibility forms, diacritics, punctuation and whitespace to differ in the evidence check. It aligns the annotated answer with up to six adjacent words on each side, requires at least six surrounding words in total, and accepts a unique match. The shorter check uses up to three words on each side and requires at least three. Its matches are review candidates. The title lookup also folds alef and yeh variants and proposes up to three close title keys for review. The local snapshot has no redirect metadata, so title similarity cannot establish a redirect.

## Review examples

| ARCD ID | Decision | Why |
|---|---|---|
| `167300230211` | Recovered by the longer alignment | The Gamal Abdel Nasser article contains the annotated birth date and matching surrounding text. |
| `160056640602` | Short match accepted | The Genghis Khan passage names the destination immediately after describing his unification of tribes. |
| `786844059060`, `990778242153` | Both short matches accepted | The same source passage defines the zodiac. These are two ARCD records with the same question. |
| `699469331476` | Short match accepted | The Jordan passage ties 1946 to independence in the context of Mandatory Palestine. |
| `848158292770` | Title alias accepted | The requested title `مسيحية` matched the topic of `المسيحية`, and the passage supports the annotated follower count in this snapshot. |
| `864929897451` | Held for review | The same article contains the annotated wording, but the question asks about word origin and the annotation supplies a meaning. |
| `345620312640` | Title suggestions rejected | The titles resemble `الدولة الأموية` but refer to other dynasties and yielded no matching answer context. |
| `258640831812` | Title unresolved | The local subset yielded no candidate for `نادي ليفربول`. |

## Next priority

Resolve the remaining **53 title-side cases** against a broader Arabic Wikipedia title and redirect list first. The other **32 cases** already have an exact title and need passage or revision review. This split helps target any corpus expansion. The new alignments identify raw article spans. A later benchmark pass still needs to map those spans to chunks before scoring retrieval.

Run the audit from the repository root with the project dependencies and local data available:

```sh
python -m experiments.audit_arcd_coverage
```

The command prints automated outcomes and source offsets as JSON. The manual decisions above are recorded separately from the automated output.
