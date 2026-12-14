# Expanded ARCD evidence benchmark

This batch expands the 39-question pilot with unused questions from the local ARCD validation split. It screens up to 200 questions and aims for 80 verified questions. The corpus, evidence labels, and accepted answers are frozen before retrieval or answer generation runs.

## Sampling and source checks

The sampler excludes question IDs from the earlier 120-question pilot sample and visits article-title groups in seed-73 order. It takes one question per title in each round until the screening limit, so articles with many questions do not dominate the sample. Duplicate wording is checked after Arabic normalization.

Titles are resolved against Arabic Wikipedia. The cache reuses the saved revision where the article was already pinned and records the exact selected revision elsewhere. The JSONL manifest stores revision URLs, text hashes, answer spans, and chunk IDs. Chunking uses the existing fixed 512-word windows with 50-word overlap and multilingual E5's token limit.

Development includes fresh questions whose canonical page IDs have previously appeared in the pinned pilot corpus or live title-resolution ledger. The held-out split uses other canonical page IDs. The original 39-question pilot remains a separate development set. The runner checks for article overlap after title and redirect resolution.

## Evidence and answer labels

The primary matcher requires a unique answer with surrounding normalized context. A labeled chunk contains the complete answer and nearby text from the same revision. Shorter matches and separate passages with the same answer are review candidates. A repeated answer string alone does not earn a label.

Accepted variants preserve the meaning and scope of the reference. For year questions, a bare four-digit year can be accepted when the source annotation uses a year wrapper such as “year 1982.” The manifest records how each variant was derived. Names, dates, numbers, and lists are reported as question types.

Build the manifest with the local caches and the pinned embedding model:

```sh
python -m experiments.build_arcd_expanded_benchmark --output PATH
```

Use `--fetch` to populate a new article cache and `--review` to print passages for review. Keep the saved cache to reproduce this dataset.

## Results

The build screened **200 unused questions**. It resolved 76 direct titles and two redirects and pinned **78 articles**, yielding **5,708 chunks**. After passage and annotation review, **79 questions** had a verified label, one below the target of 80.

| Screening outcome | Questions |
|---|---:|
| Verified and mapped to chunks | 79 |
| Answer context could not be verified in the pinned revision | 93 |
| Excluded during question or annotation review | 24 |
| Article evidence aligned but no chunk contained the answer and nearby context | 4 |
| **Total** | **200** |

Of the 79 verified questions, 53 passed the longer context match, six passed review of a shorter match, and 20 were recovered by reviewing changed surrounding text. That last review searched for the annotated answer on the same page, prioritized matches whose surrounding words resembled the annotation, and checked whether the passage still answered the question. One additional answer about the first settlement of England aligned in the article but lacked a chunk containing enough surrounding evidence, so it stayed outside the scored set.

## Splits and labels

| Split | Verified questions | Canonical articles | Names or places | Dates or times | Numbers | Lists | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development expansion | 63 | 38 | 15 | 13 | 6 | 2 | 27 |
| Held out | 16 | 11 | 2 | 6 | 0 | 1 | 7 |

The manifest verifies that held-out pages share no canonical article IDs with the development expansion, earlier pinned pilot articles, or articles checked in the earlier live title-resolution run. The original 39 questions remain a separate development set. The held-out set still lacks standalone number questions and has only one list question. Keep those gaps visible when using it to compare retrievers.

There are **77 distinct labeled chunks**. Nine questions gained an accepted short or qualified variant, including six year shorthands and two direct yes/no answers. A reviewed answer for the world wars retains the source's qualification that Europe was a major theater.

Three questions gained reviewed alternative passages. The alternates independently support the number of surahs, who received authority after Mubarak's resignation, and the founding year of the Emirate of Transjordan. Seventeen other alternative candidates for verified questions remain outside the labels pending review.

The manual exclusions include a question that asks for Austria's population while its annotation describes Vienna, and a question that asks about both Syria and Palestine while the passage only supports the latter name. The manifest records the exclusion reason for each reviewed record.
