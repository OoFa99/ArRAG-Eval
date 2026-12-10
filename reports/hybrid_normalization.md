# Hybrid Arabic BM25 normalization pilot

## Coverage

A fixed seed selected 120 questions from the 702-question local ARCD validation split before any retrieval ran. The fixture records question IDs, exclusion reasons, verified answer offsets, and the Wikipedia article IDs and hashes used to build the corpus.

| Evidence screening outcome | Questions |
|---|---:|
| Title absent from the local Wikipedia subset | 54 |
| Title found, annotated answer context could not be uniquely matched | 43 |
| Annotated answer aligned to the Wikipedia article | 23 |

The alignment uses the annotated answer and surrounding words, allowing whitespace differences. It does not guess matches from the answer string alone. The 97 exclusions are coverage outcomes and do not enter the retrieval scores. None of the 23 aligned questions contains Arabic-Indic or Eastern Arabic-Indic digits. One contains Western digits, and 14 contain `ة`.

## Method

The pilot corpus contains the 15 Wikipedia articles with aligned evidence and 24 seed-selected distractor articles from the local `20231101.ar` cache. It uses the repository's Wikipedia chunking and E5 token-limit handling with fixed 512-word windows and 50-word overlap. A chunk is labeled relevant if it contains a verified answer span in the source article. Other passages may also be relevant and remain unlabeled.

The runner uses normalized `intfloat/multilingual-e5-small` embeddings at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` to compute exact cosine rankings once. It reuses those rankings for all three variants. Each variant builds BM25 on the production-preprocessed chunk text and applies the same lexical rule to chunks and queries. The production BM25 and reciprocal rank fusion methods combine up to 10 candidates per branch into five results with `rrf_k=60`. This controlled corpus uses in-memory dense search so the experiment requires no running Qdrant service, Ollama, or production index writes.

Run from the repository root with the project dependencies, the local datasets, and the cached E5 revision available.

```sh
python -m experiments.compare_hybrid_normalization
```

The runner outputs the dense, BM25, and fused rankings for each question along with the scores. Use `--prepare-fixture` to print the fixture records again from the same local datasets.

## Results

All 23 aligned questions had at least one relevant indexed chunk. The pilot ranked 830 chunks.

| BM25 tokenizer in hybrid search | Recall@5 | MRR@5 | Zero BM25 candidates | First relevant rank up / unchanged / down |
|---|---:|---:|---:|---:|
| Current | 0.870 | 0.668 | 0 | 0 / 23 / 0 |
| Current + digit folding | 0.870 | 0.668 | 0 | 0 / 23 / 0 |
| Current + `ة` → `ه` | 0.870 | 0.668 | 0 | 0 / 23 / 0 |

Digit folding left all 23 BM25 candidate lists unchanged. Folding `ة` into `ه` changed one BM25 candidate list, with no gain or regression in the fused top-five evidence scores. Neither rule changed per-query Recall@5 or the rank of the first labeled passage in the top five.

Keep the current defaults based on this pilot. The sample has sparse digit coverage and uses a small corpus with random distractors, so it cannot establish how either rule will behave on broader Wikipedia retrieval. The earlier [BM25-only experiment](bm25_normalization.md) used spelling probes and found gains there. A wider decision needs verified evidence for naturally occurring digit variants and spelling confusions.
