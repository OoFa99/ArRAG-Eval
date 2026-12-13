# ARCD retrieval baseline on pinned evidence

This retrieval-only pilot compares BM25, dense, and hybrid search on the verified subset of the [ARCD evidence manifest](arcd_evidence_manifest.jsonl). We grouped the 40 labeled ARCD records into 39 distinct question texts. The duplicate retains both source IDs and the union of its relevant chunk IDs.

## Setup

All three modes searched the same pool. It contains all 2,853 chunks from the 41 pinned evidence articles, plus up to eight chunks each from 40 additional Arabic Wikipedia articles in the local `20231101.ar` snapshot. Twenty distractors were selected by rare-word overlap with the titles of pinned articles, and twenty were drawn from the remaining pages with seed 42. The runner excludes pinned page IDs from both distractor groups. It records the selected page IDs and text hashes and applies the same fixed 512-word windows, 50-word overlap, and model token limit to both groups.

BM25 uses the current tokenizer and production ranking method. Dense retrieval uses exact cosine similarity with the pinned multilingual E5 model and its recorded query and passage prompts. Hybrid reuses both rankings and applies the production reciprocal rank fusion method with 10 candidates from each branch and `rrf_k=60`. We score the top five from every mode. Recall@5 averages the fraction of a question's labeled chunks that appear in the top five. MRR@5 averages the reciprocal rank of the first labeled chunk, with zero for a miss.

Run with the local ARCD and Wikipedia caches, the pinned article cache, and the cached embedding model:

```sh
python -m experiments.run_arcd_retrieval_baseline
```

Use `--device cuda` for the GPU configuration used in this run, or omit it to run on CPU. Use `--output PATH` to create a JSONL record with the settings, distractors, chunk provenance, and per-question rankings.

## Results

The search pool contained **3,005 chunks**, including 152 chunks from the fixed distractor articles.

| Mode | Passage Recall@5 | MRR@5 | Questions with a labeled hit |
|---|---:|---:|---:|
| BM25 | 66.7% | 0.520 | 26 / 39 |
| Dense | 74.4% | 0.445 | 29 / 39 |
| **Hybrid** | **84.6%** | **0.537** | **33 / 39** |

BM25 placed a labeled passage first for 17 queries, compared with 14 for hybrid and 10 for dense. Hybrid recovered labeled evidence across the most questions.

| Hybrid compared with | Metric | Wins | Ties | Losses |
|---|---|---:|---:|---:|
| BM25 | Recall@5 | 7 | 32 | 0 |
| BM25 | MRR@5 | 14 | 16 | 9 |
| Dense | Recall@5 | 9 | 25 | 5 |
| Dense | MRR@5 | 16 | 13 | 10 |

### Ranking disagreements

- **A gain from fusion.** For the question about the number of followers of Christianity (`848158292770`), both individual modes missed the labeled passage in the top five. Hybrid put it fourth.
- **A loss from fusion.** For Spain's memberships (`953001433800`), dense put the labeled list of institutions fourth. Hybrid kept other chunks from the Spain article above it and dropped the labeled list from the top five.
- **An alternative passage to review.** For the Spanish-speaker question (`11250133938`), the BM25 rank-one labeled chunk says there are more than 500 million speakers. Dense and hybrid both put the seeded Spanish-language article first. That article gives a range for native speakers, which could be relevant depending on how the question is interpreted. The scores use the evidence labels frozen before retrieval.
- **A misleading keyword match.** For the Egyptian elections question (`886523824840`), an unlabeled football-club chunk repeats the annotated year in a sports context. It supplies no election evidence.

The pool is built around known evidence, and the labels cover verified passages rather than every possible answer. The results describe this pilot. Review alternate passages and expand the evidence-verified query set before using the aggregate scores to justify general retrieval changes. Generation and judge-based evaluation remain separate from this retrieval baseline.
