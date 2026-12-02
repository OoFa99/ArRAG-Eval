# Arabic BM25 normalization comparison

Digit folding and `ة` → `ه` are candidates for a hybrid-search follow-up. Keep the current `ى` → `ي` rule unless a broader set shows that preserving the distinction helps. The experiment left production settings unchanged.

## Setup

The comparison uses 38 lead passages from the local Arabic Wikipedia `20231101.ar` snapshot and 25 manually written queries. Each query has one labeled evidence passage. The [fixture](../tests/fixtures/bm25_normalization.jsonl) records article IDs, character offsets, passage hashes, and evidence anchors. It includes related distractors such as the Panama Canal for Suez Canal queries and Medina for Mecca queries.

The runner reconstructs the same raw spans for every variant and applies its tokenizer to both passages and queries. This allows it to measure rules that the production Wikipedia preprocessing already applies before storage. Each run uses the same `BM25Okapi` settings, corpus order, shared-term requirement, and `top_k=5`.

From the repository root, with the project dependencies installed and the Wikipedia cache at `data_store/wiki_ar`, run:

```sh
python -m experiments.compare_bm25_normalization
```

Use `--wikipedia PATH` for a cache in another location. The output includes aggregate scores and ranked passage IDs for every query.

## Results

| Variant | Change to the current tokenizer | Recall@5 | MRR@5 | Queries with zero candidates |
|---|---|---:|---:|---:|
| Current | Remove diacritics, fold alef variants and `ى` → `ي`, case-fold Latin text, and split on punctuation and whitespace | 0.880 | 0.771 | 3 |
| Digit folding | Map Arabic-Indic and Eastern Arabic-Indic digits to `0`–`9` | 0.920 | 0.838 | 2 |
| Distinct yeh | Keep `ى` and `ي` distinct | 0.840 | 0.731 | 4 |
| Teh marbuta folding | Map `ة` to `ه` | 0.960 | 0.867 | 1 |

- **Digit folding.** `١٨٦٨` (`q01`) went from zero candidates to the intended Ahmad Shawqi passage at rank 1. `قناة ۱۹۳.۳ كم` (`q04`) moved the Suez Canal passage from rank 3 to rank 1.
- **Distinct yeh.** `موسي` (`q07`) went from the intended Moses passage at rank 1 to zero candidates when the spelling `موسى` no longer matched.
- **Teh marbuta folding.** `القاهره عاصمه مصر` (`q11`) moved the Cairo passage from rank 5 to rank 1. `مكه` (`q12`) went from zero candidates to the Mecca passage at rank 2. Medina ranked first because its passage also mentions Mecca.
- The spelling, names, and mixed Arabic–English query groups had the same labeled evidence ranks across all four variants.

The queries were written to exercise specific spellings, and relevance labels cover selected evidence rather than every passage that might answer a query. Bare terms such as `١٨٦٨` probe token matching and can be ambiguous outside this fixture. The results reflect lexical behavior in this small corpus. A follow-up should check digit folding and `ة` → `ه` on independently labeled queries and in hybrid search before changing a production default.
