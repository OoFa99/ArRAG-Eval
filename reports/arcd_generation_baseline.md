# ARCD answer-generation baseline

This experiment uses the [39-question retrieval baseline](arcd_retrieval_baseline.md) and the same frozen ARCD question IDs, evidence labels, and article text. It compares three ways of supplying evidence to the same local model.

| Condition | Passages supplied |
|---|---|
| Retrieved | Saved hybrid top-five chunks in their original rank order, within the packing ceiling |
| Verified | Chunks labeled as containing the answer, within the same packing ceiling |
| No evidence | An empty passage section. The prompt allows the model to use its own knowledge or abstain. |

## Setup

We ran the installed `qwen3:4b` model through local Ollama at temperature zero with seed 42, a 4,096-token model window, and a 96-token answer limit. All conditions use one prompt with the same short-answer instructions and a JSON response schema. The model digest, prompt, and request settings are in the [result ledger](arcd_generation_baseline.jsonl). The experiment calls the answer model directly using saved evidence, so decomposition, sufficiency checks, and retrieval reruns are outside this comparison.

The runner reconstructs passages from the pinned article and distractor caches, checking text hashes and character ranges. Each evidence condition uses the same 1,200-token packing ceiling measured with the cached multilingual E5 tokenizer. E5 is a packing proxy. The ledger also records Ollama's actual prompt-token count. The runner keeps or drops whole chunks and records which labeled chunks made it into the final prompt. The no-evidence condition has no passages to pack.

Exact match compares normalized token sequences. Token F1 measures token overlap, with the best score over accepted ARCD variants. Normalization folds Arabic digit forms and common alef and yeh variants, removes diacritics and punctuation, and preserves word order for exact match. Abstentions count as zero for both answer metrics. Runtime and formatting failures are reported separately. Manual examples illustrate where automatic scores and answer quality differ.

Run with Ollama listening on localhost, the installed model, and the same local dataset and model caches:

```sh
python -m experiments.run_arcd_generation_baseline --output PATH
```

Pass `--resume` with the same output path to continue a partially completed run. The runner checks the model digest, settings, and prompt hashes before resuming.

## Results

All 117 planned requests completed. Three responses reached the 96-token answer limit with no valid JSON answer. The quality scores use the scorable denominator in each row and count abstentions as zero.

| Condition | Exact match | Mean token F1 | Abstentions | Invalid responses |
|---|---:|---:|---:|---:|
| Retrieved | 6 / 37 (16.2%) | 0.332 | 9 | 2 |
| Verified | 11 / 38 (28.9%) | 0.595 | 0 | 1 |
| No evidence | 0 / 39 (0.0%) | 0.003 | 38 | 0 |

On the 37 questions with scorable responses in both evidence conditions, verified evidence gained five exact matches, tied on 32, and lost none. Under this prompt, the question-only condition produced 38 abstentions and one answer with partial token overlap. That result describes the model's willingness to answer under the experiment's instruction.

### Where the evidence went

The saved hybrid top five included a labeled chunk for **33 of 39 questions**. Only **23 of 39 retrieved prompts** still contained one after packing. Six questions had no labeled top-five result, and ten lost every labeled chunk to the packing ceiling. All 39 verified prompts contained a labeled chunk. Ollama reported a maximum of 1,784 prompt tokens across the scored experiment, within its configured context window.

| Case | Diagnosis |
|---|---|
| Spain's memberships (`953001433800`) | Hybrid missed the labeled list in its top five. The retrieved condition abstained. With the verified passage, the model matched the reference list exactly. |
| Jordan's independence (`699469331476`) | Hybrid ranked the labeled passage third, but it was dropped during packing. Retrieved context led to 1921. The verified passage yielded the annotated answer, 1946. |
| Muhammad Ali's retirement age (`869365838461`) | The retrieved prompt contained the labeled chunk and the model still abstained. Verified context yielded the annotated answer. This isolates a case where passage availability alone was insufficient. |
| Canada's legal independence (`929308797078`) | The verified answer gave the correct year, 1982. The reference also includes the word for “year,” so exact match scored it zero and token F1 scored it 0.667. |

The largest measurable loss before generation was passage packing. The verified condition also supplies less competing text, so the overall score gap can reflect both evidence availability and context composition. Exact match and token F1 are lexical checks against the recorded answers. The manually reviewed examples show why they are incomplete measures of answer quality.

The next comparison can hold the retrieval rankings fixed and test whether a different packing strategy retains more labeled evidence under the same ceiling. Full generation comparisons for BM25 and dense retrieval are still open.
