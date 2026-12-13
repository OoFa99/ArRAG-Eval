# ARCD passage-packing comparison

This experiment compares how much evidence and answer quality two packing strategies preserve on the same 39 saved hybrid rankings. Both use the 1,200-token E5 packing ceiling, the same Qwen3 model digest and prompt, and the same Ollama generation settings. The runner verifies the original prompt hashes and reuses the 39 responses from the [generation baseline](arcd_generation_baseline.md).

## Packing strategies

| Strategy | How it builds the prompt |
|---|---|
| Whole chunks | Walk the saved ranking in order. Include a whole chunk when it fits and skip it when it does not. |
| Query-aware excerpts | Start by giving each ranked chunk a share of the budget. Choose a contiguous sentence window or a word window for long sentences. Score candidates by weighted overlap with the query. Allocate spare space in retrieval order while keeping other passages' allocations. |

The excerpt selector uses only the question and the five ranked passages. The evidence labels are applied afterward. The passage order stays fixed, the runner checks the final assembled prompt against the same E5 ceiling, and Ollama's actual prompt-token count is recorded separately.

**Evidence retention** requires a supplied source span to fully contain a verified answer span on the same article revision. We apply this check to both strategies. The [ledger](arcd_passage_packing.jsonl) records the supplied spans and whether they contain the answer, along with the frozen ranking and the paired responses.

Run with the local dataset, article, tokenizer, and Ollama caches:

```sh
python -m experiments.compare_arcd_passage_packing --output PATH
```

Use `--resume` to continue a partially completed run with the same prompt hashes and model digest.

## Results

Both strategies used the same **1,200-token ceiling**. Whole chunks used a median of 1,028 E5 packing tokens and excerpts used 1,133. The observed maxima were 1,199 and 1,200, respectively.

| Packing strategy | Questions retaining a full answer span | Exact match | Mean token F1 | Abstentions | Invalid responses |
|---|---:|---:|---:|---:|---:|
| Whole chunks | 23 / 39 | 6 / 37 (16.2%) | 0.332 | 9 | 2 |
| Query-aware excerpts | 33 / 39 | 7 / 38 (18.4%) | 0.357 | 7 | 1 |

The saved hybrid top five contained labeled evidence for 33 questions. Excerpts preserved a complete answer span on all 33. They recovered ten spans that whole-chunk packing dropped and lost none of the 23 previously retained spans. Each excerpt prompt included text from all five ranked passages. The six questions without labeled evidence in their saved top five still had no verified answer span in the prompt.

On the **36 questions with valid responses under both strategies**, excerpts produced one extra exact match, tied on 35, and lost none. Paired mean token F1 rose from **0.334 to 0.367**. F1 improved on five questions and fell on five. The per-arm denominators in the table differ because invalid responses are excluded and abstentions count as zero.

### What changed in individual answers

- **Number of followers of Christianity** (`848158292770`). Excerpts retained the labeled span that whole-chunk packing had dropped. The model went from abstaining to matching the annotated answer.
- **Jordan's independence** (`699469331476`). Excerpts recovered the annotated 1946 span. The model still answered 1921. This case shows why evidence retention and answer correctness need separate scores.
- **Second-most-used native language** (`775130858897`). The model changed its answer from Portuguese to Spanish after the excerpt packer recovered the source span. Exact match and token F1 still scored zero because the Arabic reference attaches a preposition to “Spanish,” producing a different token under the current scorer.
- **Founding location of Liverpool FC** (`258640831812`). Both prompts contained the labeled span. The whole-chunk response named Liverpool. The excerpt response reached the generation limit without valid JSON.

The excerpt strategy improved evidence retention substantially on these saved rankings. Answer scores moved modestly under one model and prompt, and some individual answers regressed. This pilot measures one set of query-aware excerpts under a common ceiling. It does not estimate how the result generalizes to other queries or corpora.
