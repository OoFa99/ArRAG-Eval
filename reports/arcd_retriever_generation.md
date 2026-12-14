# ARCD generation by retriever

This experiment compares BM25, dense, and hybrid answer generation on the same 39 Arabic questions. It also reviews the five token-F1 declines from the earlier [passage-packing comparison](arcd_passage_packing.md).

## Review of the five packing score drops

Each excerpt prompt below included a complete verified answer span. The review compared the accepted ARCD answer, both model outputs, and their supplied passages. These judgments explain the recorded scores. The automatic scores still use the frozen references.

| ARCD question | Whole-chunk to excerpt F1 | Manual verdict |
|---|---:|---|
| Ronaldo's distinguishing skills (`823729464252`) | 0.889 to 0.444 | **Wording effect.** Both answers give speed, skill, and finishing ability. Changes to Arabic articles and phrasing reduce exact token overlap. |
| Canada–United States relationship (`657225935048`) | 0.222 to 0.000 | **Overstated score drop.** Both answers describe the same trade, military cooperation, and border facts supported by the supplied passages. Both omit the annotated summary that the relationship is long and complex. The earlier answer's token overlap partly comes from describing the border as long. |
| Number of Spanish speakers (`11250133938`) | 0.222 to 0.000 | **Answer selection failure.** The earlier response used a native-speaker estimate for a general speaker-count question. The excerpt prompt included the annotated total, but the model abstained. Neither response met the reference. |
| Ertuğrul's title (`240213147882`) | 0.500 to 0.250 | **Genuine transcription regression.** The excerpt answer drops the first letter of the title even though both prompts contain the complete title. |
| Belief about Shia Islam (`422268403219`) | 0.170 to 0.148 | **Wording and length effect on the core answer.** Both responses express the reference's main claim. Their added explanation changes token overlap. The source also discusses Ali's leadership after the Prophet, while the benchmark reference asks for the core belief. |

The review found one clear transcription regression, one abstention despite an available answer, and three declines where the token score exaggerates the change in the core answer. None of the five was caused by losing the entire verified answer span.

## Matched generation setup

We reused the frozen BM25, dense, and hybrid top-five rankings from the [retrieval baseline](arcd_retrieval_baseline.md). All three use the query-aware excerpt packer, its 1,200-token E5 ceiling, the same prompt and output schema, and the same local Qwen3 model digest and generation settings. The runner reproduces each of the 39 hybrid prompts and checks the hash, packed source spans, and model digest before reusing the saved answer. It generates 78 new answers for the BM25 and dense conditions.

The [ledger](arcd_retriever_generation.jsonl) records the original rankings, final excerpt offsets, whether a full verified answer span exists before and after packing, and the answer scores and statuses. A span is counted only when a passage fully contains it on the corresponding source revision. Exact match and token F1 use the same Arabic normalization and accepted answers as the [generation baseline](arcd_generation_baseline.md).

Run with the same local caches, model, and Ollama server:

```sh
python -m experiments.compare_arcd_retriever_generation --output PATH
```

Use `--resume` with the same output path to continue an interrupted run.

## Results

The ledger contains all **117 method results**: 78 new responses and 39 verified hybrid responses reused from the earlier run. BM25 and hybrid each had one invalid response at the 96-token answer limit. Their exact-match and token-F1 scores exclude those responses. Abstentions count as zero.

| Retriever | Full answer span in top five | Full answer span in prompt | Exact match | Mean token F1 | Abstentions | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 26 / 39 | 26 / 39 | 8 / 38 (21.1%) | 0.383 | 7 | 1 |
| Dense | 29 / 39 | 27 / 39 | 6 / 39 (15.4%) | 0.290 | 6 | 0 |
| Hybrid | 33 / 39 | 33 / 39 | 7 / 38 (18.4%) | 0.357 | 7 | 1 |

Hybrid put a verified span in seven more prompts than BM25. BM25 still had the highest observed exact match and token F1. That ordering also held across the **37 questions with valid responses in all three methods**.

| Retriever | Exact matches on the 37 common questions | Mean token F1 on the common questions |
|---|---:|---:|
| BM25 | 8 | 0.386 |
| Dense | 6 | 0.298 |
| Hybrid | 7 | 0.367 |

| Comparison (first method vs second) | Scored pairs | Exact match wins / ties / losses | Token F1 wins / ties / losses |
|---|---:|---:|---:|
| BM25 vs dense | 38 | 2 / 36 / 0 | 11 / 21 / 6 |
| BM25 vs hybrid | 37 | 2 / 34 / 1 | 8 / 24 / 5 |
| Hybrid vs dense | 38 | 1 / 37 / 0 | 7 / 24 / 7 |

Median E5 packing counts were 1,134 for BM25, 1,132 for dense, and 1,133 for hybrid. All prompts stayed under or at the shared 1,200-token ceiling.

### Where the methods differed

- **Retrieval helped.** For the number of followers of Christianity (`848158292770`), only hybrid retrieved and retained the verified answer span. It matched the reference. BM25 and dense abstained.
- **Packing lost evidence.** For Spain's institutional memberships (`953001433800`), dense found the marked list in its top five, but its selected excerpts excluded the full list. BM25 and hybrid missed the full span in their top five. None matched the annotated list.
- **The model chose the wrong fact despite receiving the evidence.** For Jordan's independence (`699469331476`), BM25 and hybrid both included the 1946 span. The hybrid prompt also put an excerpt mentioning the first government in 1921 ahead of the annotated passage. BM25 answered 1946. Hybrid answered 1921.
- **Word overlap missed a correct short answer.** For Ahmed Ezz's first field of work after university (`132898763185`), dense and hybrid both retained the passage about working in hotels. Dense answered “hotels” and hybrid answered “acting.” Dense received partial token credit because the reference contains the surrounding phrase as well.

On this pilot, coverage and answer scores favor different retrievers. BM25's advantage over hybrid was one exact match and 0.019 token F1 on the common questions. The evidence is too limited for a production default change. A larger verified query set and a correctness review that accepts valid short answers would help separate a retrieval advantage from a model or scoring effect.
