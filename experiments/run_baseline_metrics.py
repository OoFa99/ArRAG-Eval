"""
Runs the baseline pipeline (or reuses its article-level output cache
if present) and scores every result with the LLM-judge-based RAGEvaluator:
faithfulness, answer relevance, context precision.

NOTE on local inference cost: each metric makes several extra Ollama calls
per sample (faithfulness decomposes the answer into claims and checks each
one; context precision checks every retrieved chunk). On a 4GB-class GPU
this evaluation pass will take noticeably longer than generation itself.
Judge decisions are cached in .cache/judge_cache.db (via JudgeCache), so
re-running this script after a crash or interruption won't re-pay for
decisions it already made.

Run:
    python experiments/run_baseline_metrics.py
"""

import os
import json
import mlflow
from dotenv import load_dotenv

from src.config import BASELINE_CONFIG
from src.data.corpus_download import load_arcd, load_wikipedia
from src.data.wikipedia_index import open_wikipedia_index, prepare_wikipedia_index
from src.agent.pipeline import ArRAGPipeline
from src.evaluation.judge import LLMJudge
from src.evaluation.metrics import RAGEvaluator

load_dotenv()

MLFLOW_EXPERIMENT_NAME = "ArRAG-Eval_baseline_metrics"
BASELINE_OUTPUTS_PREFIX = "baseline_metrics_article_outputs"
DETAILED_SCORES_PATH = "detailed_scores.json"


def get_pipeline_results(config):
    """Reuse the article-level output cache if present, otherwise run the pipeline.

    Skipping regeneration when outputs already exist avoids re-paying for
    slow local generation every time you only want to re-score or tweak
    the judge.
    """
    wiki = load_wikipedia(corpus_size=config.corpus_size)
    index = prepare_wikipedia_index(wiki, config)
    outputs_path = f"{BASELINE_OUTPUTS_PREFIX}-{index.fingerprint}.json"
    if os.path.exists(outputs_path):
        print(f"Found existing {outputs_path}, reusing it "
              f"(delete the file to force a fresh pipeline run).")
        with open(outputs_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("No cached outputs found — running the pipeline from scratch.")
    arcd = load_arcd()
    vector_store = open_wikipedia_index(index, config)

    pipeline = ArRAGPipeline(config=config, vector_store=vector_store)
    test_data = arcd["validation"][: config.num_test_samples]
    results = pipeline.run_batch(test_data["question"])

    with open(outputs_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return results


def main():
    config = BASELINE_CONFIG.copy(deep=True)
    config.num_test_samples = 20

    results = get_pipeline_results(config)

    # ---- Judge + evaluator — same local Ollama model as the pipeline ----
    judge = LLMJudge(
        model=config.llm_model,
        host=config.ollama_host,
        language=config.language,
        use_cache=True,
    )
    evaluator = RAGEvaluator(judge=judge)

    eval_results = []
    for i, result in enumerate(results):
        print(f"Evaluating {i + 1}/{len(results)}...")
        context_texts = [c["text"] for c in result["retrieved_chunks"]]
        scores = evaluator.evaluate(
            question=result["question"],
            context=context_texts,
            answer=result["answer"],
        )
        eval_results.append(scores)

    # ---- Aggregate ----
    aggregated = evaluator.aggregate_results(eval_results)

    print("\nFinal Scores:")
    print(f"  Faithfulness:      {aggregated.get('faithfulness', 0):.3f}")
    print(f"  Answer Relevance:  {aggregated.get('answer_relevance', 0):.3f}")
    print(f"  Context Precision: {aggregated.get('context_precision', 0):.3f}")

    # ---- Serialize per-sample scores (MetricResult isn't JSON-serializable as-is) ----
    serializable_eval_results = [
        {metric_name: metric_result.to_dict() for metric_name, metric_result in sample.items()}
        for sample in eval_results
    ]
    with open(DETAILED_SCORES_PATH, "w", encoding="utf-8") as f:
        json.dump(serializable_eval_results, f, indent=2, ensure_ascii=False)

    # ---- Log to MLFlow ----
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="week2-baseline-with-eval"):
        mlflow.log_params({k: str(v) for k, v in config.to_dict().items()})
        mlflow.log_metrics({k: float(v) for k, v in aggregated.items()})
        mlflow.log_dict(serializable_eval_results, "detailed_scores.json")

    print(f"\n✓ Complete. Scores logged to MLFlow and saved to {DETAILED_SCORES_PATH}.")


if __name__ == "__main__":
    main()
