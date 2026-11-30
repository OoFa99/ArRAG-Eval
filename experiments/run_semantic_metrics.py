"""
Runs the semantic-chunking pipeline and scores every result with the LLM-judge-based RAGEvaluator.

This is a copy of experiments/run_baseline_metrics.py, but it uses SEMANTIC_CONFIG
from src.config so the pipeline uses semantic chunking instead of fixed-size chunks.

Run:
    python experiments/run_semantic_metrics.py
"""

import mlflow
from dotenv import load_dotenv

from src.config import SEMANTIC_CONFIG
from src.data.corpus_download import load_arcd, load_wikipedia
from src.data.wikipedia_index import open_wikipedia_index, prepare_wikipedia_index
from src.agent.pipeline import ArRAGPipeline
from src.evaluation.judge import LLMJudge
from src.evaluation.metrics import RAGEvaluator
from src.evaluation.result_files import OUTPUTS_DIR, read_cached_results, write_results

load_dotenv()

MLFLOW_EXPERIMENT_NAME = "ArRAG-Eval_semantic_metrics"
SEMANTIC_OUTPUTS_PREFIX = "semantic_metrics_article_outputs"
DETAILED_SCORES_PATH = OUTPUTS_DIR / "semantic_detailed_scores.json"


def get_pipeline_results(config):
    """Reuse the article-level output cache if present, otherwise run the pipeline."""
    wiki = load_wikipedia(corpus_size=config.corpus_size)
    index = prepare_wikipedia_index(wiki, config)
    outputs_path = OUTPUTS_DIR / f"{SEMANTIC_OUTPUTS_PREFIX}-{index.fingerprint}.json"
    cached_results = read_cached_results(outputs_path)
    if cached_results is not None:
        return cached_results

    print("No cached outputs found — running the pipeline from scratch.")
    arcd = load_arcd()
    vector_store = open_wikipedia_index(index, config)

    pipeline = ArRAGPipeline(config=config, vector_store=vector_store)
    test_data = arcd["validation"][: config.num_test_samples]
    results = pipeline.run_batch(test_data["question"])

    write_results(outputs_path, results)

    return results


def main():
    config = SEMANTIC_CONFIG.copy(deep=True)
    config.num_test_samples = 20

    results = get_pipeline_results(config)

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

    aggregated = evaluator.aggregate_results(eval_results)

    print("\nFinal Scores:")
    print(f"  Faithfulness:      {aggregated.get('faithfulness', 0):.3f}")
    print(f"  Answer Relevance:  {aggregated.get('answer_relevance', 0):.3f}")
    print(f"  Context Precision: {aggregated.get('context_precision', 0):.3f}")

    serializable_eval_results = [
        {metric_name: metric_result.to_dict() for metric_name, metric_result in sample.items()}
        for sample in eval_results
    ]
    write_results(DETAILED_SCORES_PATH, serializable_eval_results)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="week2-semantic-with-eval"):
        mlflow.log_params({k: str(v) for k, v in config.to_dict().items()})
        mlflow.log_metrics({k: float(v) for k, v in aggregated.items()})
        mlflow.log_dict(serializable_eval_results, "semantic_detailed_scores.json")

    print(f"\n✓ Complete. Scores logged to MLFlow and saved to {DETAILED_SCORES_PATH}.")


if __name__ == "__main__":
    main()
