from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock

from datasets import Dataset
import pytest

from experiments import run_baseline_metrics, run_semantic_metrics
from src.config import BASELINE_CONFIG
from src.evaluation.result_files import write_results


@pytest.fixture(params=[
    (run_baseline_metrics, "baseline_metrics_article_outputs", "detailed_scores.json"),
    (run_semantic_metrics, "semantic_metrics_article_outputs", "semantic_detailed_scores.json"),
])
def metrics_runner(request, monkeypatch, tmp_path):
    runner, prefix, scores_name = request.param
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "load_wikipedia", Mock())
    monkeypatch.setattr(runner, "prepare_wikipedia_index", Mock(return_value=SimpleNamespace(fingerprint="test-index")))
    monkeypatch.setattr(runner, "open_wikipedia_index", Mock())
    return runner, f"{prefix}-dedup-v1-test-index.json", scores_name


def test_metrics_runner_writes_fresh_results_and_scores_under_outputs(metrics_runner, monkeypatch, tmp_path):
    runner, cache_name, scores_name = metrics_runner
    historical_scores = tmp_path / scores_name
    historical_scores.write_text("[]", encoding="utf-8")
    old_cache = tmp_path / cache_name.replace("test-index", "old-index")
    old_cache.write_text("[]", encoding="utf-8")
    old_format_cache = tmp_path / "outputs" / cache_name.replace("-dedup-v1", "")
    old_format_cache.parent.mkdir()
    old_format_cache.write_text("[]", encoding="utf-8")
    results = [{"question": "أين القاهرة؟", "answer": "في مصر", "retrieved_chunks": [{"text": "القاهرة في مصر"}]}]
    validation = Dataset.from_dict({"question": [results[0]["question"]]})
    monkeypatch.setattr(runner, "load_arcd", lambda: {"validation": validation})
    pipeline = Mock()
    pipeline.run_batch.return_value = results
    monkeypatch.setattr(runner, "ArRAGPipeline", lambda **kwargs: pipeline)
    monkeypatch.setattr(runner, "LLMJudge", Mock())
    score = {"answer_relevance": {"score": 0.9}}
    evaluator = Mock()
    evaluator.evaluate.return_value = {name: Mock(to_dict=Mock(return_value=value)) for name, value in score.items()}
    evaluator.aggregate_results.return_value = {"answer_relevance": 0.9}
    monkeypatch.setattr(runner, "RAGEvaluator", lambda **kwargs: evaluator)
    mlflow = Mock(start_run=Mock(return_value=nullcontext()))
    monkeypatch.setattr(runner, "mlflow", mlflow)

    runner.main()

    pipeline.run_batch.assert_called_once_with([results[0]["question"]])
    output_dir = tmp_path / "outputs"
    assert json.loads((output_dir / cache_name).read_text(encoding="utf-8")) == results
    assert json.loads((output_dir / scores_name).read_text(encoding="utf-8")) == [score]
    mlflow.log_dict.assert_called_once_with([score], scores_name)
    assert historical_scores.read_text(encoding="utf-8") == old_cache.read_text(encoding="utf-8") == "[]"
    assert old_format_cache.read_text(encoding="utf-8") == "[]"
    assert not (tmp_path / cache_name).exists()


def test_metrics_runner_prefers_new_cache_and_can_reuse_the_legacy_cache(metrics_runner, tmp_path):
    runner, cache_name, _ = metrics_runner
    legacy = [{"answer": "legacy"}]
    current = [{"answer": "current"}]
    root_cache = tmp_path / cache_name
    root_cache.write_text(json.dumps(legacy), encoding="utf-8")

    assert runner.get_pipeline_results(BASELINE_CONFIG) == legacy
    assert not (tmp_path / "outputs").exists()

    write_results(tmp_path / "outputs" / cache_name, current)
    assert runner.get_pipeline_results(BASELINE_CONFIG) == current
    assert json.loads(root_cache.read_text(encoding="utf-8")) == legacy
    runner.open_wikipedia_index.assert_not_called()


def test_failed_serialization_preserves_the_existing_results(tmp_path):
    output = tmp_path / "outputs" / "results.json"
    original = [{"answer": "السابق"}]
    write_results(output, original)

    with pytest.raises(TypeError, match="not JSON serializable"):
        write_results(output, [{"answer": object()}])

    assert json.loads(output.read_text(encoding="utf-8")) == original
    assert list(output.parent.iterdir()) == [output]
