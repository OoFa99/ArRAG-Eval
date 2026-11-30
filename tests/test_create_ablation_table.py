from types import SimpleNamespace
from unittest.mock import Mock

from scripts import create_ablation_table


def test_generation_keeps_the_historical_report_separate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    historical = tmp_path / "reports" / "ablation_table.md"
    historical.parent.mkdir()
    historical.write_text("Historical results\n", encoding="utf-8")

    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="1")
    client.search_runs.return_value = [SimpleNamespace(
        data=SimpleNamespace(
            params={"experiment_name": "ablation-dense"},
            metrics={"context_precision": 0.5, "faithfulness": 0.75, "answer_relevance": 0.9},
        ),
        info=SimpleNamespace(run_name="dense", run_id="run-1", start_time=1),
    )]
    monkeypatch.setattr(create_ablation_table.mlflow.tracking, "MlflowClient", lambda: client)

    create_ablation_table.main()

    generated = tmp_path / "outputs" / "ablation_table.md"
    assert "| ablation-dense | 0.500 | 0.750 | 0.900 |" in generated.read_text(encoding="utf-8")
    assert historical.read_text(encoding="utf-8") == "Historical results\n"
    assert not (tmp_path / "ablation_table.md").exists()
