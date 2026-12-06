from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from docvision.utils.tracking import create_tracker


def test_two_runs_keep_separate_metrics_and_statuses(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    config = {"tracking": {"experiment_name": "docvision-test"}}
    folder = Path("checkpoints/model_seed13")
    first = create_tracker(config, folder)
    second = create_tracker(config, folder)
    first.log_params({"seed": 13, "git_commit": "example", "config": "{}"})
    first.log_metrics({"val_f1": 0.75}, step=100)
    first.log_metrics({"val_f1": 0.82}, step=200)
    second.close("FAILED")
    first.close()

    client = mlflow.MlflowClient()
    run = client.get_run(first.run_id)
    assert run.info.experiment_id == client.get_experiment_by_name("docvision-test").experiment_id
    assert run.info.run_name == folder.name
    assert run.info.status == "FINISHED"
    assert run.data.params == {"seed": "13", "git_commit": "example", "config": "{}"}
    points = client.get_metric_history(first.run_id, "val_f1")
    assert sorted((p.step, p.value) for p in points) == [(100, 0.75), (200, 0.82)]
    failed = client.get_run(second.run_id)
    assert failed.info.status == "FAILED"
    assert failed.data.metrics == {}


def test_log_measured_entity_f1(tmp_path, monkeypatch):
    from docvision.evaluation.metrics import entity_f1

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    tracker = create_tracker({"tracking": {"experiment_name": "validation"}}, Path("trial"))
    score = entity_f1([["B-PRICE", "B-TAX"]], [["B-PRICE", "O"]])
    tracker.log_metrics({"val_f1": score}, step=10)
    tracker.close()
    point, = mlflow.MlflowClient().get_metric_history(tracker.run_id, "val_f1")
    assert point.step == 10
    assert point.value == pytest.approx(2 / 3)
