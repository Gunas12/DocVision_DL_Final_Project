"""Export selected MLflow runs or trainer logs to a portable JSON validation table.

Examples from the repository root:
    python scripts/export_runs.py --run-id RUN_ID --tracking-uri sqlite:///mlflow.db
    python scripts/export_runs.py --log runs/u2/layoutlmv3_seed13/metrics.jsonl
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


def best_eval(history):
    if not history:
        return None
    if any(not math.isfinite(value) or not 0 <= value <= 1 for _, value in history):
        raise ValueError("Expected a finite validation F1 between 0 and 1")
    step, score = max(history, key=lambda pair: (pair[1], -pair[0]))
    return {"step": step, "val_f1": score}


def export_log(path):
    history, starts = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["kind"] == "run":
            starts.append(event)
        elif event["kind"] == "eval":
            history.append((event["global_step"], event["val_f1"]))
    if not starts:
        raise ValueError(f"Missing run metadata in {path}")
    config = starts[-1]["config"]
    return {
        "source": "trainer_log",
        "name": path.parent.name,
        "seed": config["seed"],
        "model": config["model"]["name"],
        "ablation": config.get("ablation"),
        "commits": list(dict.fromkeys(event.get("git_commit") for event in starts)),
        "best_logged_validation": best_eval(history),
    }


def export_tracked(client, run_id):
    run = client.get_run(run_id)
    params = run.data.params
    config = json.loads(params.get("config", "{}"))
    history = client.get_metric_history(run_id, "val_f1")
    return {
        "source": "mlflow",
        "run_id": run_id,
        "name": run.info.run_name,
        "status": run.info.status,
        "seed": params.get("seed", config.get("seed")),
        "model": params.get("model") or config.get("model", {}).get("name"),
        "ablation": config.get("ablation"),
        "git_commit": params.get("git_commit"),
        "best_logged_validation": best_eval([(m.step, m.value) for m in history]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", nargs="+", default=[])
    parser.add_argument(
        "--tracking-uri", help="Defaults to the active MLflow tracking URI"
    )
    parser.add_argument("--log", nargs="+", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=Path("runs/exported_runs.json"))
    args = parser.parse_args()
    if not (args.run_id or args.log):
        parser.error("Supply at least one --run-id or --log")
    rows = [export_log(path) for path in dict.fromkeys(args.log)]
    if args.run_id:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=args.tracking_uri)
        rows.extend(export_tracked(client, rid) for rid in dict.fromkeys(args.run_id))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps({"runs": rows}, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(
        "w", dir=args.output.parent, encoding="utf-8", delete=False
    ) as stream:
        stream.write(content)
    Path(stream.name).replace(args.output)
    print(f"Exported {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
