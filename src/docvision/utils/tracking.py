"""MLflow tracking for one DocVision training invocation."""
import mlflow
from mlflow import MlflowClient


class MLflowTracker:
    def __init__(self, client, run_id):
        self.client = client
        self.run_id = run_id

    def log_params(self, params):
        for name, value in params.items():
            self.client.log_param(self.run_id, name, value)

    def log_metrics(self, values, step):
        for name, value in values.items():
            self.client.log_metric(self.run_id, name, value, step=step)

    def close(self, status="FINISHED"):
        self.client.set_terminated(self.run_id, status=status)


def create_tracker(config, run_dir):
    """Use the configured MLflow backend and start a distinct run per invocation."""
    name = config.get("tracking", {}).get("experiment_name", "docvision")
    experiment = mlflow.set_experiment(name)
    client = MlflowClient()
    run = client.create_run(experiment.experiment_id, run_name=run_dir.name)
    return MLflowTracker(client, run.info.run_id)
