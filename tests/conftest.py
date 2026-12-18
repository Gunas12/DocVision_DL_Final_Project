import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# MLflow telemetry samples Python's global RNG on a background thread.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
