"""The review UI runs the pipeline in its own process, so it needs the same model, relation head and feedback
folder as the API. These checks guard the Docker Compose file against that regression."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"
SHARED_ENV = [
    "DOCVISION_MODEL_NAME",
    "DOCVISION_RELATION_HEAD",
    "DOCVISION_FEEDBACK_PATH",
    "DOCVISION_OCR_BACKEND",
]


@pytest.fixture(scope="module")
def services():
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("name", ["api", "ui"])
def test_service_gets_the_shared_environment(services, name):
    env = services[name]["environment"]
    for key in SHARED_ENV:
        assert key in env, f"{name} is missing {key}"


def test_demo_model_is_lilt(services):
    assert services["api"]["environment"]["DOCVISION_MODEL_NAME"].endswith("lilt}")


@pytest.mark.parametrize("name", ["api", "ui"])
def test_service_mounts_weights_and_feedback(services, name):
    volumes = " ".join(services[name]["volumes"])
    assert "./checkpoints:/app/checkpoints" in volumes
    assert "./data/feedback:/app/data/feedback" in volumes


def test_api_and_ui_write_corrections_to_the_same_file(services):
    paths = {services[n]["environment"]["DOCVISION_FEEDBACK_PATH"] for n in ("api", "ui")}
    assert len(paths) == 1