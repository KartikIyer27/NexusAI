
import json
from pathlib import Path

from backend.app.core.storage import PROJECT_ROOT
from backend.app.evaluation.models import EvaluationDataset


EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"


def ensure_evaluation_directory() -> None:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


def save_dataset(dataset: EvaluationDataset) -> Path:
    ensure_evaluation_directory()

    file_path = EVALUATION_DIR / f"{dataset.dataset_id}.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            dataset.model_dump(),
            file,
            indent=4,
            ensure_ascii=False,
        )

    return file_path


def load_dataset(dataset_id: str) -> EvaluationDataset:
    file_path = EVALUATION_DIR / f"{dataset_id}.json"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset '{dataset_id}' not found."
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return EvaluationDataset.model_validate(data)


def delete_dataset(dataset_id: str) -> None:
    file_path = EVALUATION_DIR / f"{dataset_id}.json"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset '{dataset_id}' not found."
        )

    file_path.unlink()
