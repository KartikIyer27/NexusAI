import json
from pathlib import Path


# Project root:
# NEXUS-AI/
#   backend/
#     app/
#       evaluation/
#         evaluation_result_storage.py

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"


def save_evaluation_result(result: dict) -> Path:
    """
    Save one evaluation result as a JSON file.

    The evaluation_id is used as the filename to ensure
    that different evaluation runs are stored separately.
    """

    if not isinstance(result, dict):
        raise TypeError("Evaluation result must be a dictionary.")

    evaluation_id = result.get("evaluation_id")

    if not evaluation_id:
        raise ValueError("Evaluation result must contain an evaluation_id.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RESULTS_DIR / f"{evaluation_id}.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return file_path


def load_evaluation_result(evaluation_id: str) -> dict:
    """
    Load a previously saved evaluation result using its ID.
    """

    if not evaluation_id:
        raise ValueError("evaluation_id cannot be empty.")

    file_path = RESULTS_DIR / f"{evaluation_id}.json"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Evaluation result '{evaluation_id}' was not found."
        )

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def list_evaluation_results(
    dataset_id: str | None = None,
) -> list[dict]:
    """
    Load all saved evaluation results.

    If dataset_id is provided, return only results
    belonging to that dataset.
    """

    if not RESULTS_DIR.exists():
        return []

    results = []

    for file_path in RESULTS_DIR.glob("*.json"):
        with file_path.open("r", encoding="utf-8") as file:
            result = json.load(file)

        if dataset_id is None or result.get("dataset_id") == dataset_id:
            results.append(result)

    # Most recent evaluations first
    results.sort(
        key=lambda result: result.get("evaluated_at", ""),
        reverse=True,
    )

    return results