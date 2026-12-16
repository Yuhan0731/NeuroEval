import json
from pathlib import Path

from benchmark_loader import load_tasks


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_FILE = PROJECT_ROOT / "benchmark" / "references.json"


def load_references(file_path=REFERENCE_FILE):
    """Load references and index them by task ID."""

    with open(file_path, "r", encoding="utf-8") as f:
        references = json.load(f)

    tasks = load_tasks()

    reference_map = {}

    for ref in references:

        task_id = ref["task_id"]

        if task_id in reference_map:
            raise ValueError(
                f"Duplicate reference: {task_id}"
            )

        if not isinstance(ref["ground_truth"], dict):
            raise ValueError(
                f"Invalid ground truth: {task_id}"
            )

        reference_map[task_id] = ref

    expected_ids = {
        task["task_id"] for task in tasks
    }

    if set(reference_map) != expected_ids:
        raise ValueError(
            "Reference IDs do not match benchmark tasks."
        )

    for task in tasks:
        task_id = task["task_id"]
        ref = reference_map[task_id]

        if "numeric" in task["evaluation_types"]:
            if not ref["ground_truth"]:
                raise ValueError(
                    f"Missing numeric ground truth: {task_id}"
                )

    return reference_map


if __name__ == "__main__":

    references = load_references()

    print(f"Loaded {len(references)} references.")

    print("\nNE003 ground truth:")

    print(
        json.dumps(
            references["NE003"]["ground_truth"],
            indent=2
        )
    )