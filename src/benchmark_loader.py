import json
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_FILE = PROJECT_ROOT / "benchmark" / "tasks.json"


VALID_CATEGORIES = {
    "quantitative_analysis",
    "statistical_inference",
    "knowledge_retrieval",
    "scientific_reasoning",
    "multi_step_analysis",
    "scientific_reliability",
}

VALID_DIFFICULTIES = {
    "easy",
    "medium",
    "hard",
}

VALID_TOOLS = {
    "analyze_ltp",
    "perform_t_test",
    "list_datasets",
    "search_knowledge",
    "load_skill",
}

VALID_EVALUATION_TYPES = {
    "numeric",
    "trajectory",
    "retrieval",
    "rubric",
}


def load_tasks(file_path=TASK_FILE):
    """Load benchmark tasks from a JSON file."""

    with open(file_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    validate_tasks(tasks)

    return tasks


def validate_tasks(tasks):
    """Validate the structure of benchmark tasks."""

    required_fields = {
        "task_id",
        "category",
        "difficulty",
        "question",
        "dataset",
        "expected_tools",
        "evaluation_types",
    }

    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Tasks must be a non-empty list.")

    seen_ids = set()

    for task in tasks:

        if not isinstance(task, dict):
            raise ValueError("Each task must be a dictionary.")

        missing_fields = required_fields - task.keys()

        if missing_fields:
            raise ValueError(
                f"Missing fields: {missing_fields}"
            )

        task_id = task["task_id"]

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Invalid task ID.")

        if task_id in seen_ids:
            raise ValueError(
                f"Duplicate task ID: {task_id}"
            )

        seen_ids.add(task_id)

        if task["category"] not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category in {task_id}"
            )

        if task["difficulty"] not in VALID_DIFFICULTIES:
            raise ValueError(
                f"Invalid difficulty in {task_id}"
            )

        question = task["question"]

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Invalid question in {task_id}"
            )

        dataset = task["dataset"]

        if dataset is not None:

            if not isinstance(dataset, str):
                raise ValueError(
                    f"Invalid dataset in {task_id}"
                )

            if Path(dataset).name != dataset:
                raise ValueError(
                    f"Dataset must be a filename in {task_id}"
                )

            dataset_path = PROJECT_ROOT / "data" / dataset

            if not dataset_path.is_file():
                raise ValueError(
                    f"Dataset not found: {dataset}"
                )

        expected_tools = task["expected_tools"]

        if not isinstance(expected_tools, list):
            raise ValueError(
                f"Invalid expected_tools in {task_id}"
            )

        for tool in expected_tools:
            if tool not in VALID_TOOLS:
                raise ValueError(
                    f"Unknown tool in {task_id}: {tool}"
                )

        evaluation_types = task["evaluation_types"]

        if not isinstance(evaluation_types, list) or not evaluation_types:
            raise ValueError(
                f"Invalid evaluation_types in {task_id}"
            )

        for evaluation_type in evaluation_types:
            if evaluation_type not in VALID_EVALUATION_TYPES:
                raise ValueError(
                    f"Invalid evaluation type in {task_id}"
                )


def filter_tasks(tasks, category=None, difficulty=None):
    """Filter benchmark tasks by category and difficulty."""

    filtered = tasks

    if category is not None:
        filtered = [
            task for task in filtered
            if task["category"] == category
        ]

    if difficulty is not None:
        filtered = [
            task for task in filtered
            if task["difficulty"] == difficulty
        ]

    return filtered


def print_summary(tasks):
    """Print the distribution of benchmark tasks."""

    print(f"Total tasks: {len(tasks)}")

    category_counts = Counter(
        task["category"] for task in tasks
    )

    difficulty_counts = Counter(
        task["difficulty"] for task in tasks
    )

    print("\nTask categories:")

    for category, count in category_counts.items():
        print(f"  {category}: {count}")

    print("\nDifficulty levels:")

    for difficulty, count in difficulty_counts.items():
        print(f"  {difficulty}: {count}")


if __name__ == "__main__":

    tasks = load_tasks()

    print_summary(tasks)

    hard_tasks = filter_tasks(
        tasks,
        difficulty="hard"
    )

    print("\nHard tasks:")

    for task in hard_tasks:
        print(f"  {task['task_id']}: {task['category']}")
