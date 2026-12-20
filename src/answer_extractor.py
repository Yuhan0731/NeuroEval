from pathlib import Path


def extract_numeric_answer(task, report):
    """Convert final report into numeric evaluator input."""

    if not isinstance(report, dict):
        return {}

    dataset_results = {}

    for row in report.get("dataset_results", []):

        dataset = Path(row["dataset"]).name

        if dataset in dataset_results:
            raise ValueError(
                f"Duplicate dataset result: {dataset}"
            )

        dataset_results[dataset] = {
            key: value
            for key, value in row.items()
            if key != "dataset" and value is not None
        }

    requested_dataset = task.get("dataset")

    if requested_dataset is not None:

        return dataset_results.get(
            Path(requested_dataset).name,
            {}
        )

    return dataset_results
