import argparse
import csv
import json
import sys

from pathlib import Path
from statistics import mean, stdev

from benchmark_runner import PROJECT_ROOT


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def summarize_values(values):

    valid = [
        value for value in values
        if value is not None
    ]

    return {
        "n": len(valid),
        "mean": mean(valid) if valid else None,
        "sd": stdev(valid) if len(valid) > 1 else None
    }


def fmt(value):

    if value is None:
        return "N/A"

    return f"{value:.4f}"


def summarize_ablation(experiment_dir):

    manifest = read_json(
        experiment_dir / "manifest.json"
    )

    metrics = {
        "completion": (
            "reliability", "agent_completion_rate"
        ),
        "numeric": (
            "numeric", "mean_score"
        ),
        "rubric": (
            "scientific_rubric", "mean_score"
        ),
        "trajectory": (
            "trajectory", "mean_score"
        ),
        "tool_f1": (
            "trajectory", "mean_tool_f1"
        ),
        "evidence_coverage": (
            "rag", "mean_evidence_coverage"
        ),
        "faithfulness": (
            "rag", "mean_faithfulness"
        ),
        "mean_tokens": (
            "efficiency", "mean_agent_tokens"
        ),
        "mean_latency": (
            "efficiency", "mean_agent_latency_seconds"
        ),
        "mean_api_calls": (
            "efficiency", "mean_agent_api_calls"
        ),
        "mean_tool_calls": (
            "efficiency", "mean_tool_calls"
        )
    }

    rows = []

    for config in [
        "llm_only",
        "tools_only",
        "tools_rag",
        "tools_rag_skills"
    ]:

        runs = [
            run for run in manifest["runs"]
            if run["configuration"] == config
            and run["status"] == "finished"
        ]

        summaries = [
            read_json(
                PROJECT_ROOT
                / run["run_dir"]
                / "summary.json"
            )
            for run in runs
        ]

        for metric, path in metrics.items():

            values = [
                summary[path[0]][path[1]]
                for summary in summaries
            ]

            stats = summarize_values(values)

            rows.append({
                "configuration": config,
                "metric": metric,
                "planned_repeats": manifest["repeats"],
                "finished_runs": len(runs),
                "n": stats["n"],
                "mean": stats["mean"],
                "sd": stats["sd"]
            })

    return rows


def summarize_raw_data(experiment_dir):

    metadata = read_json(
        experiment_dir / "metadata.json"
    )

    results = read_json(
        experiment_dir / "task_results.json"
    )

    rows = []

    for model in metadata["models"]:

        for condition in metadata["conditions"]:

            repeat_scores = []
            task_scores = []

            correct_fields = 0
            total_fields = 0

            group_results = [
                row for row in results
                if row["model"] == model
                and row["condition"] == condition
            ]

            for repeat in range(
                1, metadata["repeats"] + 1
            ):

                evaluated = [
                    row["numeric_evaluation"]
                    for row in group_results
                    if row["repeat"] == repeat
                    and row["status"] == "completed"
                ]

                scores = [
                    e["score"] for e in evaluated
                ]

                if scores:
                    repeat_scores.append(mean(scores))

                task_scores.extend(scores)

                correct_fields += sum(
                    e["correct_fields"]
                    for e in evaluated
                )

                total_fields += sum(
                    e["total_fields"]
                    for e in evaluated
                )

            expected = (
                metadata["repeats"]
                * len(metadata["task_ids"])
            )

            stats = summarize_values(repeat_scores)

            rows.append({
                "model": model,
                "condition": condition,
                "expected_tasks": expected,
                "evaluated_tasks": len(task_scores),
                "evaluation_rate": (
                    len(task_scores) / expected
                ),
                "n_repeats_with_scores": stats["n"],
                "numeric_mean": stats["mean"],
                "numeric_sd": stats["sd"],
                "micro_accuracy": (
                    correct_fields / total_fields
                    if total_fields else None
                ),
                "numeric_pass_rate": (
                    sum(s == 1.0 for s in task_scores)
                    / len(task_scores)
                    if task_scores else None
                )
            })

    return rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment_dir",
        type=Path
    )

    args = parser.parse_args()

    experiment_dir = args.experiment_dir

    if (experiment_dir / "manifest.json").exists():

        rows = summarize_ablation(experiment_dir)

    else:

        rows = summarize_raw_data(experiment_dir)

    if not rows:

        raise RuntimeError("No summary rows found.")

    columns = list(rows[0])

    output_path = (
        experiment_dir / "comparison.csv"
    )

    def write_rows(file):

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: fmt(value)
                if isinstance(value, float)
                or value is None
                else value
                for key, value in row.items()
            })

    write_rows(sys.stdout)

    with output_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        write_rows(file)

    print("\nSaved to:")
    print(output_path)


if __name__ == "__main__":
    main()
