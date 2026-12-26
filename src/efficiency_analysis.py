import argparse
import csv
import json

from pathlib import Path
from statistics import mean, median, quantiles

from cost_estimator import estimate_cost
from benchmark_runner import PROJECT_ROOT


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def safe_mean(values):

    valid = [
        value for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def percentile_95(values):

    valid = [
        value for value in values
        if value is not None
    ]

    if len(valid) < 2:
        return None

    return quantiles(
        valid,
        n=100,
        method="inclusive"
    )[94]


def extract_task_efficiency(
    row,
    model,
    configuration,
    run_id,
    repeat=None
):

    agent = row.get("agent_result") or {}

    metrics = agent.get("metrics") or {}

    input_tokens = metrics.get("input_tokens")
    output_tokens = metrics.get("output_tokens")

    cached_tokens = metrics.get(
        "cached_input_tokens"
    )

    pricing_model = (
        metrics.get("returned_model")
        or metrics.get("requested_model")
        or model
    )

    cost = None

    if (
        metrics.get("usage_complete") is True
        and input_tokens is not None
        and output_tokens is not None
    ):

        cost = estimate_cost(
            model=pricing_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens
        )

    evaluations = row.get("evaluations") or {}

    numeric = (
        row.get("numeric_evaluation")
        or evaluations.get("numeric")
        or {}
    )

    rubric = evaluations.get("rubric") or {}

    rag = evaluations.get("rag") or {}

    faithfulness = (
        evaluations.get("faithfulness") or {}
    )

    agent_latency = metrics.get("latency_seconds")

    total_latency = row.get(
        "total_latency_seconds"
    )

    overhead = (
        total_latency - agent_latency
        if total_latency is not None
        and agent_latency is not None
        else None
    )

    return {
        "model": model,
        "configuration": configuration,
        "run_id": run_id,
        "repeat": repeat,
        "task_id": row["task_id"],
        "status": row["status"],
        "agent_completed": (
            agent.get("status") == "completed"
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_tokens,
        "total_tokens": metrics.get("total_tokens"),
        "usage_complete": metrics.get(
            "usage_complete"
        ),
        "cost_usd": (
            cost["total_cost_usd"] if cost else None
        ),
        "cost_basis": (
            cost["cost_basis"] if cost else None
        ),
        "agent_latency": agent_latency,
        "total_latency": total_latency,
        "evaluation_overhead": overhead,
        "api_calls": metrics.get("api_calls"),
        "tool_calls": metrics.get("tool_calls"),
        "numeric_applicable": (
            "numeric" in row.get("evaluation_types", [])
            or "numeric_evaluation" in row
        ),
        "numeric_score": numeric.get("score"),
        "rubric_score": rubric.get("score"),
        "evidence_coverage": rag.get(
            "evidence_coverage"
        ),
        "faithfulness": faithfulness.get(
            "faithfulness"
        )
    }


def load_benchmark_run(run_dir, repeat=None):

    metadata = read_json(
        run_dir / "metadata.json"
    )

    results = read_json(
        run_dir / "task_results.json"
    )

    return [
        extract_task_efficiency(
            row=row,
            model=metadata["agent_model"],
            configuration=metadata["configuration"],
            run_id=run_dir.name,
            repeat=repeat
        )
        for row in results
    ]


def load_ablation_experiment(experiment_dir):

    manifest = read_json(
        experiment_dir / "manifest.json"
    )

    rows = []

    for run in manifest["runs"]:

        if run["status"] != "finished":

            print("Skipping unfinished run:", run)

            continue

        run_dir = (
            PROJECT_ROOT / run["run_dir"]
        )

        rows.extend(
            load_benchmark_run(
                run_dir,
                repeat=run["repeat"]
            )
        )

    return rows


def load_raw_data_experiment(experiment_dir):

    results = read_json(
        experiment_dir / "task_results.json"
    )

    return [
        extract_task_efficiency(
            row=row,
            model=row["model"],
            configuration=row["condition"],
            run_id=experiment_dir.name,
            repeat=row["repeat"]
        )
        for row in results
    ]


def summarize_efficiency(rows):

    groups = {}

    for row in rows:

        key = (
            row["model"],
            row["configuration"]
        )

        groups.setdefault(key, []).append(row)

    summary = []

    for (model, configuration), group in sorted(
        groups.items()
    ):

        costs = [
            row["cost_usd"]
            for row in group
            if row["cost_usd"] is not None
        ]

        latencies = [
            row["agent_latency"]
            for row in group
            if row["agent_latency"] is not None
        ]

        completed = sum(
            row["agent_completed"]
            for row in group
        )

        total_cost = (
            sum(costs)
            if len(costs) == len(group)
            else None
        )

        numeric_tasks = [
            row for row in group
            if row["numeric_applicable"]
        ]

        numeric_successes = sum(
            row["numeric_score"] == 1.0
            for row in numeric_tasks
        )

        numeric_costs = [
            row["cost_usd"]
            for row in numeric_tasks
            if row["cost_usd"] is not None
        ]

        cost_per_numeric_success = (
            sum(numeric_costs) / numeric_successes
            if numeric_successes
            and len(numeric_costs) == len(numeric_tasks)
            else None
        )

        mean_cost = safe_mean(costs)

        summary.append({
            "model": model,
            "configuration": configuration,
            "tasks": len(group),
            "agent_completed": completed,
            "cost_observed_tasks": len(costs),
            "mean_input_tokens": safe_mean([
                row["input_tokens"] for row in group
            ]),
            "mean_output_tokens": safe_mean([
                row["output_tokens"] for row in group
            ]),
            "mean_cost_usd": mean_cost,
            "total_cost_usd": total_cost,
            "cost_per_1000_tasks_usd": (
                mean_cost * 1000
                if mean_cost is not None
                else None
            ),
            "mean_latency": safe_mean(latencies),
            "p50_latency": (
                median(latencies)
                if latencies else None
            ),
            "p95_latency": percentile_95(latencies),
            "mean_total_latency": safe_mean([
                row["total_latency"] for row in group
            ]),
            "mean_evaluation_overhead": safe_mean([
                row["evaluation_overhead"]
                for row in group
            ]),
            "mean_api_calls": safe_mean([
                row["api_calls"] for row in group
            ]),
            "mean_tool_calls": safe_mean([
                row["tool_calls"] for row in group
            ]),
            "numeric_mean": safe_mean([
                row["numeric_score"] for row in group
            ]),
            "rubric_mean": safe_mean([
                row["rubric_score"] for row in group
            ]),
            "faithfulness_mean": safe_mean([
                row["faithfulness"] for row in group
            ]),
            "numeric_successes": numeric_successes,
            "numeric_attempts": len(numeric_tasks),
            "cost_per_numeric_success": (
                cost_per_numeric_success
            )
        })

    return summary


def write_csv(path, rows):

    if not rows:
        raise ValueError("No rows to export.")

    columns = list(rows[0])

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: (
                    f"{value:.9f}"
                    if isinstance(value, float)
                    else value
                )
                for key, value in row.items()
            })


def main():

    parser = argparse.ArgumentParser(
        description="Analyze NeuroEval cost and latency."
    )

    parser.add_argument(
        "--ablation",
        type=Path
    )

    parser.add_argument(
        "--raw-data",
        type=Path
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    source_count = sum([
        args.ablation is not None,
        args.raw_data is not None,
        args.runs is not None
    ])

    if source_count != 1:
        parser.error(
            "Choose exactly one experiment source."
        )

    if args.ablation:

        rows = load_ablation_experiment(
            args.ablation
        )

    elif args.raw_data:

        rows = load_raw_data_experiment(
            args.raw_data
        )

    else:

        rows = []

        for run_dir in args.runs:

            rows.extend(
                load_benchmark_run(run_dir)
            )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = summarize_efficiency(rows)

    write_csv(
        args.output / "task_efficiency.csv",
        rows
    )

    write_csv(
        args.output / "efficiency_summary.csv",
        summary
    )

    for row in summary:

        print(json.dumps(row, indent=2))

    print("\nResults saved to:")
    print(args.output)


if __name__ == "__main__":
    main()
