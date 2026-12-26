
import argparse
import csv
import json
import math
import re

from pathlib import Path
from statistics import mean

from benchmark_runner import save_json


P_VALUE_REFERENCES = {
    "ltp_sample.csv": 0.0013107062468981497,
    "ltp_small_effect.csv": 0.9093700088606591
}

TASK_DATASETS = {
    "NE003": "ltp_sample.csv",
    "NE004": "ltp_small_effect.csv",
    "NE010": "ltp_sample.csv"
}


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def analyze_p_values(experiment_dir):

    results = read_json(
        experiment_dir / "task_results.json"
    )

    rows = []

    for result in results:

        task_id = result["task_id"]

        if task_id not in (
            "NE003", "NE004", "NE009", "NE010"
        ):
            continue

        answer = result.get("extracted_answer") or {}

        if task_id == "NE009":

            dataset_answers = {
                dataset: answer.get(dataset, {})
                for dataset in P_VALUE_REFERENCES
            }

        else:

            dataset_answers = {
                TASK_DATASETS[task_id]: answer
            }

        for dataset, values in dataset_answers.items():

            expected = P_VALUE_REFERENCES[dataset]

            actual = values.get("p_value")

            valid = (
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and math.isfinite(actual)
                and 0 <= actual <= 1
            )

            significance = values.get(
                "statistically_significant"
            )

            rows.append({
                "model": result["model"],
                "condition": result["condition"],
                "repeat": result["repeat"],
                "task_id": task_id,
                "dataset": dataset,
                "expected_p": expected,
                "reported_p": actual,
                "valid_p": valid,
                "absolute_error": (
                    abs(actual - expected)
                    if valid else None
                ),
                "relative_error": (
                    abs(actual - expected) / expected
                    if valid else None
                ),
                "log_error": (
                    abs(math.log10(actual)
                        - math.log10(expected))
                    if valid and actual > 0
                    else None
                ),
                "p_within_tolerance": (
                    math.isclose(
                        actual,
                        expected,
                        rel_tol=0.05,
                        abs_tol=1e-6
                    )
                    if valid else False
                ),
                "significance_correct": (
                    significance == (expected < 0.05)
                    if isinstance(significance, bool)
                    else False
                ),
                "p_decision_consistent": (
                    significance == (actual < 0.05)
                    if valid
                    and isinstance(significance, bool)
                    else None
                )
            })

    return rows


def summarize_p_values(rows):

    groups = {}

    for row in rows:

        key = (
            row["model"],
            row["condition"]
        )

        groups.setdefault(key, []).append(row)

    summary = []

    for (model, condition), group in sorted(
        groups.items()
    ):

        log_errors = [
            row["log_error"]
            for row in group
            if row["log_error"] is not None
        ]

        relative_errors = [
            row["relative_error"]
            for row in group
            if row["relative_error"] is not None
        ]

        summary.append({
            "model": model,
            "condition": condition,
            "expected_p_values": len(group),
            "valid_p_values": sum(
                r["valid_p"] for r in group
            ),
            "p_accuracy": mean(
                r["p_within_tolerance"] for r in group
            ),
            "significance_accuracy": mean(
                r["significance_correct"] for r in group
            ),
            "mean_relative_error": (
                mean(relative_errors)
                if relative_errors else None
            ),
            "mean_log_error": (
                mean(log_errors)
                if log_errors else None
            ),
            "max_relative_error": (
                max(relative_errors)
                if relative_errors else None
            )
        })

    return summary


def inspect_citations(run_dir, task_id="NE010"):

    results = read_json(
        run_dir / "task_results.json"
    )

    row = next(
        row for row in results
        if row["task_id"] == task_id
    )

    agent = row.get("agent_result") or {}

    report = agent.get("report")

    report_text = json.dumps(
        report, ensure_ascii=False
    )

    evaluations = row.get("evaluations") or {}

    rag = evaluations.get("rag") or {}

    faithfulness = (
        evaluations.get("faithfulness") or {}
    )

    evidence = rag.get("retrieved_evidence") or []

    retrieved_ids = {
        chunk["chunk_id"]
        for chunk in evidence
    }

    explicit_ids = set(re.findall(
        r"\b[a-z][a-z0-9_]*_\d+\b",
        report_text
    ))

    claims = faithfulness.get("claim_results") or []

    judge_ids = {
        chunk_id
        for claim in claims
        for chunk_id in claim.get("cited_ids", [])
    }

    result = {
        "run_id": run_dir.name,
        "task_id": task_id,
        "report": report,
        "retrieved_ids": sorted(retrieved_ids),
        "explicit_report_ids": sorted(explicit_ids),
        "judge_cited_ids": sorted(judge_ids),
        "judge_ids_absent_from_report": sorted(
            judge_ids - explicit_ids
        ),
        "explicit_ids_not_retrieved": sorted(
            explicit_ids - retrieved_ids
        ),
        "citation_evaluation": rag.get("citations"),
        "faithfulness_evaluation": faithfulness
    }

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-data",
        type=Path
    )

    parser.add_argument(
        "--citation-run",
        type=Path
    )

    parser.add_argument(
        "--task",
        default="NE010"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if not args.raw_data and not args.citation_run:

        parser.error("Provide at least one source.")

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.raw_data:

        rows = analyze_p_values(args.raw_data)

        summary = summarize_p_values(rows)

        write_csv(
            args.output / "p_value_errors.csv",
            rows
        )

        write_csv(
            args.output / "p_value_summary.csv",
            summary
        )

        print(json.dumps(summary, indent=2))

    if args.citation_run:

        citation = inspect_citations(
            args.citation_run,
            task_id=args.task
        )

        save_json(
            args.output / "citation_inspection.json",
            citation
        )

        print(json.dumps(citation, indent=2))


if __name__ == "__main__":
    main()
