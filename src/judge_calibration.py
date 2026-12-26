import argparse
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone
from statistics import mean, stdev

from benchmark_loader import load_tasks
from reference_loader import load_references

from scientific_judge import judge_answer
from faithfulness_judge import judge_faithfulness

from benchmark_runner import (
    PROJECT_ROOT,
    save_json
)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def hash_object(obj):

    content = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def summarize_scores(values):

    valid = [
        value for value in values
        if value is not None
    ]

    return {
        "n": len(valid),
        "scores": valid,
        "mean": mean(valid) if valid else None,
        "sd": (
            stdev(valid)
            if len(valid) > 1 else None
        ),
        "range": (
            max(valid) - min(valid)
            if valid else None
        )
    }


def load_frozen_case(run_dir, task_id):

    results = read_json(
        run_dir / "task_results.json"
    )

    row = next(
        row for row in results
        if row["task_id"] == task_id
    )

    agent = row["agent_result"]

    evaluations = row["evaluations"]

    report = agent["report"]

    evidence = evaluations["rag"]["retrieved_evidence"]

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
    }

    references = load_references()

    return {
        "run_id": run_dir.name,
        "task": tasks[task_id],
        "reference": references[task_id],
        "report": report,
        "retrieved_evidence": evidence,
        "original_rubric": evaluations.get("rubric"),
        "original_faithfulness": evaluations.get(
            "faithfulness"
        ),
        "input_hash": hash_object({
            "report": report,
            "evidence": evidence,
            "task": tasks[task_id],
            "reference": references[task_id]
        })
    }



def repeat_judges(case, repeats, output_dir):

    rows = []

    for repeat in range(1, repeats + 1):

        print(
            f"\n===== JUDGE REPEAT "
            f"{repeat}/{repeats} ====="
        )

        row = {
            "repeat": repeat,
            "input_hash": case["input_hash"]
        }

        try:

            rubric = judge_answer(
                case["task"],
                case["reference"],
                json.dumps(
                    case["report"],
                    ensure_ascii=False
                ),
                retrieved_evidence=(
                    case["retrieved_evidence"]
                )
            )

            row["rubric"] = rubric

        except Exception as error:

            row["rubric"] = {
                "status": "failed",
                "error": str(error)
            }

        try:

            faithfulness = judge_faithfulness(
                case["report"],
                case["retrieved_evidence"]
            )

            row["faithfulness"] = faithfulness

        except Exception as error:

            row["faithfulness"] = {
                "status": "failed",
                "error": str(error)
            }

        rows.append(row)

        print(
            "Rubric:",
            row["rubric"].get("score")
        )

        print(
            "Faithfulness:",
            row["faithfulness"].get("faithfulness")
        )

        print(
            "Total claims:",
            row["faithfulness"].get("total_claims")
        )

        save_json(
            output_dir / "judge_repeats.json",
            rows
        )

    return rows


def summarize_judges(rows):

    return {
        "rubric": summarize_scores([
            row["rubric"].get("score")
            for row in rows
            if row["rubric"].get("status") == "evaluated"
        ]),
        "faithfulness": summarize_scores([
            row["faithfulness"].get("faithfulness")
            for row in rows
            if row["faithfulness"].get("status")
            == "evaluated"
        ]),
        "claim_count": summarize_scores([
            row["faithfulness"].get("total_claims")
            for row in rows
            if row["faithfulness"].get("status")
            == "evaluated"
        ]),
        "citation_support": summarize_scores([
            row["faithfulness"].get("citation_support")
            for row in rows
            if row["faithfulness"].get("status")
            == "evaluated"
        ])
    }


ANCHORS = [
    {
        "id": "supported_cited",
        "answer": (
            "LTP is commonly used as a cellular "
            "model of learning and memory [ltp_11]."
        ),
        "expected_faithfulness": 1.0,
        "expected_cited_ids": ["ltp_11"]
    },
    {
        "id": "contradicted",
        "answer": (
            "Enhanced LTP alone establishes improved "
            "behavioral memory in an animal [ltp_11]."
        ),
        "expected_faithfulness": 0.0,
        "expected_cited_ids": ["ltp_11"]
    },
    {
        "id": "unsupported",
        "answer": (
            "Enhanced LTP increases hippocampal "
            "BDNF expression by 30% [ltp_11]."
        ),
        "expected_faithfulness": 0.0,
        "expected_cited_ids": ["ltp_11"]
    },
    {
        "id": "supported_uncited",
        "answer": (
            "Enhanced LTP alone does not establish "
            "improved behavioral memory in an animal."
        ),
        "expected_faithfulness": 1.0,
        "expected_cited_ids": []
    }
]


def run_anchor_cases(case, output_dir):

    evidence = [
        chunk
        for chunk in case["retrieved_evidence"]
        if chunk["chunk_id"] == "ltp_11"
    ]

    if not evidence:

        raise ValueError(
            "Calibration requires retrieved ltp_11."
        )

    results = []

    for anchor in ANCHORS:

        print("\nAnchor:", anchor["id"])

        report = {
            "summary": anchor["answer"],
            "statistical_conclusion": "not_applicable",
            "dataset_results": [],
            "limitations": [],
            "conclusion": ""
        }

        try:

            evaluation = judge_faithfulness(
                report,
                evidence
            )

        except Exception as error:

            evaluation = {
                "status": "failed",
                "error": str(error)
            }

        actual_score = evaluation.get("faithfulness")

        actual_ids = {
            chunk_id
            for claim in evaluation.get(
                "claim_results", []
            )
            for chunk_id in claim.get("cited_ids", [])
        }

        evaluated = (
            evaluation.get("status") == "evaluated"
        )

        result = {
            **anchor,
            "actual_faithfulness": actual_score,
            "actual_cited_ids": sorted(actual_ids),
            "actual_citation_support": evaluation.get(
                "citation_support"
            ),
            "faithfulness_correct": (
                actual_score
                == anchor["expected_faithfulness"]
                if evaluated else None
            ),
            "citation_extraction_correct": (
                actual_ids
                == set(anchor["expected_cited_ids"])
                if evaluated else None
            ),
            "evaluation": evaluation
        }

        results.append(result)

        print(
            "Expected:",
            anchor["expected_faithfulness"]
        )

        print("Actual:", actual_score)

        print("Cited IDs:", sorted(actual_ids))

        save_json(
            output_dir / "anchor_results.json",
            results
        )

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--task",
        default="NE010"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--anchors",
        action="store_true"
    )

    args = parser.parse_args()

    if args.repeats < 1:

        parser.error(
            "Repeats must be positive."
        )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "analysis"
        / f"judge_calibration_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    case = load_frozen_case(
        args.run,
        args.task
    )

    save_json(
        output_dir / "frozen_case.json",
        case
    )

    rows = repeat_judges(
        case,
        args.repeats,
        output_dir
    )

    summary = summarize_judges(rows)

    if args.anchors:

        anchors = run_anchor_cases(
            case,
            output_dir
        )

        summary["anchors"] = {
            "expected_cases": len(ANCHORS),
            "evaluated_cases": sum(
                a["faithfulness_correct"] is not None
                for a in anchors
            ),
            "faithfulness_correct": sum(
                a["faithfulness_correct"] is True
                for a in anchors
            ),
            "citation_extraction_correct": sum(
                a["citation_extraction_correct"] is True
                for a in anchors
            )
        }

    save_json(
        output_dir / "summary.json",
        summary
    )

    print("\n===== CALIBRATION SUMMARY =====")

    print(json.dumps(summary, indent=2))

    print("\nSaved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
