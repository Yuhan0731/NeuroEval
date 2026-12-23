import argparse
import asyncio
import hashlib
import json
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

from benchmark_loader import load_tasks
from reference_loader import load_references

from mcp_agent import run_mcp_agent
from neuroscience_agent import MODEL, MAX_ITERATIONS

from answer_extractor import extract_numeric_answer
from numeric_evaluator import evaluate_numeric
from scientific_judge import judge_answer, JUDGE_MODEL
from scientific_judge import JUDGE_PROMPT_VERSION

from trajectory_evaluator import (
    load_trajectory_references,
    evaluate_trajectory
)

from rag_evaluator import evaluate_rag
from faithfulness_judge import judge_faithfulness

from benchmark_summary import (
    summarize_results,
    export_summary_csv
)

from agent_config import (
    CONFIGURATIONS,
    get_config,
    get_allowed_tools
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNS_DIR = (
    PROJECT_ROOT / "outputs" / "benchmark_runs"
)


def evaluate_task(
    task,
    reference,
    trajectory_reference,
    agent_result
):
    """Route a completed agent run to applicable evaluators."""

    evaluations = {}

    evaluation_types = task["evaluation_types"]

    report = agent_result["report"]

    actual_evidence = None

    def record_evaluation(name, function, *args, **kwargs):

        try:
            evaluations[name] = function(
                *args,
                **kwargs
            )

        except Exception as error:

            evaluations[name] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error)
            }

    # 1. Numeric evaluation.
    if "numeric" in evaluation_types:

        def numeric_evaluation():

            actual = extract_numeric_answer(
                task,
                report
            )

            return evaluate_numeric(
                actual,
                reference["ground_truth"]
            )

        record_evaluation(
            "numeric",
            numeric_evaluation
        )

    # 2. Trajectory evaluation.
    if "trajectory" in evaluation_types:

        record_evaluation(
            "trajectory",
            evaluate_trajectory,
            task,
            agent_result["trace"],
            trajectory_reference
        )

    # 3. RAG evaluation.
    if "retrieval" in evaluation_types:

        record_evaluation(
            "rag",
            evaluate_rag,
            task,
            reference,
            agent_result
        )

        rag = evaluations["rag"]

        if rag["status"] == "evaluated":

            actual_evidence = rag[
                "retrieved_evidence"
            ]

            record_evaluation(
                "faithfulness",
                judge_faithfulness,
                report,
                actual_evidence
            )

        else:

            evaluations["faithfulness"] = {
                "status": "skipped",
                "reason": "RAG evaluation unavailable"
            }

    # 4. Scientific rubric evaluation.
    if "rubric" in evaluation_types:

        record_evaluation(
            "rubric",
            judge_answer,
            task,
            reference,
            json.dumps(
                report,
                ensure_ascii=False
            ),
            retrieved_evidence=actual_evidence
        )

    return evaluations


async def run_task(
    task,
    reference,
    trajectory_reference,
    configuration="tools_rag_skills",
    model=MODEL
):
    """Run and evaluate one benchmark task."""

    started = time.perf_counter()

    result = {
        "task_id": task["task_id"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "question": task["question"],
        "evaluation_types": task["evaluation_types"],
        "agent_result": None,
        "evaluations": {}
    }

    try:

        agent_result = await run_mcp_agent(
            task["question"],
            configuration=configuration,
            model=model
        )

        result["agent_result"] = agent_result

    except Exception as error:

        result["status"] = "agent_failed"

        result["error_type"] = type(error).__name__
        result["error"] = str(error)

    else:

        if agent_result["status"] != "completed":

            result["status"] = "agent_incomplete"

        else:

            result["evaluations"] = evaluate_task(
                task,
                reference,
                trajectory_reference,
                agent_result
            )

            all_evaluated = all(
                evaluation["status"] == "evaluated"
                for evaluation in result["evaluations"].values()
            )

            result["status"] = (
                "completed"
                if all_evaluated
                else "evaluation_incomplete"
            )

    result["total_latency_seconds"] = round(
        time.perf_counter() - started,
        3
    )

    return result


def save_json(path, data):
    """Save JSON using a temporary file."""

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary_path.replace(path)


def get_git_info():

    try:

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True
        ).strip()

        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True
        ).strip()

        return {
            "commit": commit,
            "dirty_worktree": bool(status)
        }

    except (OSError, subprocess.SubprocessError):

        return {
            "commit": None,
            "dirty_worktree": None
        }


def file_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def build_metadata(
    tasks,
    configuration="tools_rag_skills",
    model=MODEL
):
    tracked_files = [
        "benchmark/tasks.json",
        "benchmark/references.json",
        "benchmark/trajectory_references.json",
        "outputs/vector_index.json"
    ]

    return {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "agent_model": model,
        "judge_model": JUDGE_MODEL,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "max_iterations": MAX_ITERATIONS,
        "configuration": configuration,
        "capabilities": get_config(configuration),
        "allowed_tools": get_allowed_tools(
            get_config(configuration)
        ),
        "task_ids": [
            t["task_id"] for t in tasks
        ],
        "git": get_git_info(),
        "file_hashes": {
            name: file_sha256(PROJECT_ROOT / name)
            for name in tracked_files
        }
    }


async def run_benchmark(
    selected_ids=None,
    configuration="tools_rag_skills",
    model=MODEL
):
    """Run selected benchmark tasks and save results."""
    get_config(configuration)
    tasks = load_tasks()

    if selected_ids:

        available_ids = {
            task["task_id"] for task in tasks
        }

        unknown_ids = set(selected_ids) - available_ids

        if unknown_ids:
            raise ValueError(
                f"Unknown task IDs: {unknown_ids}"
            )

        tasks = [
            task for task in tasks
            if task["task_id"] in selected_ids
        ]

    references = load_references()

    trajectory_references = (
        load_trajectory_references()
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    safe_model_name = model.replace("/", "_")

    run_dir = (
        RUNS_DIR
        / f"run_{timestamp}_{safe_model_name}_{configuration}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    metadata = build_metadata(
        tasks,
        configuration=configuration,
        model=model
    )

    metadata["run_id"] = run_dir.name

    save_json(
        run_dir / "metadata.json",
        metadata
    )

    results = []

    for i, task in enumerate(tasks, start=1):

        task_id = task["task_id"]

        print(
            f"\n===== TASK {i}/{len(tasks)} "
            f"| {task_id} ====="
        )

        try:

            result = await run_task(
                task,
                references[task_id],
                trajectory_references.get(
                    task_id, []
                ),
                configuration=configuration,
                model=model
            )

        except Exception as error:

            result = {
                "task_id": task_id,
                "category": task["category"],
                "difficulty": task["difficulty"],
                "question": task["question"],
                "evaluation_types": task["evaluation_types"],
                "status": "runner_failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "agent_result": None,
                "evaluations": {},
                "total_latency_seconds": None
            }

        results.append(result)

        save_json(
            run_dir / "task_results.json",
            results
        )

        print(
            f"[Task finished] "
            f"{task_id}: {result['status']}"
        )

    summary = summarize_results(results)

    save_json(
        run_dir / "summary.json",
        summary
    )

    export_summary_csv(
        results,
        run_dir / "summary.csv"
    )

    print("\n===== BENCHMARK SUMMARY =====")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nResults saved to:")

    print(run_dir)

    return run_dir


def main():

    parser = argparse.ArgumentParser(
        description="Run the NeuroEval benchmark."
    )

    parser.add_argument(
        "--task",
        nargs="+",
        help="Optional benchmark task IDs."
    )

    parser.add_argument(
        "-c",
        "--configuration",
        choices=list(CONFIGURATIONS),
        default="tools_rag_skills",
        help="Agent capability configuration."
    )

    parser.add_argument(
        "-m",
        "--model",
        default=MODEL,
        help="Candidate LLM model name."
    )

    args = parser.parse_args()

    asyncio.run(
        run_benchmark(
            selected_ids=args.task,
            configuration=args.configuration,
            model=args.model
        )
    )

if __name__ == "__main__":
    main()
