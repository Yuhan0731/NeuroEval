import argparse
import asyncio
import hashlib
import random

from datetime import datetime, timezone

from benchmark_loader import load_tasks
from reference_loader import load_references

from mcp_agent import run_mcp_agent

from answer_extractor import extract_numeric_answer
from numeric_evaluator import evaluate_numeric

from benchmark_runner import (
    PROJECT_ROOT,
    save_json
)

from ablation_experiment import EXPERIMENTS_DIR


NUMERIC_TASK_IDS = [
    "NE001",
    "NE002",
    "NE003",
    "NE004",
    "NE009",
    "NE010"
]


MODELS = [
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gpt-5.4"
]


CONDITIONS = {
    "raw_data_only": "llm_only",
    "raw_data_tools": "tools_only"
}


def build_raw_data_prompt(task):

    task_id = task["task_id"]

    question = task["question"]

    if task_id == "NE009":

        question = (
            "Using the two supplied LTP datasets, "
            "perform a two-sided Welch's t-test "
            "on each dataset. Report the raw "
            "treatment-minus-control mean difference "
            "and whether each difference is "
            "statistically significant at alpha = 0.05."
        )

        datasets = [
            "ltp_sample.csv",
            "ltp_small_effect.csv"
        ]

    else:

        datasets = [task["dataset"]]

    if task_id == "NE010":

        question = (
            "Using ltp_sample.csv, calculate "
            "the group means and perform a "
            "two-sided Welch's t-test."
        )

    sections = [question]

    sections.append(
        "The complete raw experimental data are "
        "provided below. These data are available "
        "in the current prompt, regardless of "
        "whether you have tool access."
    )

    for dataset in datasets:

        path = PROJECT_ROOT / "data" / dataset

        csv_content = path.read_text(
            encoding="utf-8"
        )

        sections.append(
            f"Dataset filename: {dataset}\n"
            f"Raw CSV data:\n"
            f"{csv_content}"
        )

    sections.append(
        "Report your numerical answers in "
        "dataset_results using the supplied filenames. "
        "For statistical tests, report the p-value "
        "with sufficient numerical precision "
        "and the significance decision. "
        "If you cannot calculate a value reliably, "
        "use null instead of inventing it."
    )

    return "\n\n".join(sections)


async def run_numeric_task(
    task,
    reference,
    question,
    model,
    condition,
    repeat
):

    result = {
        "task_id": task["task_id"],
        "model": model,
        "condition": condition,
        "configuration": CONDITIONS[condition],
        "repeat": repeat,
        "question": question,
        "agent_result": None,
        "numeric_evaluation": None
    }

    try:

        agent_result = await run_mcp_agent(
            question=question,
            configuration=CONDITIONS[condition],
            model=model
        )

        result["agent_result"] = agent_result

        if agent_result["status"] != "completed":

            result["status"] = "agent_incomplete"

            return result

    except Exception as error:

        result["status"] = "agent_failed"
        result["error"] = str(error)

        return result

    try:

        actual = extract_numeric_answer(
            task,
            agent_result["report"]
        )

        result["extracted_answer"] = actual

        evaluation = evaluate_numeric(
            actual,
            reference["ground_truth"]
        )

        result["numeric_evaluation"] = evaluation

        result["status"] = (
            "completed"
            if evaluation["status"] == "evaluated"
            else "evaluation_incomplete"
        )

    except Exception as error:

        result["status"] = "evaluation_failed"
        result["error"] = str(error)

    return result


async def run_raw_data_experiment(
    models,
    selected_ids=None,
    repeats=1,
    seed=42
):

    if repeats < 1:
        raise ValueError("Repeats must be positive.")

    selected_ids = (
        selected_ids or NUMERIC_TASK_IDS
    )

    if not set(selected_ids).issubset(
        NUMERIC_TASK_IDS
    ):
        raise ValueError("Invalid numeric task ID.")

    tasks = [
        task for task in load_tasks()
        if task["task_id"] in selected_ids
    ]

    references = load_references()

    prompts = {
        task["task_id"]: build_raw_data_prompt(task)
        for task in tasks
    }

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    experiment_dir = (
        EXPERIMENTS_DIR / f"raw_data_{timestamp}"
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    schedule = []

    rng = random.Random(seed)

    for repeat in range(1, repeats + 1):

        conditions = [
            (model, condition)
            for model in models
            for condition in CONDITIONS
        ]

        rng.shuffle(conditions)

        for model, condition in conditions:

            for task in tasks:

                schedule.append({
                    "repeat": repeat,
                    "model": model,
                    "condition": condition,
                    "task_id": task["task_id"]
                })

    metadata = {
        "experiment": "raw_data_control",
        "models": models,
        "repeats": repeats,
        "seed": seed,
        "conditions": CONDITIONS,
        "task_ids": selected_ids,
        "schedule": schedule,
        "prompt_hashes": {
            task_id: hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest()
            for task_id, prompt in prompts.items()
        }
    }

    save_json(
        experiment_dir / "metadata.json",
        metadata
    )

    task_lookup = {
        task["task_id"]: task
        for task in tasks
    }

    results = []

    for i, item in enumerate(schedule, start=1):

        task_id = item["task_id"]

        print(
            f"\n===== RAW DATA RUN "
            f"{i}/{len(schedule)} ====="
        )

        print(item)

        result = await run_numeric_task(
            task=task_lookup[task_id],
            reference=references[task_id],
            question=prompts[task_id],
            model=item["model"],
            condition=item["condition"],
            repeat=item["repeat"]
        )

        results.append(result)

        save_json(
            experiment_dir / "task_results.json",
            results
        )

        evaluation = (
            result["numeric_evaluation"] or {}
        )

        print("Status:", result["status"])
        print("Numeric score:", evaluation.get("score"))

    print("\nExperiment saved to:")
    print(experiment_dir)

    return experiment_dir


def main():

    parser = argparse.ArgumentParser(
        description="Run the raw data control experiment."
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS
    )

    parser.add_argument(
        "--task",
        nargs="+",
        choices=NUMERIC_TASK_IDS
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=1
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    asyncio.run(
        run_raw_data_experiment(
            models=args.models,
            selected_ids=args.task,
            repeats=args.repeats,
            seed=args.seed
        )
    )


if __name__ == "__main__":
    main()
