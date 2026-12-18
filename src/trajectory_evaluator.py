import json
from pathlib import Path

from benchmark_loader import load_tasks


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAJECTORY_FILE = (
    PROJECT_ROOT
    / "benchmark"
    / "trajectory_references.json"
)


def load_trajectory_references(
    file_path=TRAJECTORY_FILE
):
    """Load expected tool calls for benchmark tasks."""

    with open(file_path, "r", encoding="utf-8") as f:
        references = json.load(f)

    tasks = load_tasks()

    expected_ids = {
        task["task_id"]
        for task in tasks
        if "trajectory" in task["evaluation_types"]
    }

    if set(references) != expected_ids:
        raise ValueError(
            "Trajectory references do not match tasks."
        )

    for task in tasks:

        task_id = task["task_id"]

        if task_id not in references:
            continue

        calls = references[task_id]

        if not isinstance(calls, list) or not calls:
            raise ValueError(
                f"Invalid expected calls: {task_id}"
            )

        for call in calls:
            if not isinstance(call["arguments"], dict):
                raise ValueError(
                    f"Invalid arguments: {task_id}"
                )

        call_tools = {
            call["tool"] for call in calls
        }

        if call_tools != set(task["expected_tools"]):
            raise ValueError(
                f"Expected tools mismatch: {task_id}"
            )

    return references

def evaluate_tool_selection(
    trace,
    expected_tools
):
    """Evaluate tool selection using unique tool names."""

    actual = {
        call["tool"]
        for call in trace
    }

    expected = set(expected_tools)

    matched = actual & expected

    precision = (
        len(matched) / len(actual)
        if actual else None
    )

    recall = (
        len(matched) / len(expected)
        if expected else None
    )

    if expected:

        if precision is None or recall == 0:
            f1 = 0.0

        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

    else:
        f1 = None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_tools": sorted(matched),
        "missing_tools": sorted(expected - actual),
        "extra_tools": sorted(actual - expected)
    }

def matches_expected_call(actual, expected):
    """Check tool name and required arguments."""

    if actual["tool"] != expected["tool"]:
        return False

    actual_args = actual["arguments"]
    expected_args = expected["arguments"]

    return all(
        key in actual_args
        and actual_args[key] == value
        for key, value in expected_args.items()
    )


def evaluate_expected_calls(trace, expected_calls):
    """Match expected calls against observed execution."""

    call_results = []

    used_indices = set()

    for expected in expected_calls:

        same_tool = [
            i for i, actual in enumerate(trace)
            if actual["tool"] == expected["tool"]
        ]

        matching_indices = [
            i for i in same_tool
            if matches_expected_call(
                trace[i],
                expected
            )
        ]

        successful_indices = [
            i for i in matching_indices
            if trace[i]["success"]
            and i not in used_indices
        ]

        matched_index = (
            successful_indices[0]
            if successful_indices else None
        )

        if matched_index is not None:

            used_indices.add(matched_index)

            reason = "matched_successful_call"

        elif not same_tool:

            reason = "missing_tool"

        elif not matching_indices:

            reason = "argument_mismatch"

        elif not any(
            trace[i]["success"]
            for i in matching_indices
        ):

            reason = "execution_failed"

        else:

            reason = "no_unused_matching_call"

        call_results.append({
            "expected_call": expected,
            "tool_called": bool(same_tool),
            "arguments_matched": bool(
                matching_indices
            ),
            "completed": matched_index is not None,
            "matched_trace_index": matched_index,
            "reason": reason
        })

    total = len(expected_calls)

    arguments_matched = sum(
        item["arguments_matched"]
        for item in call_results
    )

    completed = sum(
        item["completed"]
        for item in call_results
    )

    return {
        "expected_calls": total,
        "arguments_matched": arguments_matched,
        "completed_calls": completed,
        "argument_coverage": (
            arguments_matched / total
            if total else None
        ),
        "call_coverage": (
            completed / total
            if total else None
        ),
        "call_results": call_results
    }

def evaluate_execution(trace):
    """Measure execution success and repeated calls."""

    total_calls = len(trace)

    successful_calls = sum(
        call["success"]
        for call in trace
    )

    seen_successful = set()

    redundant_calls = []

    for i, call in enumerate(trace):

        if not call["success"]:
            continue

        signature = (
            call["tool"],
            json.dumps(
                call["arguments"],
                sort_keys=True
            )
        )

        if signature in seen_successful:

            redundant_calls.append({
                "trace_index": i,
                "tool": call["tool"],
                "arguments": call["arguments"]
            })

        seen_successful.add(signature)

    return {
        "total_calls": total_calls,
        "successful_calls": successful_calls,
        "failed_calls": (
            total_calls - successful_calls
        ),
        "execution_success_rate": (
            successful_calls / total_calls
            if total_calls else None
        ),
        "potentially_redundant_calls": len(
            redundant_calls
        ),
        "redundant_call_details": redundant_calls,
        "total_tool_latency_seconds": sum(
            call.get("latency_seconds", 0)
            for call in trace
        )
    }


def evaluate_trajectory(
    task,
    trace,
    expected_calls
):
    """Evaluate the observed agent trajectory."""

    if "trajectory" not in task["evaluation_types"]:

        return {
            "status": "not_applicable",
            "score": None,
            "passed": None
        }

    if not expected_calls:
        raise ValueError(
            "Trajectory task has no expected calls."
        )

    selection = evaluate_tool_selection(
        trace,
        task["expected_tools"]
    )

    coverage = evaluate_expected_calls(
        trace,
        expected_calls
    )

    execution = evaluate_execution(trace)

    return {
        "status": "evaluated",
        "task_id": task["task_id"],
        "score": coverage["call_coverage"],
        "passed": (
            coverage["completed_calls"]
            == coverage["expected_calls"]
        ),
        "tool_selection": selection,
        "call_coverage": coverage,
        "execution": execution
    }
