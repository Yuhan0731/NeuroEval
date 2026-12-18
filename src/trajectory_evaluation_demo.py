
import json

from benchmark_loader import load_tasks

from trajectory_evaluator import (
    load_trajectory_references,
    evaluate_trajectory
)


def make_mock_call(
    tool,
    arguments,
    success=True
):
    """Create a simulated execution trace entry."""

    return {
        "tool": tool,
        "arguments": arguments,
        "success": success,
        "result": {},
        "latency_seconds": 0.01
    }


def main():

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
    }

    references = load_trajectory_references()

    mock_traces = {

        "NE001": [
            make_mock_call(
                "analyze_ltp",
                {
                    "file_path":
                        "data/ltp_sample.csv"
                }
            )
        ],

        "NE003": [
            make_mock_call(
                "perform_t_test",
                {
                    "file_path":
                        "data/ltp_sample.csv",
                    "test_type": "student"
                }
            )
        ],

        "NE009": [
            make_mock_call(
                "list_datasets",
                {}
            ),
            make_mock_call(
                "perform_t_test",
                {
                    "file_path":
                        "data/ltp_sample.csv",
                    "test_type": "welch"
                }
            )
        ]
    }

    for task_id, trace in mock_traces.items():

        result = evaluate_trajectory(
            tasks[task_id],
            trace,
            references[task_id]
        )

        print(f"\nTask: {task_id}")

        print(
            json.dumps(
                result,
                indent=2
            )
        )


if __name__ == "__main__":
    main()
