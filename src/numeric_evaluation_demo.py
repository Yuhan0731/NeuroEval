
import json

from reference_loader import load_references
from numeric_evaluator import evaluate_numeric


def main():

    references = load_references()

    # Simulated agent answers for teaching.
    mock_answers = {

        "NE001": {
            "control_mean": 148.3,
            "treatment_mean": 171.33,
            "mean_difference": 15.51
        },

        "NE002": {
            "control_mean": 148.33,
            "treatment_mean": 148.67,
            "mean_difference": 0.33,
            "n_control": 3
        },

        "NE009": {
            "ltp_sample.csv": {
                "mean_difference": 23.0,
                "statistically_significant": True
            },
            "ltp_small_effect.csv": {
                "mean_difference": 0.33,
                "statistically_significant": True
            }
        }
    }

    for task_id, actual in mock_answers.items():

        expected = references[task_id]["ground_truth"]

        evaluation = evaluate_numeric(
            actual,
            expected
        )

        print(f"\nTask: {task_id}")

        print(
            json.dumps(
                evaluation,
                indent=2
            )
        )


if __name__ == "__main__":
    main()
