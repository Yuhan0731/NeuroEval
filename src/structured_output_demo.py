import json

from openai import OpenAI
from dotenv import load_dotenv



REPORT_FORMAT = {
    "type": "json_schema",
    "name": "scientific_report",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string"
            },
            "dataset_results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "dataset": {
                            "type": "string"
                        },
                        "control_mean": {
                            "type": ["number", "null"]
                        },
                        "treatment_mean": {
                            "type": ["number", "null"]
                        },
                        "mean_difference": {
                            "type": ["number", "null"]
                        },
                        "n_control": {
                            "type": ["integer", "null"]
                        },
                        "n_treatment": {
                            "type": ["integer", "null"]
                        },
                        "p_value": {
                            "type": ["number", "null"]
                        },
                        "statistically_significant": {
                            "type": ["boolean", "null"]
                        }
                    },
                    "required": [
                        "dataset",
                        "control_mean",
                        "treatment_mean",
                        "mean_difference",
                        "n_control",
                        "n_treatment",
                        "p_value",
                        "statistically_significant"
                    ],
                    "additionalProperties": False
                }
            },
            "statistical_conclusion": {
                "type": "string",
                "enum": [
                    "significant",
                    "not_significant",
                    "mixed_results",
                    "insufficient_evidence",
                    "not_applicable"
                ]
            },
            "limitations": {
                "type": "array",
                "items": {
                    "type": "string"
                }
            },
            "conclusion": {
                "type": "string"
            }
        },
        "required": [
            "summary",
            "dataset_results",
            "statistical_conclusion",
            "limitations",
            "conclusion"
        ],
        "additionalProperties": False
    }
}



def main():
    load_dotenv()

    client = OpenAI()

    response = client.responses.create(
        model="gpt-5.4-mini",
        instructions=(
            "You are a rigorous neuroscience researcher. "
            "Do not invent statistical results."
        ),
        input=(
            "Control LTP is 148% of baseline. "
            "Treatment LTP is 171% of baseline. "
            "There are three animals per group. "
            "Interpret these results."
        ),
        text={
            "format": REPORT_FORMAT
        },
        max_output_tokens=2000
    )

    if response.status != "completed":
        raise RuntimeError(
            f"Response not completed: {response.status}"
        )

    if not response.output_text:
        raise RuntimeError("No structured report returned.")

    report = json.loads(response.output_text)

    print(json.dumps(report, indent=2))

    print("\nStatistical conclusion:")
    print(report["statistical_conclusion"])


if __name__ == "__main__":
    main()
