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
            "statistical_conclusion": {
                "type": "string",
                "enum": [
                    "significant",
                    "not_significant",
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
