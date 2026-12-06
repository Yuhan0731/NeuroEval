import json

from openai import OpenAI
from dotenv import load_dotenv

from scientific_tools import TOOLS, execute_tool
from structured_output_demo import REPORT_FORMAT


MODEL = "gpt-5.4-mini"


INSTRUCTIONS = (
    "You are a neuroscience research assistant. "
    "Use descriptive analysis for questions about means "
    "and group differences. "
    "Use the statistical testing tool for questions "
    "about statistical significance. "
    "Prefer Welch's t-test unless equal variances "
    "are scientifically justified. "
    "Never invent experimental data or p-values. "
    "Distinguish statistical significance from "
    "biological importance. "
    "If statistical evidence is unavailable, use "
    "'insufficient_evidence' in the final report. "
    "For questions not involving significance testing, "
    "use 'not_applicable' when appropriate."
)


def parse_report(response) -> dict:
    """Parse a completed structured model response."""

    if response.status != "completed":
        raise RuntimeError(
            f"Response not completed: {response.status}"
        )

    if not response.output_text:
        raise RuntimeError("No structured report returned.")

    return json.loads(response.output_text)


def run_multi_tool(question: str) -> dict:
    """Run one round of tool calling and return a report."""

    load_dotenv()

    client = OpenAI()

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    # First API call: let the model choose tools.
    response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=messages,
        tools=TOOLS,
        tool_choice="auto",
        text={
            "format": REPORT_FORMAT
        },
        max_output_tokens=2000
    )

    if response.status != "completed":
        raise RuntimeError(
            f"First response not completed: {response.status}"
        )

    tool_calls = [
        item for item in response.output
        if item.type == "function_call"
    ]

    # Return directly if no tool is needed.
    if not tool_calls:
        print("[No tool called]")
        return parse_report(response)

    # Preserve the first model response.
    messages.extend(response.output)

    # Execute all requested tools.
    for call in tool_calls:

        arguments = json.loads(call.arguments)

        print("\n[Tool called]", call.name)
        print("[Arguments]", arguments)

        result = execute_tool(call.name, arguments)

        print("[Tool result]")
        print(json.dumps(result, indent=2))

        messages.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps(result)
        })

    # Second API call: generate the final structured report.
    final_response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=messages,
        tools=TOOLS,
        tool_choice="none",
        text={
            "format": REPORT_FORMAT
        },
        max_output_tokens=2000
    )

    return parse_report(final_response)


def main():
    question = input("Ask a neuroscience question: ")

    report = run_multi_tool(question)

    print("\nFinal scientific report:")
    print(json.dumps(report, indent=2))

    print("\nStatistical conclusion:")
    print(report["statistical_conclusion"])


if __name__ == "__main__":
    main()
