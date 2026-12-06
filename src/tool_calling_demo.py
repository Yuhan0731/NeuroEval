import json

from openai import OpenAI
from dotenv import load_dotenv

from ltp_analysis import analyze_ltp


MODEL = "gpt-5.4-mini"

INSTRUCTIONS = (
    "You are a neuroscience research assistant. "
    "Use the available analysis tool when the user "
    "requests analysis of an LTP dataset. "
    "Do not invent experimental data or statistical tests. "
    "Never claim statistical significance without "
    "sufficient statistical evidence."
)

ALLOWED_FILES = {
    "data/ltp_sample.csv",
    "data/ltp_small_effect.csv"
}

TOOLS = [
    {
        "type": "function",
        "name": "analyze_ltp",
        "description": (
            "Analyze hippocampal LTP endpoint data "
            "from a CSV file and return group means, "
            "mean difference, and sample sizes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the LTP CSV file."
                }
            },
            "required": ["file_path"],
            "additionalProperties": False
        },
        "strict": True
    }
]


def run_tool_calling(question: str) -> str:
    """Let an LLM request and use an LTP analysis tool."""

    load_dotenv()

    client = OpenAI()

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    # Step 1: Let the model decide whether to call a tool.
    response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_output_tokens=2000
    )

    if response.status != "completed":
        raise RuntimeError(
            f"First response not completed: {response.status}"
        )

    # Step 2: Identify tool calls.
    tool_calls = [
        item for item in response.output
        if item.type == "function_call"
    ]

    # Step 3: Return directly if no tool is needed.
    if not tool_calls:
        print("[No tool called]")
        return response.output_text

    # Step 4: Preserve the model's previous output.
    messages.extend(response.output)

    # Step 5: Execute requested tools locally.
    for call in tool_calls:

        arguments = json.loads(call.arguments)

        print("\n[Tool called]", call.name)
        print("[Arguments]", arguments)

        if call.name == "analyze_ltp":

            file_path = arguments["file_path"]

            if file_path not in ALLOWED_FILES:
                result = {
                    "error": "Dataset is not permitted."
                }
            else:
                result = analyze_ltp(file_path)

        else:
            result = {
                "error": "Unknown tool."
            }

        print("[Tool result]")
        print(json.dumps(result, indent=2))

        messages.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps(result)
        })

    # Step 6: Send tool results back to the model.
    final_response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=messages,
        tools=TOOLS,
        tool_choice="none",
        max_output_tokens=2000
    )

    if final_response.status != "completed":
        raise RuntimeError(
            f"Final response not completed: "
            f"{final_response.status}"
        )

    return final_response.output_text


def main():

    question = input("Ask a neuroscience question: ")

    answer = run_tool_calling(question)

    print("\nFinal answer:")
    print(answer)


if __name__ == "__main__":
    main()
