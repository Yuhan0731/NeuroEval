import json
import time
from pathlib import Path
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

from scientific_tools import TOOLS, execute_tool
from structured_output_demo import REPORT_FORMAT
from multi_tool_demo import parse_report


MODEL = "gpt-5.4-mini"
MAX_ITERATIONS = 6

INSTRUCTIONS = (
    "You are a rigorous neuroscience research assistant. "
    "Use available tools to analyze experimental data. "
    "Use descriptive statistics for group means and differences. "
    "Use statistical testing for significance questions. "
    "Prefer Welch's t-test unless equal variances are justified. "
    "When a task requires multiple steps, use previous tool "
    "results to decide the next action. "
    "Do not invent experimental data or statistical results. "
    "Do not repeat identical tool calls unnecessarily. "
    "If a tool returns an error, assess whether it can be "
    "resolved using authorized tools and datasets. "
    "If evidence is insufficient, state the limitation. "
    "Distinguish statistical significance from biological importance."
)

INSTRUCTIONS += (
    "\n\nIn the final scientific report, include "
    "one dataset_results entry for each analyzed dataset. "
    "Use the dataset filename as its identifier. "
    "Report treatment-minus-control mean differences "
    "in the original measurement units, including "
    "percentage points for percentage-of-baseline LTP. "
    "Use null for unavailable or uncalculated values. "
    "Never invent missing numerical results. "
    "Do not perform additional statistical tests merely "
    "to populate optional numerical values. "
    "Use an empty dataset_results list when no dataset "
    "was analyzed. "
    "Use mixed_results when completed significance "
    "tests have different significance outcomes. "
    "Ensure structured numerical results agree with "
    "the narrative report."
)

def serialize_history(messages: list) -> list:
    """Convert conversation history into JSON-compatible objects."""

    history = []

    for item in messages:

        if isinstance(item, dict):
            history.append(item)
        else:
            history.append(
                item.model_dump(
                    mode="json",
                    exclude_none=True
                )
            )

    return history

def run_agent(
    question: str,
    history: list | None = None
) -> dict:
    """Run a bounded multi-step neuroscience agent."""

    load_dotenv()
    client = OpenAI()

    messages = list(history) if history is not None else []

    messages.append({
        "role": "user",
        "content": question
    })

    trace = []

    total_input_tokens = 0
    total_output_tokens = 0
    total_tool_calls = 0
    tool_rounds = 0

    start_time = time.perf_counter()

    for iteration in range(1, MAX_ITERATIONS + 1):

        print(f"\n[LLM Iteration {iteration}]")

        # Step 1: Ask the LLM to decide the next action.
        response = client.responses.create(
            model=MODEL,
            instructions=INSTRUCTIONS,
            input=messages,
            tools=TOOLS,
            tool_choice="auto",
            text={"format": REPORT_FORMAT},
            max_output_tokens=2000
        )

        if response.status != "completed":
            raise RuntimeError(
                f"Response not completed: {response.status}"
            )

        # Step 2: Record token usage.
        if response.usage is not None:
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        # Step 3: Identify requested tools.
        tool_calls = [
            item for item in response.output
            if item.type == "function_call"
        ]

        # Step 4: Stop if no more tools are requested.
        if not tool_calls:

            report = parse_report(response)
            messages.extend(response.output)
            elapsed = time.perf_counter() - start_time

            return {
                "status": "completed",
                "question": question,
                "model": response.model,
                "report": report,
                "trace": trace,
                "history": serialize_history(messages),
                "metrics": {
                    "api_calls": iteration,
                    "tool_calls": total_tool_calls,
                    "tool_rounds": tool_rounds,
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "total_tokens": (
                        total_input_tokens
                        + total_output_tokens
                    ),
                    "latency_seconds": round(elapsed, 3)
                }
            }

        # Step 5: Preserve the model's output.
        messages.extend(response.output)

        tool_rounds += 1

        # Step 6: Execute all requested tools.
        for call in tool_calls:

            arguments = json.loads(call.arguments)

            print("[Tool]", call.name)
            print("[Arguments]", arguments)

            result = execute_tool(call.name, arguments)

            total_tool_calls += 1

            print("[Result]")
            print(json.dumps(result, indent=2))

            # Record the action and observation.
            trace.append({
                "iteration": iteration,
                "call_id": call.call_id,
                "tool": call.name,
                "arguments": arguments,
                "result": result
            })

            # Return tool result to the model.
            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result)
            })

        # The loop continues using updated messages.

    # Stop if the execution budget is exhausted.
    return {
        "status": "max_iterations_reached",
        "question": question,
        "model": response.model,
        "report": None,
        "trace": trace,
        "history": serialize_history(messages),
        "metrics": {
            "api_calls": MAX_ITERATIONS,
            "tool_calls": total_tool_calls,
            "tool_rounds": tool_rounds,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": (
                total_input_tokens + total_output_tokens
            ),
            "latency_seconds": round(
                time.perf_counter() - start_time, 3
            )
        }
    }



def save_agent_result(result: dict) -> Path:
    """Save the agent report, trace, and performance metrics."""

    output_dir = Path("outputs/agent_runs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir / f"agent_{timestamp}.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    return output_path

def main():

    question = input("Ask the neuroscience agent: ")

    result = run_agent(question)

    print("\nFinal agent result:")
    print(json.dumps(result, indent=2))

    output_path = save_agent_result(result)

    print("\nResults saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
