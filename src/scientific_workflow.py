import json
import time
from pathlib import Path
from datetime import datetime
import argparse

from ltp_analysis import analyze_ltp
from llm_demo import ask_llm


def run_workflow(file_path: str) -> dict:
    """Analyze LTP data and generate a scientific interpretation."""

    analysis = analyze_ltp(file_path)

    analysis_json = json.dumps(analysis, indent=2)

    prompt = (
        "The following results were calculated from "
        "a hippocampal LTP experiment.\n\n"
        f"{analysis_json}\n\n"
        "Interpret the results, quantify the group difference, "
        "and discuss the limitations of the experiment."
    )

    instructions = (
        "You are a neuroscience research assistant. "
        "Prioritize scientific accuracy. "
        "Use only the provided experimental results. "
        "Do not invent data or statistical tests. "
        "Never claim statistical significance without "
        "sufficient statistical evidence."
    )

    start_time = time.perf_counter()

    llm_result = ask_llm(prompt, instructions)

    end_time = time.perf_counter()

    latency_seconds = end_time - start_time

    return {
        "dataset": file_path,
        "analysis": analysis,
        "llm_result": llm_result,
        "latency_seconds": round(latency_seconds, 3)
    }


def save_result(result: dict) -> Path:
    """Save workflow results as a timestamped JSON file."""

    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = output_dir / f"ltp_{timestamp}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    return output_path



def main():
    parser = argparse.ArgumentParser(
        description="Analyze LTP data using a scientific AI workflow."
    )

    parser.add_argument(
        "file_path",
        help="Path to the input CSV dataset."
    )

    args = parser.parse_args()

    result = run_workflow(args.file_path)

    print("Statistical summary:")
    print(json.dumps(result["analysis"], indent=2))

    print("\nScientific interpretation:")
    print(result["llm_result"]["answer"])

    print("\nPerformance:")
    print("Model:", result["llm_result"]["model"])
    print("Total tokens:", result["llm_result"]["total_tokens"])
    print("Latency:", result["latency_seconds"], "seconds")

    output_path = save_result(result)

    print("\nResults saved to:")
    print(output_path)



if __name__ == "__main__":
    main()
