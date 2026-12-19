import asyncio
import json

from benchmark_loader import load_tasks
from reference_loader import load_references
from mcp_agent import run_mcp_agent

from rag_evaluator import evaluate_rag
from faithfulness_judge import judge_faithfulness
from scientific_judge import judge_answer


async def main():

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
    }

    references = load_references()

    task_id = "NE006"

    task = tasks[task_id]
    reference = references[task_id]

    agent_result = await run_mcp_agent(
        task["question"]
    )

    if agent_result["status"] != "completed":
        print("Agent did not complete the task.")
        return

    report = agent_result["report"]

    rag_result = evaluate_rag(
        task,
        reference,
        agent_result
    )

    actual_evidence = rag_result[
        "retrieved_evidence"
    ]

    faithfulness = judge_faithfulness(
        report,
        actual_evidence
    )

    rubric = judge_answer(
        task,
        reference,
        json.dumps(report),
        retrieved_evidence=actual_evidence
    )

    results = {
        "task_id": task_id,
        "agent_report": report,
        "rag_evaluation": rag_result,
        "faithfulness_evaluation": faithfulness,
        "scientific_evaluation": rubric
    }

    print("\n===== FINAL EVALUATION =====")

    print(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
