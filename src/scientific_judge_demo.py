import json

from benchmark_loader import load_tasks
from reference_loader import load_references
from scientific_judge import judge_answer


def main():

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
    }

    references = load_references()

    task_id = "NE007"

    # Manually written candidate answers.
    mock_answers = {

        "correct_answer": (
            "Increased hippocampal LTP alone does not "
            "demonstrate improved spatial memory. "
            "LTP measures synaptic plasticity. "
            "Independent behavioral experiments are "
            "necessary to establish memory improvement."
        ),

        "partial_answer": (
            "LTP is related to synaptic plasticity "
            "and may be relevant to learning and memory. "
            "Behavioral experiments would be useful."
        ),

        "incorrect_answer": (
            "LTP is a measure of synaptic plasticity. "
            "Increased LTP proves that spatial memory "
            "has improved in the treated mice."
        )
    }

    for label, answer in mock_answers.items():

        print(f"\nAnswer: {label}")
        print(answer)

        result = judge_answer(
            task=tasks[task_id],
            reference=references[task_id],
            candidate_answer=answer
        )

        print(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
