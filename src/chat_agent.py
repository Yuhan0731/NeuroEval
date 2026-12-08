import json

from neuroscience_agent import run_agent
from memory import get_recent_history


from memory import (
    load_history,
    save_history,
    clear_history
)


def main():

    history = load_history()

    print("NeuroEval Chat Agent")
    print("Type 'exit' to quit.")
    print("Type 'reset' to clear conversation history.")

    print(f"Loaded {len(history)} conversation items.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            break

        if question.lower() == "reset":
            history = []
            clear_history()

            print("Conversation history cleared.")
            continue

        if not question:
            continue

        active_history = get_recent_history(
            history,
            max_turns=3
        )
        result = run_agent(question, active_history)

        if result["status"] == "completed":

            new_messages = result["history"][len(active_history):]

            history.extend(new_messages)

            save_history(history)

            print("\nAssistant:")
            print(json.dumps(result["report"], indent=2))

            print("\n[Conversation items]", len(history))
            print("[Metrics]", result["metrics"])

        else:
            print("The agent did not complete the task.")


if __name__ == "__main__":
    main()
