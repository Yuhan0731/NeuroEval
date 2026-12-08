import json

from pathlib import Path


MEMORY_PATH = Path("memory/conversation.json")


def load_history() -> list:
    """Load previously saved conversation history."""

    if not MEMORY_PATH.exists():
        return []

    with open(
        MEMORY_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        history = json.load(file)

    if not isinstance(history, list):
        raise ValueError("Invalid conversation history.")

    return history


def save_history(history: list) -> None:
    """Save conversation history to local storage."""

    MEMORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = MEMORY_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            history,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_path.replace(MEMORY_PATH)


def clear_history() -> None:
    """Delete the saved conversation history."""

    MEMORY_PATH.unlink(missing_ok=True)


def get_recent_history(
    history: list,
    max_turns: int = 3
) -> list:
    """Keep complete recent user turns."""

    if max_turns <= 0:
        raise ValueError("max_turns must be positive.")

    user_indices = [
        index
        for index, item in enumerate(history)
        if item.get("role") == "user"
    ]

    if len(user_indices) <= max_turns:
        return list(history)

    start_index = user_indices[-max_turns]

    return history[start_index:]
