from openai import OpenAI
from dotenv import load_dotenv


def ask_llm(
    prompt: str,
    instructions: str = "You are a helpful scientific assistant.",
    model: str = "gpt-5.4-mini"
) -> dict:
    """Send a scientific question to an LLM and return its response."""

    load_dotenv()

    client = OpenAI()

    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=prompt,
        max_output_tokens=1000
    )

    if response.status != "completed":
        raise RuntimeError(
            f"LLM response not completed: {response.status}"
        )

    return {
        "model": response.model,
        "answer": response.output_text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens
    }


def main():
    question = (
        "A treatment increases hippocampal LTP "
        "from 148% to 171% of baseline. "
        "Can we conclude that the treatment "
        "significantly improves synaptic plasticity?"
    )

    instructions = (
        "You are a neuroscience research assistant. "
        "Prioritize scientific accuracy. "
        "Distinguish observations from conclusions. "
        "Never claim statistical significance without "
        "sufficient statistical evidence."
    )

    result = ask_llm(question, instructions)

    print("Question:")
    print(question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nModel:", result["model"])
    print("Total tokens:", result["total_tokens"])


if __name__ == "__main__":
    main()
