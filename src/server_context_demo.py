from openai import OpenAI
from dotenv import load_dotenv


MODEL = "gpt-5.4-mini"


def main():

    load_dotenv()
    client = OpenAI()

    first_response = client.responses.create(
        model=MODEL,
        input=(
            "For this conversation, my research model "
            "is a PS19 mouse model."
        ),
        store=True
    )

    print("First response:")
    print(first_response.output_text)

    print("\nResponse ID:")
    print(first_response.id)

    second_response = client.responses.create(
        model=MODEL,
        previous_response_id=first_response.id,
        input="What mouse model am I using?",
        store=True
    )

    print("\nSecond response:")
    print(second_response.output_text)

    print("\nSecond input tokens:")
    print(second_response.usage.input_tokens)


if __name__ == "__main__":
    main()