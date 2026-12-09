import numpy as np

from openai import OpenAI
from dotenv import load_dotenv


EMBEDDING_MODEL = "text-embedding-3-small"


def embed_texts(texts: list[str]) -> np.ndarray:
    """Convert a list of texts into embedding vectors."""

    load_dotenv()
    client = OpenAI()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    vectors = [
        item.embedding
        for item in sorted(
            response.data,
            key=lambda item: item.index
        )
    ]

    return np.array(vectors, dtype=float)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Cannot compare zero vectors.")

    return float(np.dot(a, b) / denominator)


def main():

    texts = [
        "Norepinephrine regulates hippocampal synaptic plasticity.",
        "Noradrenaline influences learning-related synaptic changes.",
        "Tau aggregation contributes to neurodegeneration.",
        "Espresso is prepared by forcing hot water through coffee."
    ]

    vectors = embed_texts(texts)

    print("Embedding shape:", vectors.shape)

    print("\nFirst 10 values of the first embedding:")
    print(vectors[0][:10])

    print("\nSimilarity to the first sentence:")

    for index in range(1, len(texts)):

        similarity = cosine_similarity(
            vectors[0],
            vectors[index]
        )

        print(f"\nText: {texts[index]}")
        print(f"Similarity: {similarity:.4f}")


if __name__ == "__main__":
    main()
