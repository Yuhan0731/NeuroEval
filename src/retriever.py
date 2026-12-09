import json

import numpy as np

from embedding_demo import (
    embed_texts,
    cosine_similarity,
    EMBEDDING_MODEL
)

from build_index import INDEX_PATH


def search_knowledge(
    query: str,
    top_k: int = 3
) -> list[dict]:
    """Retrieve relevant knowledge chunks using cosine similarity."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Vector index not found. Run build_index.py first."
        )

    with open(INDEX_PATH, "r", encoding="utf-8") as file:
        index = json.load(file)

    if index["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch. Rebuild index.")

    query_vector = embed_texts([query])[0]

    if len(query_vector) != index["dimensions"]:
        raise ValueError("Embedding dimensions do not match.")

    results = []

    for chunk in index["chunks"]:

        document_vector = np.array(
            chunk["embedding"],
            dtype=float
        )

        score = cosine_similarity(
            query_vector,
            document_vector
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "title": chunk["title"],
            "text": chunk["text"],
            "similarity": round(score, 6)
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]


def main():

    query = input("Search neuroscience knowledge: ")

    results = search_knowledge(query, top_k=3)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
