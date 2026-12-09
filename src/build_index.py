import json

from pathlib import Path

from embedding_demo import embed_texts, EMBEDDING_MODEL


PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
INDEX_PATH = PROJECT_ROOT / "outputs" / "vector_index.json"


def load_documents() -> list[dict]:
    """Load Markdown documents and split them into paragraphs."""

    chunks = []

    for file_path in sorted(KNOWLEDGE_DIR.glob("*.md")):

        content = file_path.read_text(encoding="utf-8")

        paragraphs = content.split("\n\n")

        title = file_path.stem

        if paragraphs and paragraphs[0].startswith("# "):
            title = paragraphs.pop(0).strip("# \n")

        for paragraph in paragraphs:

            # Replace line breaks and extra spaces.
            paragraph = " ".join(paragraph.split())

            if not paragraph:
                continue

            chunks.append({
                "chunk_id": f"{file_path.stem}_{len(chunks)}",
                "source": file_path.name,
                "title": title,
                "text": paragraph
            })

    return chunks


def build_index() -> Path:
    """Create and save a vector index for the knowledge base."""

    chunks = load_documents()

    if not chunks:
        raise ValueError("No knowledge documents found.")

    texts = [
        chunk["title"] + "\n" + chunk["text"]
        for chunk in chunks
    ]

    print(f"Embedding {len(texts)} document chunks...")

    vectors = embed_texts(texts)

    for chunk, vector in zip(chunks, vectors):

        chunk["embedding"] = vector.tolist()

    index = {
        "embedding_model": EMBEDDING_MODEL,
        "dimensions": int(vectors.shape[1]),
        "chunks": chunks
    }

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(INDEX_PATH, "w", encoding="utf-8") as file:
        json.dump(index, file, indent=2, ensure_ascii=False)

    return INDEX_PATH


def main():

    index_path = build_index()

    print("\nVector index saved to:")
    print(index_path)


if __name__ == "__main__":
    main()
