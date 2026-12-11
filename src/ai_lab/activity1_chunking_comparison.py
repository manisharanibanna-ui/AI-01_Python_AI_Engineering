import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
REPORT_DIR = PROJECT_ROOT / "reports"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

FIXED_COLLECTION = "ai05_fixed_500"
RECURSIVE_COLLECTION = "ai05_recursive_800"

QUERIES = [
    "How many sick leave days do employees receive annually?",
    "What are the standard working hours?",
    "What are the password security requirements?",
    "How should employees report security incidents?",
    "Where should employees store important business files?",
]


# ==========================================
# 2. LOAD POLICY DOCUMENTS
# ==========================================


def load_documents():
    files = sorted(POLICY_DIR.glob("*.md"))

    if not files:
        raise FileNotFoundError("No policy files found.")

    documents = []

    for file_path in files:
        documents.append(
            {
                "source": file_path.name,
                "text": file_path.read_text(encoding="utf-8-sig").strip(),
            }
        )

    return documents


# ==========================================
# 3. FIXED CHARACTER CHUNKING
# ==========================================


def fixed_chunker(text, chunk_size=500):
    chunks = []

    for start in range(0, len(text), chunk_size):
        chunk = text[start : start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

    return chunks


# ==========================================
# 4. RECURSIVE CHARACTER CHUNKING
# ==========================================


def recursive_chunker(text, chunk_size=800, overlap=100):
    """Split using paragraph, line, and word boundaries."""

    if len(text) <= chunk_size:
        return [text] if text else []

    separators = ["\n\n", "\n", " ", ""]

    def split_text(value, separator_index=0):

        if len(value) <= chunk_size:
            return [value]

        if separator_index >= len(separators):
            return [
                value[i : i + chunk_size]
                for i in range(0, len(value), chunk_size - overlap)
            ]

        separator = separators[separator_index]

        if separator == "":
            return [
                value[i : i + chunk_size]
                for i in range(0, len(value), chunk_size - overlap)
            ]

        if separator not in value:
            return split_text(value, separator_index + 1)

        parts = value.split(separator)
        chunks = []
        current = ""

        for part in parts:
            if len(part) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""

                chunks.extend(split_text(part, separator_index + 1))
                continue

            candidate = current + separator + part if current else part

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                current = current[-overlap:] + separator + part

                if len(current) > chunk_size:
                    current = part

        if current:
            chunks.append(current)

        return [chunk.strip() for chunk in chunks if chunk.strip()]

    return split_text(text)


# ==========================================
# 5. CREATE CHROMA COLLECTIONS
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def create_collection(name, documents, chunker):

    try:
        chroma_client.delete_collection(name=name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        chunks = chunker(document["text"])

        for index, chunk in enumerate(chunks):
            chunk_id = f"{document['source']}_chunk_{index}"

            ids.append(chunk_id)
            texts.append(chunk)

            metadatas.append({"source": document["source"], "chunk_id": chunk_id})

    embeddings = embedding_model.encode(texts, show_progress_bar=True).tolist()

    collection.upsert(
        ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings
    )

    print(f"\nCollection: {name}")
    print("Chunks created:", len(texts))
    print("Chunks stored:", collection.count())

    return collection


# ==========================================
# 6. RETRIEVE TOP-3 RESULTS
# ==========================================


def retrieve_results(collection, query, k=3):

    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding, n_results=min(k, collection.count())
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        retrieved.append(
            {
                "chunk_id": results["ids"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": round(results["distances"][0][i], 4),
                "document": results["documents"][0][i],
            }
        )

    return retrieved


# ==========================================
# 7. COMPARE BOTH CHUNKING STRATEGIES
# ==========================================


def compare_retrieval(fixed_collection, recursive_collection):

    comparison = []

    for query in QUERIES:
        fixed_results = retrieve_results(fixed_collection, query)

        recursive_results = retrieve_results(recursive_collection, query)

        fixed_ids = {item["chunk_id"] for item in fixed_results}

        recursive_ids = {item["chunk_id"] for item in recursive_results}

        overlap = len(fixed_ids & recursive_ids)

        comparison.append(
            {
                "query": query,
                "fixed_500_top3": fixed_results,
                "recursive_800_100_top3": recursive_results,
                "common_top3_results": overlap,
            }
        )

        print("\n" + "=" * 65)
        print("QUERY:", query)

        print("\nFIXED 500 - TOP 3")

        for item in fixed_results:
            print(item["chunk_id"], "| Distance:", item["distance"])

        print("\nRECURSIVE 800/100 - TOP 3")

        for item in recursive_results:
            print(item["chunk_id"], "| Distance:", item["distance"])

        print("\nCommon top-3 results:", overlap)

    return comparison


# ==========================================
# 8. SAVE ACTIVITY REPORT
# ==========================================


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_documents()

    print("\nPOLICY DOCUMENTS:", len(documents))

    fixed_collection = create_collection(
        FIXED_COLLECTION, documents, lambda text: fixed_chunker(text, 500)
    )

    recursive_collection = create_collection(
        RECURSIVE_COLLECTION, documents, lambda text: recursive_chunker(text, 800, 100)
    )

    comparison = compare_retrieval(fixed_collection, recursive_collection)

    report = {
        "activity": "AI05 Activity 1 - Chunking Comparison",
        "documents_loaded": len(documents),
        "embedding_model": EMBEDDING_MODEL,
        "fixed_chunking": {
            "strategy": "Fixed character",
            "chunk_size": 500,
            "overlap": 0,
            "collection": FIXED_COLLECTION,
            "total_chunks": fixed_collection.count(),
        },
        "recursive_chunking": {
            "strategy": "Recursive character",
            "chunk_size": 800,
            "overlap": 100,
            "collection": RECURSIVE_COLLECTION,
            "total_chunks": recursive_collection.count(),
        },
        "queries_tested": len(QUERIES),
        "comparison_results": comparison,
    }

    output_file = REPORT_DIR / "activity1_chunking_comparison.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("CHUNKING COMPARISON COMPLETED")
    print("=" * 65)

    print("Documents loaded:", len(documents))
    print("Fixed chunks:", fixed_collection.count())
    print("Recursive chunks:", recursive_collection.count())
    print("Queries tested:", len(QUERIES))
    print("Report saved:", output_file)


if __name__ == "__main__":
    main()
