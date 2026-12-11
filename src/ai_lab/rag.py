import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in project .env file")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    timeout=30.0,
    max_retries=2,
)

MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_policy_chunks"

RELEVANCE_THRESHOLD = 0.50


# ==========================================
# 2. INITIALIZE MODELS AND VECTOR DATABASE
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 3. DOCUMENT CHUNKING
# ==========================================


def split_into_chunks(text, chunk_size=600, overlap=100):
    """Split policy documents into overlapping chunks."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 4. INGEST POLICY DOCUMENTS
# ==========================================


def ingest():
    """Load, chunk, embed, and store policy documents."""

    files = sorted(POLICY_DIR.glob("*.md"))

    if not files:
        raise FileNotFoundError(f"No Markdown policy files found in {POLICY_DIR}")

    ids = []
    documents = []
    metadatas = []

    for file_path in files:
        content = file_path.read_text(encoding="utf-8-sig")
        lines = content.splitlines()

        section = "General Policy"

        if lines and lines[0].startswith("#"):
            section = lines[0].replace("#", "").strip()

        chunks = split_into_chunks(content)

        for index, chunk in enumerate(chunks):
            chunk_id = f"{file_path.stem}_chunk_{index}"

            ids.append(chunk_id)
            documents.append(chunk)

            metadatas.append(
                {"source": file_path.name, "section": section, "chunk_id": chunk_id}
            )

    print("\nGenerating embeddings...")

    embeddings = embedding_model.encode(documents, show_progress_bar=True).tolist()

    collection.upsert(
        ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
    )

    print("\nINGESTION RESULTS")
    print("-----------------")
    print("Policy files loaded:", len(files))
    print("Chunks created:", len(documents))
    print("Chunks stored:", collection.count())
    print("Collection:", COLLECTION_NAME)


# ==========================================
# 5. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ==========================================


def retrieve(query, k=3):
    """Retrieve the top-k most similar policy chunks."""

    if collection.count() == 0:
        print("No documents found. Run ingest() first.")
        return []

    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding, n_results=min(k, collection.count())
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        retrieved_chunks.append(
            {
                "chunk_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    print("\nRETRIEVAL RESULTS")
    print("-----------------")

    for item in retrieved_chunks:
        print("Chunk ID:", item["chunk_id"])
        print("Source:", item["metadata"]["source"])
        print("Distance:", round(item["distance"], 4))

    return retrieved_chunks


# ==========================================
# 6. GENERATE ANSWER WITH RELEVANCE FILTER
# ==========================================


def answer(query):
    """Generate an answer only from sufficiently relevant chunks."""

    retrieved_chunks = retrieve(query, k=3)

    relevant_chunks = [
        item for item in retrieved_chunks if item["distance"] <= RELEVANCE_THRESHOLD
    ]

    print("\nRELEVANCE CHECK")
    print("---------------")
    print("Threshold:", RELEVANCE_THRESHOLD)
    print("Relevant chunks:", len(relevant_chunks))

    if not relevant_chunks:
        return "I don't know. No sufficiently relevant policy information was found."

    context = "\n\n".join(
        f"[{item['chunk_id']}]\n{item['document']}" for item in relevant_chunks
    )

    prompt = f"""
You are a company policy assistant.

Answer the question using only the policy context below.

Rules:
1. Do not invent policy information.
2. If the context does not contain the answer, say:
   "I don't know based on the available policy documents."
3. Cite the chunk ID supporting each factual answer.
4. Include citations in square brackets.
5. Do not use outside knowledge.

Policy context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions using only "
                    "the provided company policy documents."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=500,
    )

    return response.choices[0].message.content


# ==========================================
# 7. TEST THE RAG PIPELINE
# ==========================================

if __name__ == "__main__":
    ingest()

    test_questions = [
        "How many sick leave days do employees receive?",
        "Who won the FIFA World Cup in 2022?",
        "What is the capital of Japan?",
    ]

    for question in test_questions:
        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        print("\nANSWER:")
        print(answer(question))

    print("\nACTIVITY 3 TESTING COMPLETED")
