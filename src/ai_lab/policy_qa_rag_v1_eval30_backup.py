import json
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
DATASET_PATH = PROJECT_ROOT / "data" / "policy_qa_test_questions_30.json"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    timeout=30.0,
    max_retries=2,
)

MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

COLLECTION_NAME = "policy_qa_rag_v1"
TOP_K = 3
RELEVANCE_THRESHOLD = 0.70


# ==========================================
# 2. INITIALIZE EMBEDDING MODEL AND CHROMADB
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
        raise FileNotFoundError("No policy documents found.")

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

    print("\nGenerating policy embeddings...")

    embeddings = embedding_model.encode(documents, show_progress_bar=True).tolist()

    collection.upsert(
        ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
    )

    print("\nINGESTION RESULTS")
    print("-----------------")
    print("Policy files:", len(files))
    print("Chunks created:", len(documents))
    print("Chunks stored:", collection.count())


# ==========================================
# 5. RETRIEVE RELEVANT POLICY CHUNKS
# ==========================================


def retrieve(query, k=TOP_K):
    """Retrieve top-k policy chunks with cosine distances."""

    if collection.count() == 0:
        return []

    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding, n_results=min(k, collection.count())
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        retrieved.append(
            {
                "chunk_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return retrieved


# ==========================================
# 6. GENERATE ANSWER WITH CITATIONS
# ==========================================


def answer(query):
    """Generate grounded answers with citations or refuse."""

    retrieved = retrieve(query, TOP_K)

    relevant = [item for item in retrieved if item["distance"] <= RELEVANCE_THRESHOLD]

    if not relevant:
        return {
            "answer": ("I don't know based on the available policy documents."),
            "retrieved": retrieved,
            "relevant": relevant,
        }

    context = "\n\n".join(
        f"[{item['chunk_id']}]\n{item['document']}" for item in relevant
    )

    prompt = f"""
You are a company HR and IT policy assistant.

Answer the question using only the supplied policy context.

Rules:
1. Do not use outside knowledge.
2. Do not invent policy information.
3. If the context does not answer the question, say:
   "I don't know based on the available policy documents."
4. Cite every factual answer using its exact chunk ID.
5. Use citations in square brackets, for example:
   [policy_01_chunk_0].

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
                    "You are a policy assistant. Use only the provided policy context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=500,
    )

    generated_answer = response.choices[0].message.content or ""

    return {"answer": generated_answer, "retrieved": retrieved, "relevant": relevant}


# ==========================================
# 7. RUN 15-QUESTION SMOKE TEST
# ==========================================


def run_smoke_test():
    """Test answerable and unanswerable policy questions."""

    with open(DATASET_PATH, encoding="utf-8-sig") as file:
        questions = json.load(file)

    test_results = []

    print("\nRAG V1 - 30 QUESTION BASELINE")
    print("================================")

    for item in questions:
        question_id = item["id"]
        query = item["question"]
        expected_source = item["source"]
        answerable = item["answerable"]

        print("\n" + "=" * 65)
        print(f"TEST {question_id}: {query}")
        print("=" * 65)

        result = answer(query)

        generated_answer = result["answer"]
        retrieved = result["retrieved"]
        relevant = result["relevant"]

        print("\nRETRIEVED CHUNKS:")

        for chunk in retrieved:
            print(
                chunk["chunk_id"],
                "| Source:",
                chunk["metadata"]["source"],
                "| Distance:",
                round(chunk["distance"], 4),
            )

        print("\nGENERATED ANSWER:")
        print(generated_answer)

        retrieved_sources = [chunk["metadata"]["source"] for chunk in relevant]

        source_match = expected_source in retrieved_sources if answerable else None

        citation_present = (
            any(chunk["chunk_id"] in generated_answer for chunk in relevant)
            if answerable
            else None
        )

        refusal = "I don't know" in generated_answer

        if answerable:
            auto_check = source_match and citation_present and not refusal
        else:
            auto_check = refusal

        print("\nEXPECTED ANSWER:")
        print(item["expected_answer"])

        print("SOURCE MATCH:", source_match)
        print("CITATION PRESENT:", citation_present)
        print("REFUSAL:", refusal)
        print("AUTOMATED CHECK:", "PASS" if auto_check else "REVIEW")

        test_results.append(
            {
                "question_id": question_id,
                "question": query,
                "answerable": answerable,
                "expected_answer": item["expected_answer"],
                "expected_source": expected_source,
                "generated_answer": generated_answer,
                "retrieved_sources": retrieved_sources,
                "source_match": source_match,
                "citation_present": citation_present,
                "refusal": refusal,
                "automated_check": "PASS" if auto_check else "REVIEW",
            }
        )

    passed = sum(result["automated_check"] == "PASS" for result in test_results)

    print("\n" + "=" * 65)
    print("FINAL TEST SUMMARY")
    print("=" * 65)
    print("Total questions:", len(test_results))
    print("Automated checks passed:", passed)
    print("Needs review:", len(test_results) - passed)

    report_path = REPORT_DIR / "policy_qa_rag_v1_eval30_test_log.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(test_results, file, indent=4, ensure_ascii=False)
    print("\nTest log saved to:", report_path)


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    ingest()

    run_smoke_test()

    print("\nPOLICY Q&A RAG V1 COMPLETED")
