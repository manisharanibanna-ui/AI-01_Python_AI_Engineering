import json
import os
import statistics
import time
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
# 6. GENERATE ANSWER WITH PERFORMANCE DATA
# ==========================================


def answer(query):
    """Generate grounded answers and capture token usage."""

    retrieved = retrieve(query, TOP_K)

    relevant = [item for item in retrieved if item["distance"] <= RELEVANCE_THRESHOLD]

    if not relevant:
        return {
            "answer": ("I don't know based on the available policy documents."),
            "retrieved": retrieved,
            "relevant": relevant,
            "llm_called": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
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

    usage = response.usage

    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else 0

    return {
        "answer": generated_answer,
        "retrieved": retrieved,
        "relevant": relevant,
        "llm_called": True,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


# ==========================================
# 7. RUN 30-QUESTION PERFORMANCE EVALUATION
# ==========================================


def run_smoke_test():
    """Evaluate retrieval, answers, latency, and token usage."""

    with open(DATASET_PATH, encoding="utf-8-sig") as file:
        questions = json.load(file)

    test_results = []

    print("\nRAG V1 - 30 QUESTION PERFORMANCE BASELINE")
    print("==========================================")

    for item in questions:
        question_id = item["id"]
        query = item["question"]
        expected_source = item["source"]
        answerable = item["answerable"]

        print("\n" + "=" * 65)
        print(f"TEST {question_id}: {query}")
        print("=" * 65)

        # Measure complete answer pipeline latency.
        start_time = time.perf_counter()
        result = answer(query)
        latency_seconds = time.perf_counter() - start_time

        generated_answer = result["answer"]
        retrieved = result["retrieved"]
        relevant = result["relevant"]

        prompt_tokens = result["prompt_tokens"]
        completion_tokens = result["completion_tokens"]
        total_tokens = result["total_tokens"]
        llm_called = result["llm_called"]

        print("\nRETRIEVED CHUNKS:")

        for rank, chunk in enumerate(retrieved, start=1):
            print(
                "Rank:",
                rank,
                "|",
                chunk["chunk_id"],
                "| Source:",
                chunk["metadata"]["source"],
                "| Distance:",
                round(chunk["distance"], 4),
            )

        print("\nGENERATED ANSWER:")
        print(generated_answer)

        print("\nPERFORMANCE:")
        print("Latency (seconds):", round(latency_seconds, 4))
        print("LLM called:", llm_called)
        print("Prompt tokens:", prompt_tokens)
        print("Completion tokens:", completion_tokens)
        print("Total tokens:", total_tokens)

        # Preserve original top-k ranking.
        retrieved_sources = [chunk["metadata"]["source"] for chunk in retrieved]

        # Keep threshold-filtered sources separately.
        relevant_sources = [chunk["metadata"]["source"] for chunk in relevant]

        # Find the rank of the expected source.
        retrieval_rank = (
            retrieved_sources.index(expected_source) + 1
            if answerable and expected_source in retrieved_sources
            else None
        )

        # Original threshold-based source check.
        source_match = expected_source in relevant_sources if answerable else None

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
        print("RETRIEVAL RANK:", retrieval_rank)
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
                "relevant_sources": relevant_sources,
                "retrieval_rank": retrieval_rank,
                "source_match": source_match,
                "citation_present": citation_present,
                "refusal": refusal,
                "automated_check": "PASS" if auto_check else "REVIEW",
                "latency_seconds": round(latency_seconds, 6),
                "llm_called": llm_called,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
        )

    # ======================================
    # 8. CALCULATE RETRIEVAL METRICS
    # ======================================

    answerable_results = [result for result in test_results if result["answerable"]]

    unanswerable_results = [
        result for result in test_results if not result["answerable"]
    ]

    total_answerable = len(answerable_results)

    hits_at_3 = sum(
        result["retrieval_rank"] is not None and result["retrieval_rank"] <= 3
        for result in answerable_results
    )

    reciprocal_ranks = [
        1 / result["retrieval_rank"] if result["retrieval_rank"] is not None else 0
        for result in answerable_results
    ]

    hit_rate_at_3 = hits_at_3 / total_answerable if total_answerable else 0

    mrr_at_3 = sum(reciprocal_ranks) / total_answerable if total_answerable else 0

    passed = sum(result["automated_check"] == "PASS" for result in test_results)

    # ======================================
    # 9. CALCULATE PERFORMANCE METRICS
    # ======================================

    all_latencies = [result["latency_seconds"] for result in test_results]

    answerable_latencies = [result["latency_seconds"] for result in answerable_results]

    unanswerable_latencies = [
        result["latency_seconds"] for result in unanswerable_results
    ]

    total_prompt_tokens = sum(result["prompt_tokens"] for result in test_results)

    total_completion_tokens = sum(
        result["completion_tokens"] for result in test_results
    )

    total_tokens = sum(result["total_tokens"] for result in test_results)

    llm_calls = sum(result["llm_called"] for result in test_results)

    performance = {
        "average_latency_seconds": statistics.mean(all_latencies)
        if all_latencies
        else 0,
        "median_latency_seconds": statistics.median(all_latencies)
        if all_latencies
        else 0,
        "average_answerable_latency_seconds": statistics.mean(answerable_latencies)
        if answerable_latencies
        else 0,
        "average_unanswerable_latency_seconds": statistics.mean(unanswerable_latencies)
        if unanswerable_latencies
        else 0,
        "total_llm_calls": llm_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
    }

    # ======================================
    # 10. PRINT FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print("Total questions:", len(test_results))
    print("Answerable questions:", total_answerable)
    print("Unanswerable questions:", len(unanswerable_results))
    print("Automated checks passed:", passed)
    print("Needs review:", len(test_results) - passed)

    print("\nRETRIEVAL METRICS")
    print("-----------------")
    print("Hit Rate@3:", round(hit_rate_at_3, 4))
    print("MRR@3:", round(mrr_at_3, 4))
    print("Successful retrievals:", hits_at_3, "/", total_answerable)

    print("\nPERFORMANCE METRICS")
    print("-------------------")
    print(
        "Average latency:", round(performance["average_latency_seconds"], 4), "seconds"
    )
    print("Median latency:", round(performance["median_latency_seconds"], 4), "seconds")
    print(
        "Average answerable latency:",
        round(performance["average_answerable_latency_seconds"], 4),
        "seconds",
    )
    print(
        "Average unanswerable latency:",
        round(performance["average_unanswerable_latency_seconds"], 4),
        "seconds",
    )
    print("Total LLM calls:", llm_calls)
    print("Total prompt tokens:", total_prompt_tokens)
    print("Total completion tokens:", total_completion_tokens)
    print("Total tokens:", total_tokens)

    # ======================================
    # 11. SAVE SEPARATE PERFORMANCE REPORT
    # ======================================

    report_path = REPORT_DIR / "policy_qa_rag_v1_eval30_performance_test_log.json"

    summary = {
        "total_questions": len(test_results),
        "answerable_questions": total_answerable,
        "unanswerable_questions": len(unanswerable_results),
        "automated_checks_passed": passed,
        "needs_review": len(test_results) - passed,
        "hit_rate_at_3": hit_rate_at_3,
        "mrr_at_3": mrr_at_3,
        "successful_retrievals": hits_at_3,
        **performance,
    }

    report = {"summary": summary, "results": test_results}

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nPerformance report saved to:", report_path)


# ==========================================
# 12. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    ingest()

    run_smoke_test()

    print("\nPOLICY Q&A RAG V1 PERFORMANCE EVALUATION COMPLETED")
