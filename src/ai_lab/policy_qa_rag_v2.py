import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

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
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

COLLECTION_NAME = "policy_qa_rag_v2"
TOP_K = 3
RETRIEVAL_CANDIDATES = 10
RELEVANCE_THRESHOLD = 0.70
RRF_K = 60


# ==========================================
# 2. LOAD MODELS AND VECTOR DATABASE
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Loading cross-encoder model...")

reranker = CrossEncoder(RERANKER_MODEL)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 3. LOAD POLICY DOCUMENTS
# ==========================================


def load_documents():
    """Load policy documents and create one record per chunk."""

    files = sorted(POLICY_DIR.glob("*.md"))

    if not files:
        raise FileNotFoundError("No policy documents found.")

    records = []

    for file_path in files:
        content = file_path.read_text(encoding="utf-8-sig")
        chunks = split_into_chunks(content)

        lines = content.splitlines()
        section = "General Policy"

        if lines and lines[0].startswith("#"):
            section = lines[0].replace("#", "").strip()

        for index, chunk in enumerate(chunks):
            records.append(
                {
                    "id": f"{file_path.stem}_chunk_{index}",
                    "document": chunk,
                    "source": file_path.name,
                    "section": section,
                }
            )

    return records


# ==========================================
# 4. DOCUMENT CHUNKING AND INGESTION
# ==========================================


def split_into_chunks(text, chunk_size=600, overlap=100):
    """Split documents into overlapping chunks."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def ingest():
    """Embed and store policy chunks in the v2 collection."""

    records = load_documents()

    ids = [record["id"] for record in records]
    documents = [record["document"] for record in records]

    metadatas = [
        {
            "source": record["source"],
            "section": record["section"],
            "chunk_id": record["id"],
        }
        for record in records
    ]

    print("\nGenerating policy embeddings...")

    embeddings = embedding_model.encode(documents, show_progress_bar=True).tolist()

    collection.upsert(
        ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
    )

    print("\nV2 INGESTION RESULTS")
    print("--------------------")
    print("Policy files:", len(set(ids_item.split("_chunk_")[0] for ids_item in ids)))
    print("Chunks created:", len(documents))
    print("Chunks stored:", collection.count())

    return records


# ==========================================
# 5. PREPARE BM25 INDEX
# ==========================================

policy_records = load_documents()

bm25_tokens = [record["document"].lower().split() for record in policy_records]

bm25_index = BM25Okapi(bm25_tokens)


# ==========================================
# 6. VECTOR SEARCH
# ==========================================


def vector_search(query, k=RETRIEVAL_CANDIDATES):
    """Retrieve candidates using semantic vector similarity."""

    if collection.count() == 0:
        return []

    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding, n_results=min(k, collection.count())
    )

    candidates = []

    for i in range(len(results["ids"][0])):
        candidates.append(
            {
                "chunk_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return candidates


# ==========================================
# 7. BM25 KEYWORD SEARCH
# ==========================================


def bm25_search(query, k=RETRIEVAL_CANDIDATES):
    """Retrieve candidates using BM25 keyword matching."""

    tokens = query.lower().split()
    scores = bm25_index.get_scores(tokens)

    ranked_indices = sorted(
        range(len(scores)), key=lambda index: scores[index], reverse=True
    )

    candidates = []

    for index in ranked_indices[:k]:
        record = policy_records[index]

        candidates.append(
            {
                "chunk_id": record["id"],
                "document": record["document"],
                "metadata": {
                    "source": record["source"],
                    "section": record["section"],
                    "chunk_id": record["id"],
                },
                "bm25_score": float(scores[index]),
            }
        )

    return candidates


# ==========================================
# 8. RECIPROCAL RANK FUSION
# ==========================================


def reciprocal_rank_fusion(vector_results, bm25_results):
    """Combine vector and BM25 rankings using RRF."""

    fused_scores = defaultdict(float)
    candidate_lookup = {}

    for ranking in (vector_results, bm25_results):
        for rank, candidate in enumerate(ranking, start=1):
            chunk_id = candidate["chunk_id"]

            fused_scores[chunk_id] += 1 / (RRF_K + rank)

            candidate_lookup[chunk_id] = candidate

    ranked_ids = sorted(
        fused_scores, key=lambda chunk_id: fused_scores[chunk_id], reverse=True
    )

    fused_results = []

    for chunk_id in ranked_ids:
        candidate = candidate_lookup[chunk_id].copy()
        candidate["rrf_score"] = fused_scores[chunk_id]

        fused_results.append(candidate)

    return fused_results


# ==========================================
# 9. CROSS-ENCODER RERANKING
# ==========================================


def rerank(query, candidates):
    """Rerank fused candidates using cross-encoder scores."""

    if not candidates:
        return []

    pairs = [(query, candidate["document"]) for candidate in candidates]

    scores = reranker.predict(pairs)

    reranked = []

    for candidate, score in zip(candidates, scores):
        updated = candidate.copy()
        updated["rerank_score"] = float(score)

        reranked.append(updated)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)

    return reranked


# ==========================================
# 10. HYBRID RETRIEVAL PIPELINE
# ==========================================


def retrieve(query):
    """Run vector search, BM25, RRF and cross-encoder reranking."""

    # Retrieve all vector results to obtain cosine distances
    # for every policy chunk, including BM25-only candidates.
    all_vector_results = vector_search(query, k=collection.count())

    vector_results = all_vector_results[:RETRIEVAL_CANDIDATES]

    # Create a lookup of cosine distances for all chunks.
    distance_lookup = {
        item["chunk_id"]: item["distance"] for item in all_vector_results
    }

    keyword_results = bm25_search(query)

    # Add cosine distance to every BM25 candidate.
    for candidate in keyword_results:
        candidate["distance"] = distance_lookup[candidate["chunk_id"]]

    # Combine vector and keyword rankings.
    fused_results = reciprocal_rank_fusion(vector_results, keyword_results)

    # Rerank the combined candidates.
    reranked_results = rerank(query, fused_results)

    return reranked_results[:TOP_K]


# ==========================================
# 11. GENERATE GROUNDED ANSWER
# ==========================================


def answer(query):
    """Generate a cited answer using reranked context."""

    retrieved = retrieve(query)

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
5. Use citations in square brackets.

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
# 12. RUN 30-QUESTION EVALUATION
# ==========================================


def run_evaluation():

    with open(DATASET_PATH, encoding="utf-8-sig") as file:
        questions = json.load(file)

    results = []

    print("\nRAG V2 - HYBRID AND RERANKED EVALUATION")
    print("=======================================")

    for item in questions:
        question_id = item["id"]
        query = item["question"]
        expected_source = item["source"]
        answerable = item["answerable"]

        print("\n" + "=" * 65)
        print(f"TEST {question_id}: {query}")
        print("=" * 65)

        start_time = time.perf_counter()
        result = answer(query)
        latency = time.perf_counter() - start_time

        generated_answer = result["answer"]
        retrieved = result["retrieved"]
        relevant = result["relevant"]

        print("\nRERANKED RETRIEVAL:")

        for rank, chunk in enumerate(retrieved, start=1):
            print(
                "Rank:",
                rank,
                "|",
                chunk["chunk_id"],
                "| Source:",
                chunk["metadata"]["source"],
                "| Rerank score:",
                round(chunk["rerank_score"], 4),
            )

        print("\nGENERATED ANSWER:")
        print(generated_answer)

        retrieved_sources = [chunk["metadata"]["source"] for chunk in retrieved]

        relevant_sources = [chunk["metadata"]["source"] for chunk in relevant]

        retrieval_rank = (
            retrieved_sources.index(expected_source) + 1
            if answerable and expected_source in retrieved_sources
            else None
        )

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

        print("SOURCE MATCH:", source_match)
        print("CITATION PRESENT:", citation_present)
        print("RETRIEVAL RANK:", retrieval_rank)
        print("REFUSAL:", refusal)
        print("AUTOMATED CHECK:", "PASS" if auto_check else "REVIEW")

        results.append(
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
                "latency_seconds": round(latency, 6),
                "llm_called": result["llm_called"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"],
            }
        )

    # ======================================
    # 13. CALCULATE EVALUATION METRICS
    # ======================================

    answerable_results = [result for result in results if result["answerable"]]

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

    passed = sum(result["automated_check"] == "PASS" for result in results)

    latencies = [result["latency_seconds"] for result in results]

    answerable_latencies = [result["latency_seconds"] for result in answerable_results]

    unanswerable_latencies = [
        result["latency_seconds"] for result in results if not result["answerable"]
    ]

    total_prompt_tokens = sum(result["prompt_tokens"] for result in results)

    total_completion_tokens = sum(result["completion_tokens"] for result in results)

    total_tokens = sum(result["total_tokens"] for result in results)

    llm_calls = sum(result["llm_called"] for result in results)

    summary = {
        "total_questions": len(results),
        "answerable_questions": total_answerable,
        "unanswerable_questions": len(results) - total_answerable,
        "automated_checks_passed": passed,
        "needs_review": len(results) - passed,
        "hit_rate_at_3": hit_rate_at_3,
        "mrr_at_3": mrr_at_3,
        "successful_retrievals": hits_at_3,
        "average_latency_seconds": statistics.mean(latencies) if latencies else 0,
        "median_latency_seconds": statistics.median(latencies) if latencies else 0,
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

    print("\n" + "=" * 65)
    print("RAG V2 FINAL EVALUATION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    # ======================================
    # 14. SAVE V2 REPORT
    # ======================================

    report_path = REPORT_DIR / "policy_qa_rag_v2_eval30_test_log.json"

    report = {"summary": summary, "results": results}

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nRAG V2 evaluation report saved to:", report_path)


# ==========================================
# 15. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    ingest()

    run_evaluation()

    print("\nPOLICY Q&A RAG V2 EVALUATION COMPLETED")
