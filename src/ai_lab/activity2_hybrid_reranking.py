import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
REPORT_DIR = PROJECT_ROOT / "reports"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

COLLECTION_NAME = "ai05_recursive_800"

TOP_K = 10
FINAL_K = 3
RRF_K = 60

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
        raise FileNotFoundError("No policy documents found.")

    documents = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8-sig").strip()

        documents.append(
            {"id": f"{file_path.name}_chunk_0", "source": file_path.name, "text": text}
        )

    return documents


# ==========================================
# 3. INITIALIZE MODELS
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("\nLoading cross-encoder model...")

reranker = CrossEncoder(RERANKER_MODEL)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = chroma_client.get_collection(name=COLLECTION_NAME)

documents = load_documents()

document_map = {item["id"]: item for item in documents}

print("\nDocuments loaded:", len(documents))
print("Vector collection count:", collection.count())


# ==========================================
# 4. INITIALIZE BM25
# ==========================================


def tokenize(text):

    return re.findall(r"\b\w+\b", text.lower())


corpus_tokens = [tokenize(item["text"]) for item in documents]

bm25 = BM25Okapi(corpus_tokens)

print("BM25 index created successfully.")


# ==========================================
# 5. VECTOR RETRIEVAL
# ==========================================


def vector_retrieval(query, top_k=TOP_K):

    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding, n_results=min(top_k, collection.count())
    )

    return results["ids"][0]


# ==========================================
# 6. BM25 KEYWORD RETRIEVAL
# ==========================================


def bm25_retrieval(query, top_k=TOP_K):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    return [documents[index]["id"] for index in ranked_indices[:top_k]]


# ==========================================
# 7. RECIPROCAL RANK FUSION
# ==========================================


def reciprocal_rank_fusion(vector_results, bm25_results, k=RRF_K):

    scores = {}

    for ranking in [vector_results, bm25_results]:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    ranked_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    return ranked_results


# ==========================================
# 8. CROSS-ENCODER RERANKING
# ==========================================


def cross_encoder_reranking(query, fused_results):

    candidates = [document_map[doc_id] for doc_id, score in fused_results[:TOP_K]]

    pairs = [(query, item["text"]) for item in candidates]

    scores = reranker.predict(pairs)

    reranked = []

    for item, score in zip(candidates, scores):
        reranked.append(
            {
                "chunk_id": item["id"],
                "source": item["source"],
                "score": round(float(score), 4),
                "document": item["text"],
            }
        )

    reranked.sort(key=lambda item: item["score"], reverse=True)

    return reranked


# ==========================================
# 9. COMPARE RETRIEVAL METHODS
# ==========================================


def evaluate_queries():

    report_results = []

    for query in QUERIES:
        print("\n" + "=" * 65)
        print("QUERY:", query)

        vector_results = vector_retrieval(query)

        bm25_results = bm25_retrieval(query)

        fused_results = reciprocal_rank_fusion(vector_results, bm25_results)

        reranked_results = cross_encoder_reranking(query, fused_results)

        print("\nVECTOR TOP 3:")

        for doc_id in vector_results[:FINAL_K]:
            print(doc_id)

        print("\nBM25 TOP 3:")

        for doc_id in bm25_results[:FINAL_K]:
            print(doc_id)

        print("\nRRF TOP 3:")

        for doc_id, score in fused_results[:FINAL_K]:
            print(doc_id, "| RRF:", round(score, 5))

        print("\nCROSS-ENCODER RERANKED TOP 3:")

        for item in reranked_results[:FINAL_K]:
            print(item["chunk_id"], "| Score:", item["score"])

        report_results.append(
            {
                "query": query,
                "vector_top_3": vector_results[:FINAL_K],
                "bm25_top_3": bm25_results[:FINAL_K],
                "rrf_top_3": [
                    {"chunk_id": doc_id, "score": round(score, 6)}
                    for doc_id, score in fused_results[:FINAL_K]
                ],
                "reranked_top_3": reranked_results[:FINAL_K],
            }
        )

    return report_results


# ==========================================
# 10. SAVE EVALUATION REPORT
# ==========================================


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = evaluate_queries()

    report = {
        "activity": "AI05 Activity 2 - Hybrid Search and Reranking",
        "documents_loaded": len(documents),
        "embedding_model": EMBEDDING_MODEL,
        "bm25": "BM25Okapi",
        "fusion_method": "Reciprocal Rank Fusion",
        "rrf_constant": RRF_K,
        "reranker_model": RERANKER_MODEL,
        "queries_tested": len(QUERIES),
        "results": results,
    }

    output_file = REPORT_DIR / "activity2_hybrid_reranking.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("HYBRID SEARCH AND RERANKING COMPLETED")
    print("=" * 65)

    print("Queries tested:", len(QUERIES))
    print("Documents indexed:", len(documents))
    print("Report saved:", output_file)


if __name__ == "__main__":
    main()
