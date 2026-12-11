import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Connect to the existing ChromaDB collection
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_collection("ai05_recursive_800")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Ten labelled questions with their correct policy chunk IDs
test_cases = [
    {
        "question": "How many sick leave days do employees receive annually?",
        "relevant_ids": ["policy_01.md_chunk_0"],
    },
    {
        "question": "What are the standard working hours?",
        "relevant_ids": ["policy_04.md_chunk_0"],
    },
    {
        "question": "What are the password security requirements?",
        "relevant_ids": ["policy_07.md_chunk_0"],
    },
    {
        "question": "How should employees report security incidents?",
        "relevant_ids": ["policy_12.md_chunk_0"],
    },
    {
        "question": "Where should employees store important business files?",
        "relevant_ids": ["policy_20.md_chunk_0"],
    },
    {
        "question": "What should employees do when they arrive late?",
        "relevant_ids": ["policy_02.md_chunk_0"],
    },
    {
        "question": "What approval is needed to work from home?",
        "relevant_ids": ["policy_03.md_chunk_0"],
    },
    {
        "question": "How soon must employees submit reimbursement receipts?",
        "relevant_ids": ["policy_05.md_chunk_0"],
    },
    {
        "question": "Who must approve business travel before booking?",
        "relevant_ids": ["policy_06.md_chunk_0"],
    },
    {
        "question": "Can employees send sensitive information through personal email?",
        "relevant_ids": ["policy_08.md_chunk_0"],
    },
]


def evaluate_ranked_results(retrieved_ids, relevant_ids, k):
    """Return Hit@k and Reciprocal Rank@k for one query."""
    relevant_ids = set(relevant_ids)
    top_k = retrieved_ids[:k]

    for rank, chunk_id in enumerate(top_k, start=1):
        if chunk_id in relevant_ids:
            return 1, 1 / rank

    return 0, 0.0


all_results = []

print("RETRIEVAL EVALUATION: HIT RATE AND MRR")
print("=" * 55)
print("Documents in collection:", collection.count())

for index, test in enumerate(test_cases, start=1):
    question = test["question"]
    relevant_ids = test["relevant_ids"]

    query_embedding = model.encode(question).tolist()

    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_ids = search_results["ids"][0]

    hit_3, rr_3 = evaluate_ranked_results(retrieved_ids, relevant_ids, 3)
    hit_5, rr_5 = evaluate_ranked_results(retrieved_ids, relevant_ids, 5)

    result = {
        "question": question,
        "relevant_ids": relevant_ids,
        "retrieved_ids": retrieved_ids,
        "hit_rate_at_3": hit_3,
        "reciprocal_rank_at_3": rr_3,
        "hit_rate_at_5": hit_5,
        "reciprocal_rank_at_5": rr_5,
    }

    all_results.append(result)

    print(f"\nQuestion {index}: {question}")
    print("Relevant ID:", relevant_ids)
    print("Retrieved IDs:", retrieved_ids)
    print(f"Hit@3: {hit_3} | RR@3: {rr_3:.3f}")
    print(f"Hit@5: {hit_5} | RR@5: {rr_5:.3f}")


total = len(all_results)

average_hit_3 = sum(r["hit_rate_at_3"] for r in all_results) / total
average_hit_5 = sum(r["hit_rate_at_5"] for r in all_results) / total
mrr_3 = sum(r["reciprocal_rank_at_3"] for r in all_results) / total
mrr_5 = sum(r["reciprocal_rank_at_5"] for r in all_results) / total

report = {
    "collection": "ai05_recursive_800",
    "total_questions": total,
    "metrics": {
        "hit_rate_at_3": average_hit_3,
        "hit_rate_at_5": average_hit_5,
        "mrr_at_3": mrr_3,
        "mrr_at_5": mrr_5,
    },
    "results": all_results,
}

Path("reports").mkdir(exist_ok=True)
output_path = Path("reports/activity4_hit_rate_mrr.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 55)
print("AVERAGE EVALUATION METRICS")
print(f"Hit Rate@3: {average_hit_3:.3f}")
print(f"Hit Rate@5: {average_hit_5:.3f}")
print(f"MRR@3:      {mrr_3:.3f}")
print(f"MRR@5:      {mrr_5:.3f}")
print("Report saved to:", output_path)
