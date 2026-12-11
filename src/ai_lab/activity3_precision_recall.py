import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Load the existing ChromaDB collection
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_collection("ai05_recursive_800")

# Load the same embedding model used in previous activities
model = SentenceTransformer("all-MiniLM-L6-v2")

# Five test questions and their known relevant chunk IDs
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
]

K = 5
evaluation_results = []

print("RETRIEVAL EVALUATION: PRECISION@5 AND RECALL@5")
print("=" * 55)
print("Documents in collection:", collection.count())

for index, test in enumerate(test_cases, start=1):
    question = test["question"]
    relevant_ids = set(test["relevant_ids"])

    # Convert the question into an embedding
    query_embedding = model.encode(question).tolist()

    # Retrieve the top 5 chunks
    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=K,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_ids = search_results["ids"][0]
    retrieved_relevant = set(retrieved_ids) & relevant_ids

    # Calculate Precision@5 and Recall@5
    precision_at_5 = len(retrieved_relevant) / K
    recall_at_5 = len(retrieved_relevant) / len(relevant_ids)

    result = {
        "question": question,
        "relevant_ids": list(relevant_ids),
        "retrieved_ids": retrieved_ids,
        "relevant_retrieved": list(retrieved_relevant),
        "precision_at_5": precision_at_5,
        "recall_at_5": recall_at_5,
    }

    evaluation_results.append(result)

    print(f"\nQuestion {index}: {question}")
    print("Relevant chunk ID:", list(relevant_ids))
    print("Retrieved top 5 IDs:", retrieved_ids)
    print("Relevant chunks found:", len(retrieved_relevant))
    print(f"Precision@5: {precision_at_5:.2f}")
    print(f"Recall@5:    {recall_at_5:.2f}")

# Calculate average scores
average_precision = sum(item["precision_at_5"] for item in evaluation_results) / len(
    evaluation_results
)

average_recall = sum(item["recall_at_5"] for item in evaluation_results) / len(
    evaluation_results
)

report = {
    "collection": "ai05_recursive_800",
    "k": K,
    "total_questions": len(test_cases),
    "average_precision_at_5": average_precision,
    "average_recall_at_5": average_recall,
    "results": evaluation_results,
}

# Save evaluation report
Path("reports").mkdir(exist_ok=True)
output_path = Path("reports/activity3_precision_recall.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 55)
print("AVERAGE EVALUATION RESULTS")
print(f"Average Precision@5: {average_precision:.2f}")
print(f"Average Recall@5:    {average_recall:.2f}")
print("Report saved to:", output_path)
