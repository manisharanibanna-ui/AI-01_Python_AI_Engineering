from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
DB_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Load local embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create persistent ChromaDB client
client = chromadb.PersistentClient(path=str(DB_DIR))

# Create or access collection
collection = client.get_or_create_collection(name="company_policies")

# Read Markdown files
documents = []
metadatas = []
ids = []

for file_path in sorted(POLICY_DIR.glob("*.md")):
    content = file_path.read_text(encoding="utf-8-sig")

    lines = content.strip().splitlines()
    section = lines[0].replace("#", "").replace("\ufeff", "").strip()
    document_text = "\n".join(lines[1:]).strip()

    documents.append(document_text)

    metadatas.append({"source": file_path.name, "section": section})

    ids.append(file_path.stem)

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(documents).tolist()

# Insert or update documents in ChromaDB
collection.upsert(
    ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
)

print("\nCHROMADB INGESTION RESULTS")
print("--------------------------")
print("Documents loaded:", len(documents))
print("Collection name:", collection.name)
print("Stored document count:", collection.count())
print("Embedding dimension:", len(embeddings[0]))
print("Database location:", DB_DIR)

# Run three similarity queries with metadata filters
queries = [
    {
        "query": "How many sick leave days do employees receive?",
        "filter": {"section": "Leave Policy"},
    },
    {
        "query": "How can an employee report a security incident?",
        "filter": {"section": "Incident Reporting"},
    },
    {
        "query": "What are the rules for claiming business expenses?",
        "filter": {"section": "Reimbursement Policy"},
    },
]

print("\nSIMILARITY SEARCH RESULTS")
print("-------------------------")

for item in queries:
    query_embedding = model.encode([item["query"]])[0].tolist()

    results = collection.query(
        query_embeddings=[query_embedding], n_results=3, where=item["filter"]
    )

    print("\nQuery:", item["query"])
    print("Metadata filter:", item["filter"])

    for document_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print("\nID:", document_id)
        print("Section:", metadata["section"])
        print("Source:", metadata["source"])
        print("Distance:", round(distance, 4))
        print("Content:", document)

print("\nACTIVITY 1 COMPLETED")
