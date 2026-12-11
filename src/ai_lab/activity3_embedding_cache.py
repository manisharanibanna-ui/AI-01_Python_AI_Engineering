import hashlib
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

# Load the local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Cache file location
CACHE_DIR = Path("reports")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_FILE = CACHE_DIR / "activity3_embedding_cache.json"


def load_cache():
    """Load previously saved embeddings."""
    if CACHE_FILE.exists():
        with open(CACHE_FILE, encoding="utf-8") as file:
            return json.load(file)
    return {}


def save_cache(cache):
    """Save embeddings to disk."""
    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=4)


def embed(texts, batch_size=4):
    """Generate embeddings in batches and cache them by text hash."""
    cache = load_cache()
    results = []
    missing_texts = []
    missing_hashes = []

    for text in texts:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        if text_hash in cache:
            results.append(cache[text_hash])
        else:
            results.append(None)
            missing_texts.append(text)
            missing_hashes.append(text_hash)

    # Generate embeddings only for uncached texts
    if missing_texts:
        new_embeddings = model.encode(
            missing_texts, batch_size=batch_size, convert_to_numpy=True
        )

        for text_hash, vector in zip(missing_hashes, new_embeddings):
            cache[text_hash] = vector.tolist()

        save_cache(cache)

    # Return embeddings in the original input order
    for index, text in enumerate(texts):
        if results[index] is None:
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            results[index] = cache[text_hash]

    return results


if __name__ == "__main__":
    sentences = [
        "A customer requested a refund.",
        "The employee submitted a reimbursement claim.",
        "The company returned the payment.",
        "Python is a programming language.",
        "Machine learning identifies patterns in data.",
        "The weather is sunny today.",
        "The customer received their money back.",
        "Employees can claim business expenses.",
        "Artificial intelligence helps solve problems.",
        "The software processes customer requests.",
    ]

    print("Generating embeddings...")
    embeddings = embed(sentences, batch_size=4)

    print("\nACTIVITY 3 RESULTS")
    print("------------------")
    print("Number of sentences:", len(sentences))
    print("Embedding dimension:", len(embeddings[0]))
    print("Number of embeddings:", len(embeddings))
    print("Cache file:", CACHE_FILE)

    print("\nFirst embedding (first 5 values):")
    print(embeddings[0][:5])

    print("\nRunning the same texts again to test cache...")
    cached_embeddings = embed(sentences, batch_size=4)

    print("Cached embeddings reused successfully.")
    print("ACTIVITY 3 COMPLETED")
