from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Sample sentences
sentences = [
    "I love machine learning.",
    "Artificial intelligence is fascinating.",
    "Python is a programming language.",
    "I enjoy coding in Python.",
    "The weather is sunny today.",
    "It is a beautiful sunny day.",
    "I want to learn data science.",
    "Data science uses statistics and programming.",
    "The cat is sleeping on the sofa.",
    "A dog is playing in the garden.",
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(sentences)

print("Embedding dimension:", embeddings.shape[1])

# Calculate cosine similarity
similarity_matrix = cosine_similarity(embeddings)

print("\nCOSINE SIMILARITY MATRIX:")
print(np.round(similarity_matrix, 3))

# Find closest pair
np.fill_diagonal(similarity_matrix, -1)

i, j = np.unravel_index(np.argmax(similarity_matrix), similarity_matrix.shape)

print("\nCLOSEST SENTENCE PAIR:")
print("Sentence 1:", sentences[i])
print("Sentence 2:", sentences[j])
print("Similarity:", round(similarity_matrix[i][j], 4))

# Save similarity matrix
Path("reports").mkdir(exist_ok=True)

np.savetxt(
    "reports/activity1_similarity_matrix.csv",
    similarity_matrix,
    delimiter=",",
    fmt="%.4f",
)

print("\nSimilarity matrix saved successfully.")
