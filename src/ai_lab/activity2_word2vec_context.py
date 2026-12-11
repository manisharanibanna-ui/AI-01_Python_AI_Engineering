from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the existing embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sentences containing related words
sentences = [
    "The company issued a refund to the customer.",
    "The company provided reimbursement to the employee.",
    "The customer received money back after returning the product.",
    "The employee received payment for business expenses.",
    "The weather is sunny today.",
    "Python is used for programming.",
]

# Generate sentence embeddings
embeddings = model.encode(sentences)

# Calculate cosine similarity
similarity_matrix = cosine_similarity(embeddings)

print("EMBEDDING DIMENSION:", embeddings.shape[1])

print("\nSIMILARITY RESULTS:")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(f"Sentence {i + 1} vs Sentence {j + 1}: {similarity_matrix[i][j]:.4f}")

# Compare related refund and reimbursement sentences
print("\nREFUND vs REIMBURSEMENT:")
print("Similarity:", round(similarity_matrix[0][1], 4))

print("\nACTIVITY 2 COMPLETED")
