import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Load the same dataset
data = pd.read_csv("data/tickets_labelled.csv")

data["text"] = data["title"].fillna("") + " " + data["description"].fillna("")

X = data["text"]
y = data["priority"]

# Use the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build the same ML model
model = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), max_features=5000
            ),
        ),
        (
            "classifier",
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        ),
    ]
)

# Train the model (training time excluded)
model.fit(X_train, y_train)

# Measure prediction latency for each test ticket
latencies = []

for ticket in X_test:
    start = time.perf_counter()
    model.predict([ticket])
    end = time.perf_counter()

    latencies.append((end - start) * 1000)

print("ML PREDICTION LATENCY")
print("Tickets measured:", len(latencies))
print("Average latency (ms):", round(np.mean(latencies), 3))
print("P95 latency (ms):", round(np.percentile(latencies, 95), 3))
print("Maximum latency (ms):", round(np.max(latencies), 3))
