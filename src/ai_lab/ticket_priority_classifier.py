import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Load dataset
data = pd.read_csv("data/tickets_labelled.csv")

# Combine title and description
data["text"] = data["title"].fillna("") + " " + data["description"].fillna("")

X = data["text"]
y = data["priority"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Build ML pipeline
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

# Train and predict
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Evaluation
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(
    confusion_matrix(y_test, predictions, labels=["Critical", "High", "Medium", "Low"])
)

# Error Analysis
error_analysis = data.loc[X_test.index, ["ticket_id", "title", "description"]].copy()

error_analysis["actual_priority"] = y_test
error_analysis["predicted_priority"] = predictions

# Keep only incorrectly classified tickets
error_analysis = error_analysis[
    error_analysis["actual_priority"] != error_analysis["predicted_priority"]
]

print("\nERROR ANALYSIS:")
print("Total Misclassified Tickets:", len(error_analysis))

print("\nMISCLASSIFIED TICKETS (maximum 20):")
print(error_analysis.head(20).to_string(index=False))


# Save trained model
joblib.dump(model, "ticket_priority_model.joblib")

print("\nMODEL SAVED SUCCESSFULLY!")
