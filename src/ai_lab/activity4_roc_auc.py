import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model pipeline
model = Pipeline(
    [("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=5000))]
)

# Train model
model.fit(X_train, y_train)

# Predict probabilities
y_scores = model.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores)

valid_indices = [i for i, recall in enumerate(recalls[:-1]) if recall >= 0.90]

if valid_indices:
    best_index = valid_indices[-1]
    best_threshold = thresholds[best_index]

    print("\nSelected Threshold:", best_threshold)
    print("Precision:", precisions[best_index])
    print("Recall:", recalls[best_index])
else:
    print("\nNo threshold achieves 90% recall.")

# Calculate ROC-AUC
auc = roc_auc_score(y_test, y_scores)
print("ROC-AUC Score:", auc)

# Plot ROC curve
RocCurveDisplay.from_predictions(y_test, y_scores)
plt.title("ROC Curve")
plt.grid()
plt.show()

# Plot Precision-Recall curve
PrecisionRecallDisplay.from_predictions(y_test, y_scores)
plt.title("Precision-Recall Curve")
plt.grid()
plt.show()

# Classification report
predictions = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=data.target_names))
