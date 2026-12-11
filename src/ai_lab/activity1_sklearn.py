from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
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

# Create pipeline
pipeline = Pipeline(
    [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]
)

# Define hyperparameters
params = {"model__C": [0.01, 0.1, 1, 10, 100]}

# Grid Search with Cross Validation
grid = GridSearchCV(pipeline, params, cv=5, scoring="recall")

# Train model
grid.fit(X_train, y_train)

# Predictions
predictions = grid.predict(X_test)

# Results
print("Best Parameters:", grid.best_params_)
print("Best CV Recall:", grid.best_score_)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=data.target_names))
