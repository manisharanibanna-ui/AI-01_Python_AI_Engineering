from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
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

# Define parameter grid
params = {"model__C": [0.01, 0.1, 1, 10, 100]}

# GridSearchCV with multiple scoring metrics
grid = GridSearchCV(
    pipeline, params, cv=5, scoring=["precision", "recall", "f1"], refit="recall"
)

# Train model
grid.fit(X_train, y_train)

# Predict test data
predictions = grid.predict(X_test)

# Display results
print("Best Parameters:", grid.best_params_)
print("Best CV Recall:", grid.best_score_)

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=data.target_names))

print("\nAll Grid Search Results:")
for i, c_value in enumerate(grid.cv_results_["param_model__C"]):
    print(
        f"C={c_value}: "
        f"Precision={grid.cv_results_['mean_test_precision'][i]:.4f}, "
        f"Recall={grid.cv_results_['mean_test_recall'][i]:.4f}, "
        f"F1={grid.cv_results_['mean_test_f1'][i]:.4f}"
    )
