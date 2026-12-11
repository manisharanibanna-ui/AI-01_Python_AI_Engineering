from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Logistic Regression pipeline
logistic_model = Pipeline(
    [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]
)

# Random Forest model
random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Perform 5-fold cross-validation
logistic_scores = cross_val_score(logistic_model, X, y, cv=5, scoring="accuracy")

random_forest_scores = cross_val_score(
    random_forest_model, X, y, cv=5, scoring="accuracy"
)

# Display results
print("LOGISTIC REGRESSION")
print("Fold Scores:", logistic_scores)
print("Mean Accuracy:", logistic_scores.mean())
print("Standard Deviation:", logistic_scores.std())

print("\nRANDOM FOREST")
print("Fold Scores:", random_forest_scores)
print("Mean Accuracy:", random_forest_scores.mean())
print("Standard Deviation:", random_forest_scores.std())
