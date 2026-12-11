import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Store accuracy values
depths = range(1, 16)
train_scores = []
test_scores = []

# Train models with different depths
for depth in depths:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)

    model.fit(X_train, y_train)

    train_scores.append(model.score(X_train, y_train))
    test_scores.append(model.score(X_test, y_test))

# Plot accuracy graph
plt.plot(depths, train_scores, marker="o", label="Training Accuracy")

plt.plot(depths, test_scores, marker="o", label="Testing Accuracy")

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy")

plt.xticks(list(depths))
plt.legend()
plt.grid()
plt.show()

# Print results
for depth, train, test in zip(depths, train_scores, test_scores):
    print(f"Depth: {depth}, Train Accuracy: {train:.4f}, Test Accuracy: {test:.4f}")
