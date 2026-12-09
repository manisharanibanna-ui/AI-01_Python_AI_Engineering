import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# Create a reproducible noisy dataset.
rng = np.random.default_rng(42)
X = np.linspace(0, 10, 80).reshape(-1, 1)
y = 3 * X.ravel() + 5 + rng.normal(0, 4, size=80)

# Split the data into training and testing sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
)

# Create the two models.
linear_model = LinearRegression()
tree_model = DecisionTreeRegressor(random_state=42)

# Train the models using only the training data.
linear_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)

# Make predictions for both the training and testing data.
linear_train_predictions = linear_model.predict(X_train)
linear_test_predictions = linear_model.predict(X_test)

tree_train_predictions = tree_model.predict(X_train)
tree_test_predictions = tree_model.predict(X_test)

# Calculate and print the mean squared errors.
linear_train_mse = mean_squared_error(y_train, linear_train_predictions)
linear_test_mse = mean_squared_error(y_test, linear_test_predictions)

tree_train_mse = mean_squared_error(y_train, tree_train_predictions)
tree_test_mse = mean_squared_error(y_test, tree_test_predictions)

print("Linear Regression:")
print(f"  Training MSE: {linear_train_mse:.4f}")
print(f"  Testing MSE:  {linear_test_mse:.4f}")

print("\nDeep Decision Tree:")
print(f"  Training MSE: {tree_train_mse:.4f}")
print(f"  Testing MSE:  {tree_test_mse:.4f}")

print(
    "\nInterpretation: A much lower training MSE than testing MSE suggests overfitting."
)
