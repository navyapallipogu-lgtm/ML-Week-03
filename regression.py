
import csv
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------
# 1. Create a synthetic numeric dataset
# ---------------------------------------

data = [
    [1, 35],
    [2, 40],
    [3, 43],
    [4, 49],
    [5, 53],
    [6, 59],
    [7, 62],
    [8, 68],
    [9, 72],
    [10, 79],
    [11, 83],
    [12, 89],
    [13, 92],
    [14, 99],
    [15, 105]
]

X = np.array([row[0] for row in data]).reshape(-1, 1)
y = np.array([row[1] for row in data])

# Feature: Study hours
# Target: Predicted score

# ---------------------------------------
# 2. Create output folder and save CSV
# ---------------------------------------

os.makedirs("outputs", exist_ok=True)

with open("regression_data.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Study_Hours", "Score"])
    writer.writerows(data)

# ---------------------------------------
# 3. Split into development and test data
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# ---------------------------------------
# 4. Define three regression models
# ---------------------------------------

models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),

    "Linear Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "Polynomial Regression": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
}

# ---------------------------------------
# 5. Train and compare models
# ---------------------------------------

results = {}
predictions = {}

output = []

def log(message=""):
    print(message)
    output.append(str(message))

log("WEEK 03 - REGRESSION RESULTS")
log("=" * 45)

log("\nDataset Information")
log("Total records: " + str(len(X)))
log("Feature: Study Hours")
log("Target: Score")
log("Training records: " + str(len(X_train)))
log("Testing records: " + str(len(X_test)))

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "MAE": mae,
        "R2": r2
    }

    predictions[name] = y_pred

    log("\n" + name)
    log("-" * 35)
    log(f"MAE: {mae:.3f}")
    log(f"R2 Score: {r2:.3f}")

# ---------------------------------------
# 6. Select model with lowest MAE
# ---------------------------------------

best_model_name = min(
    results,
    key=lambda name: results[name]["MAE"]
)

log("\nBest model based on test MAE:")
log(best_model_name)

# ---------------------------------------
# 7. Show actual and predicted values
# ---------------------------------------

log("\nActual vs Predicted Values")

best_predictions = predictions[best_model_name]

for actual, predicted in zip(y_test, best_predictions):
    log(f"Actual: {actual:.2f}, Predicted: {predicted:.2f}")

# ---------------------------------------
# 8. Boundary and regression tests
# ---------------------------------------

log("\nBOUNDARY TESTING")
log("=" * 45)

def validate_input(values):

    if len(values) == 0:
        return "Rejected: Empty input"

    if not all(np.isfinite(v) for v in values):
        return "Rejected: Non-numeric or invalid value"

    return "Accepted: Valid numeric input"

test_cases = {
    "Empty input": [],
    "Single item": [5],
    "Zero value": [0],
    "Negative value": [-3],
    "Duplicate values": [5, 5, 8]
}

for test_name, values in test_cases.items():

    status = validate_input(values)

    log(f"{test_name}: {status}")

# Check duplicate records in dataset
duplicate_count = len(data) - len(set(tuple(row) for row in data))

log(f"Duplicate dataset records: {duplicate_count}")

# ---------------------------------------
# 9. Save actual output
# ---------------------------------------

with open("outputs/regression_output.txt", "w") as file:
    file.write("\n".join(output))

# ---------------------------------------
# 10. Create regression comparison plot
# ---------------------------------------

plt.figure(figsize=(9, 5))

plt.scatter(
    X_test.flatten(),
    y_test,
    label="Actual values"
)

for name, prediction in predictions.items():
    plt.plot(
        X_test.flatten(),
        prediction,
        marker="o",
        label=name
    )

plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Regression Model Comparison")
plt.legend()
plt.tight_layout()

plt.savefig("outputs/regression_comparison.png")
plt.close()

log("\nFiles created successfully:")
log("regression_data.csv")
log("outputs/regression_output.txt")
log("outputs/regression_comparison.png")

# Update output file with final messages
with open("outputs/regression_output.txt", "w") as file:
    file.write("\n".join(output))

log("\nRegression task completed!")
