
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load built-in Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Split data into training, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Define classification models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "SVM": make_pipeline(
        StandardScaler(),
        SVC()
    )
}

# Compare models using validation data
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)
    results[name] = accuracy
    print(f"{name} Validation Accuracy: {accuracy:.4f}")

# Select the best model
best_name = max(results, key=results.get)
best_model = models[best_name]

print("\nSelected Model:", best_name)

# Evaluate selected model on held-out test data
test_predictions = best_model.predict(X_test)

print("\nTest Accuracy:",
      accuracy_score(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test, test_predictions,
    target_names=wine.target_names,
    zero_division=0
))
