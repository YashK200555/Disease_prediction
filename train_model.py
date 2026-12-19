
import pandas as pd
import joblib

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"

# Load processed data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv")["target"]
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["target"]

# Load original dataset for disease names
df = pd.read_csv(DATA_DIR / "Training.csv")
df = df.dropna(axis=1, how="all")
df.columns = df.columns.str.strip()

# Fit encoder using all disease labels
encoder = LabelEncoder()
encoder.fit(df["prognosis"].astype(str))

# Check feature consistency
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match.")

# Define models
models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "Naive Bayes": MultinomialNB()
}

results = {}
trained_models = {}

# Train and evaluate
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy
    trained_models[name] = model

    print("Accuracy:", round(accuracy * 100, 2), "%")

# Compare models
print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

# Select best model
best_name = max(results, key=results.get)
best_model = trained_models[best_name]

print("\nBest Model:", best_name)
print("Best Accuracy:", round(results[best_name] * 100, 2), "%")

# Classification report
predictions = best_model.predict(X_test)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=range(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

# Save complete model bundle
model_bundle = {
    "model": best_model,
    "encoder": encoder,
    "symptoms": list(X_train.columns),
    "model_name": best_name,
    "accuracy": results[best_name]
}

joblib.dump(
    model_bundle,
    BASE_DIR / "model_bundle.pkl"
)

print("\nModel bundle saved successfully!")