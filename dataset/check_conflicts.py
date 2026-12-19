
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Training.csv")

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Separate symptoms and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Find repeated symptom combinations
data = df.groupby(list(X.columns), dropna=False)["prognosis"].agg(
    ["count", "nunique", "unique"]
).reset_index()

# Find symptom combinations associated with multiple labels
conflicts = data[data["nunique"] > 1]

print("Total unique symptom combinations:", len(data))

print("\nConflicting symptom combinations:")
print(len(conflicts))

print("\nConflict details:")
print(conflicts[["count", "nunique", "unique"]].to_string(index=False))

# Count unique symptom combinations per disease
unique_data = df.drop_duplicates()

print("\nUnique patterns per disease:")
print(unique_data["prognosis"].value_counts().sort_index())
