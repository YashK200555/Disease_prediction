
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Training.csv")

print("Dataset Shape:", df.shape)

# Check all column names
print("\nColumn Names:")
print(df.columns.tolist())

# Check missing values column-wise
print("\nMissing Values Per Column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Check completely empty columns
print("\nCompletely Empty Columns:")
print(df.columns[df.isnull().all()].tolist())

# Check duplicate rows
print("\nTotal Duplicate Rows:")
print(df.duplicated().sum())

# Check unique records
print("\nUnique Records:")
print(len(df.drop_duplicates()))

# Disease distribution
print("\nDisease Distribution:")
print(df["prognosis"].value_counts())

# Check unique symptom combinations
X = df.drop(columns=["prognosis"])
print("\nUnique Symptom Combinations:")
print(len(X.drop_duplicates()))

print("\nNumber of Diseases:")
print(df["prognosis"].nunique())

print("\nNumber of Symptoms:")
print(len(X.columns))
