
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Training.csv")

print("Original Shape:", df.shape)

# 1. Remove completely empty columns
df = df.dropna(axis=1, how="all")

# 2. Clean column names
df.columns = df.columns.str.strip()

# 3. Check duplicate columns
print("\nChecking duplicate columns:")

duplicate_columns = df.columns[df.columns.duplicated()].tolist()
print(duplicate_columns)

# 4. Check suspicious duplicate symptom columns
if "fluid_overload" in df.columns and "fluid_overload.1" in df.columns:

    print(
        "\nAre fluid_overload columns identical?",
        df["fluid_overload"].equals(df["fluid_overload.1"])
    )

# 5. Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# 6. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 7. Check unique records
print("\nUnique Records:")
print(len(df.drop_duplicates()))

# 8. Check unique records per disease
unique_data = df.drop_duplicates()

print("\nUnique Records Per Disease:")
print(unique_data["prognosis"].value_counts().sort_index())

print("\nCleaned Dataset Shape:", df.shape)
