
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Training.csv"
OUTPUT_DIR = BASE_DIR / "dataset"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Remove duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# Clean column names
df.columns = df.columns.str.strip()

# Check missing values
if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values.")

# Separate features and target
if "prognosis" not in df.columns:
    raise ValueError("Target column 'prognosis' not found.")

X = df.drop(columns=["prognosis"]).astype(int)
y = df["prognosis"].astype(str)

# Encode disease names
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Save processed data
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

pd.Series(y_train, name="target").to_csv(
    OUTPUT_DIR / "y_train.csv", index=False
)

pd.Series(y_test, name="target").to_csv(
    OUTPUT_DIR / "y_test.csv", index=False
)

print("\nPreprocessing Completed Successfully!")
print("Unique Records:", len(df))
print("Total Symptoms:", X.shape[1])
print("Total Diseases:", len(encoder.classes_))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nDisease Classes:")
for disease in encoder.classes_:
    print(disease)

print("\nProcessed files saved successfully!")      