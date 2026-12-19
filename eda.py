
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Training.csv"

df = pd.read_csv(DATA_PATH)

df = df.dropna(axis=1, how="all")
df = df.drop_duplicates().reset_index(drop=True)

# Create plots folder
PLOT_DIR = BASE_DIR / "plots"
PLOT_DIR.mkdir(exist_ok=True)

print("Dataset Shape:", df.shape)

# 1. Disease distribution
disease_count = df["prognosis"].value_counts()

plt.figure(figsize=(16, 7))
plt.bar(disease_count.index, disease_count.values)
plt.title("Unique Patterns Per Disease")
plt.xlabel("Disease")
plt.ylabel("Number of Patterns")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig(PLOT_DIR / "disease_distribution.png")
plt.close()

# 2. Top 15 symptoms
symptom_data = df.drop(columns=["prognosis"])
symptom_frequency = symptom_data.sum().sort_values(ascending=False)
top_symptoms = symptom_frequency.head(15)

plt.figure(figsize=(12, 7))
plt.barh(top_symptoms.index, top_symptoms.values)
plt.title("Top 15 Symptoms")
plt.xlabel("Frequency")
plt.ylabel("Symptoms")
plt.tight_layout()

plt.savefig(PLOT_DIR / "top_symptoms.png")
plt.close()

# 3. Symptom correlation
correlation = symptom_data.corr()

plt.figure(figsize=(14, 10))
plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")
plt.title("Symptom Correlation Heatmap")
plt.tight_layout()

plt.savefig(PLOT_DIR / "symptom_correlation.png")
plt.close()

# Results
print("\nTotal Diseases:", df["prognosis"].nunique())
print("Total Symptoms:", len(symptom_data.columns))
print("Unique Records:", len(df))

print("\nPlots saved in the plots folder.")
print("EDA Completed Successfully!")
