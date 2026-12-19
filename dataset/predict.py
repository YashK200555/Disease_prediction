
import pandas as pd
import joblib

# Load trained model
model = joblib.load("best_model.pkl")

# Load original dataset to get symptom names
df = pd.read_csv("dataset/Training.csv")
df = df.dropna(axis=1, how="all")

# Get symptom columns
symptom_columns = [
    column for column in df.columns
    if column != "prognosis"
]

# Get disease names in the same encoded order
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
encoder.fit(df["prognosis"])

print("\n========== DISEASE PREDICTION SYSTEM ==========")

print("\nAvailable Symptoms:")

for index, symptom in enumerate(symptom_columns, start=1):
    print(index, ".", symptom)

# Ask user for symptoms
user_input = input(
    "\nEnter symptom names separated by commas: "
)

selected_symptoms = [
    symptom.strip().lower()
    for symptom in user_input.split(",")
]

# Create input data
input_data = pd.DataFrame(
    0,
    index=[0],
    columns=symptom_columns
)

# Mark selected symptoms
for symptom in selected_symptoms:

    if symptom in input_data.columns:
        input_data.loc[0, symptom] = 1
    else:
        print("Unknown symptom:", symptom)

# Predict disease
prediction = model.predict(input_data)

# Convert numerical prediction into disease name
predicted_disease = encoder.inverse_transform(prediction)

print("\n===================================")
print("Predicted Disease:", predicted_disease[0])
print("===================================")

print("\nNote: This is an educational ML prediction only.")
print("It is not a medical diagnosis. Consult a qualified doctor.")
