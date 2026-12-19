
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_bundle.pkl"

# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Please run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


try:
    bundle = load_model()

    model = bundle["model"]
    encoder = bundle["encoder"]
    symptoms = bundle["symptoms"]
    model_name = bundle["model_name"]
    accuracy = bundle["accuracy"]

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# --------------------------------
# SESSION STATE
# --------------------------------

if "selected_symptoms" not in st.session_state:
    st.session_state.selected_symptoms = []


# --------------------------------
# APPLICATION DESIGN
# --------------------------------

st.title("🩺 Disease Prediction System")

st.write(
    "Select your symptoms and use our machine learning "
    "model to generate an educational prediction."
)

st.divider()

st.subheader("Select Your Symptoms")

# Dropdown
selected_symptom = st.selectbox(
    "Search or select a symptom:",
    options=symptoms,
    index=None,
    placeholder="Choose a symptom..."
)

# Add button
if st.button("➕ Add Symptom", use_container_width=True):

    if selected_symptom is None:

        st.warning("Please select a symptom.")

    elif selected_symptom in st.session_state.selected_symptoms:

        st.warning("This symptom is already selected.")

    else:

        st.session_state.selected_symptoms.append(
            selected_symptom
        )

        st.rerun()


# --------------------------------
# DISPLAY SELECTED SYMPTOMS
# --------------------------------

st.divider()

st.subheader("Your Selected Symptoms")

if st.session_state.selected_symptoms:

    for index, symptom in enumerate(
        st.session_state.selected_symptoms
    ):

        col1, col2 = st.columns([5, 1])

        col1.write(f"• {symptom}")

        if col2.button(
            "Remove",
            key=f"remove_{index}"
        ):

            st.session_state.selected_symptoms.pop(index)
            st.rerun()

    st.info(
        f"Total selected symptoms: "
        f"{len(st.session_state.selected_symptoms)}"
    )

else:

    st.info("No symptoms selected yet.")


# --------------------------------
# PREDICTION
# --------------------------------

st.divider()

if st.button(
    "🔍 Predict Disease",
    type="primary",
    use_container_width=True
):

    if not st.session_state.selected_symptoms:

        st.warning("Please select at least one symptom.")

    else:

        # Create input with exact training columns
        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=symptoms
        )

        # Set selected symptoms to 1
        for symptom in st.session_state.selected_symptoms:

            input_data.loc[0, symptom] = 1

        # Make prediction
        prediction = model.predict(input_data)

        # Convert encoded number to disease name
        disease = encoder.inverse_transform(
            prediction.astype(int)
        )[0]

        # Display result
        st.success("Prediction completed!")

        st.subheader("Predicted Disease")

        st.markdown(f"## 🩺 {disease}")

        st.caption(
            f"Model used: {model_name} | "
            f"Validation accuracy: {accuracy * 100:.2f}%"
        )

        st.warning(
            "This is an educational machine learning result, "
            "not a medical diagnosis. The model has not been "
            "clinically validated. Consult a qualified "
            "healthcare professional for medical advice."
        )


# --------------------------------
# CLEAR SYMPTOMS
# --------------------------------

st.divider()

if st.button(
    "🗑️ Clear All Symptoms",
    use_container_width=True
):

    st.session_state.selected_symptoms = []
    st.rerun()


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Disease Prediction System | Machine Learning Project"
)