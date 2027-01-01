import streamlit as st
import pickle
import pandas as pd
from pathlib import Path

# Load trained model
model_path = Path(__file__).resolve().parent.parent / "model.sav"

with open(model_path, "rb") as file:
    model = pickle.load(file)

# Page title
st.title("Heart Disease Prediction")

st.write("Enter the following details to get a model prediction.")


# Name input
name = st.text_input("Enter your full name")

st.subheader("Enter Input Details")

# Input fields


age = st.number_input("Age", min_value=1, max_value=120, value=52)

sex = st.selectbox(
    "Sex [0 - Female, 1 - Male]",
    [0, 1]
)

cp = st.selectbox(
    "Chest Pain [0 - Typical Angina, 1 - Atypical Angina, 2 - Non-Anginal Pain, 3 - Asymptomatic]",
    [0, 1, 2, 3]
)


st.caption(
    "Typical angina - Usually associated with reduced blood supply to the heart. "
    "Atypical angina - Chest discomfort that does not follow all typical features. "
    "Non-anginal pain - Chest pain without typical angina characteristics. "
    "Asymptomatic - No noticeable symptoms."
)

trestbps = st.number_input(
    "Resting Blood Pressure [Below 120 - Normal, 120–129 - Elevated, 130 or above - High mmHg]",
    min_value=0,
    value=125
)

chol = st.number_input(
    "Cholesterol [Below 200 - Desirable, 200–239 - Borderline High, 240 or above - High mg/dL]",
    min_value=0,
    value=212
)

fbs = st.selectbox(
    "Fasting Blood Sugar [0 - 120 mg/dL or below, 1 - Above 120 mg/dL]",
    [0, 1]
)

restecg = st.selectbox(
    "Resting ECG [0 - Normal, 1 - ST-T Wave Abnormality, 2 - Left Ventricular Hypertrophy]",
    [0, 1, 2]
)

st.caption(
    "ECG (Electrocardiogram) records the electrical activity of the heart. "
    "ST-T Wave Abnormality - An unusual pattern in the ECG. "
    "Left Ventricular Hypertrophy - Thickening of the heart's left lower chamber."
)

thalach = st.number_input(
    "Maximum Heart Rate [Measured in beats per minute]",
    min_value=0,
    value=168
)

exang = st.selectbox(
    "Exercise-Induced Angina [0 - No, 1 - Yes]",
    [0, 1]
)

st.caption(
    "Angina - Chest discomfort associated with reduced blood supply to the heart muscle. "
    "Exercise-induced angina means chest discomfort occurring during physical activity."
)

oldpeak = st.number_input(
    "Oldpeak [ST Depression During Exercise Compared to Rest]",
    min_value=0.0,
    value=1.0,
    step=0.1
)

st.caption(
    "Oldpeak - Measures ST-segment depression during exercise compared with rest. "
    "It is recorded as a numerical value."
)

slope = st.selectbox(
    "Slope [0 - Upsloping, 1 - Flat, 2 - Downsloping]",
    [0, 1, 2]
)

st.caption("Slope - Upsloping means the ST segment rises. Flat means it remains level. Downsloping means it slopes downward.")

ca = st.selectbox(
    "Major Vessels (ca) [0–4 - Number of Major Blood Vessels]",
    [0, 1, 2, 3, 4]
)

st.caption(
    "Major Vessels - Refers to major blood vessels supplying the heart muscle "
    "that are assessed during the relevant imaging test. "
    "The value represents the number of vessels recorded in the dataset."
)

thal = st.selectbox(
    "Thal [0 - Unknown, 1 - Normal, 2 - Fixed Defect, 3 - Reversible Defect]",
    [0, 1, 2, 3]
)

st.caption("Thal - Fixed defect means an imaging finding that remains present during testing. Reversible defect means a finding that appears during stress but improves at rest.")



# Prediction button

if st.button("Predict"):

    if name.strip() == "":
        st.warning("Please enter your name first.")

    else:

        input_data = pd.DataFrame(
            [[age, sex, cp, trestbps, chol, fbs,
              restecg, thalach, exang, oldpeak,
              slope, ca, thal]],
            columns=model.feature_names_in_
        )

        prediction = model.predict(input_data)

        st.subheader("Prediction Result")

        st.write("Predicted target:", int(prediction[0]))

        if prediction[0] == 1:
            st.error(
                f"{name}, the model predicts that you may have heart disease"
            )

        else:
            st.success(
                f"{name}, the model predicts that you may not have heart disease"
            )

        st.caption(
            "This is an educational machine-learning prediction, "
            "not a medical diagnosis."
        )
