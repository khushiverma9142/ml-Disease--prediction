import streamlit as st
import pickle
import numpy as np

# ==========================================
# Load Models
# ==========================================

diabetes_model = pickle.load(open('Diabetes_model.sav', 'rb'))
heart_model = pickle.load(open('heart_disease_model.sav', 'rb'))
breast_cancer_model = pickle.load(open('Breast_Cancer_model.sav', 'rb'))

# ==========================================
# Sidebar Navigation
# ==========================================

st.sidebar.title("Multiple Disease Prediction System")

selected = st.sidebar.radio(
    "Select Prediction Model",
    (
        "Diabetes Prediction",
        "Heart Disease Prediction",
        "Breast Cancer Prediction"
    )
)

# ==========================================
# Diabetes Prediction
# ==========================================

if selected == "Diabetes Prediction":

    st.title("Diabetes Prediction using ML")

    pregnancies = st.number_input("Number of Pregnancies", min_value=0)
    glucose = st.number_input("Glucose Level", min_value=0)
    blood_pressure = st.number_input("Blood Pressure Value", min_value=0)
    skin_thickness = st.number_input("Skin Thickness Value", min_value=0)
    insulin = st.number_input("Insulin Level", min_value=0)
    bmi = st.number_input("BMI Value", min_value=0.0)
    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function Value",
        min_value=0.0
    )
    age = st.number_input("Age of the Person", min_value=1)

    if st.button("Diabetes Test Result"):

        input_data = np.array([
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]).reshape(1, -1)

        prediction = diabetes_model.predict(input_data)

        if prediction[0] == 1:
            st.error("The person is diabetic")
        else:
            st.success("The person is not diabetic")

# ==========================================
# Heart Disease Prediction
# ==========================================

elif selected == "Heart Disease Prediction":

    st.title("Heart Disease Prediction using ML")

    age = st.number_input("Age", min_value=1, key="heart_age")
    sex = st.number_input("Sex (1 = Male, 0 = Female)")
    cp = st.number_input("Chest Pain Type")
    trestbps = st.number_input("Resting Blood Pressure")
    chol = st.number_input("Serum Cholesterol in mg/dl")
    fbs = st.number_input("Fasting Blood Sugar > 120 mg/dl")
    restecg = st.number_input("Resting ECG Results")
    thalach = st.number_input("Maximum Heart Rate Achieved")
    exang = st.number_input("Exercise Induced Angina")
    oldpeak = st.number_input("ST Depression", min_value=0.0)
    slope = st.number_input("Slope of Peak Exercise ST Segment")
    ca = st.number_input("Major Vessels Colored by Fluoroscopy")
    thal = st.number_input("Thalassemia")

    if st.button("Heart Disease Test Result"):

        input_data = np.array([
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]).reshape(1, -1)

        prediction = heart_model.predict(input_data)

        if prediction[0] == 1:
            st.error("The person has heart disease")
        else:
            st.success("The person does not have heart disease")

# ==========================================
# Breast Cancer Prediction
# ==========================================

elif selected == "Breast Cancer Prediction":

    st.title("Breast Cancer Prediction using ML")

    radius_mean = st.number_input("Radius Mean")
    texture_mean = st.number_input("Texture Mean")
    perimeter_mean = st.number_input("Perimeter Mean")
    area_mean = st.number_input("Area Mean")
    smoothness_mean = st.number_input("Smoothness Mean")
    compactness_mean = st.number_input("Compactness Mean")
    concavity_mean = st.number_input("Concavity Mean")
    concave_points_mean = st.number_input("Concave Points Mean")
    symmetry_mean = st.number_input("Symmetry Mean")
    fractal_dimension_mean = st.number_input("Fractal Dimension Mean")

    if st.button("Breast Cancer Test Result"):

        input_data = np.array([
            radius_mean,
            texture_mean,
            perimeter_mean,
            area_mean,
            smoothness_mean,
            compactness_mean,
            concavity_mean,
            concave_points_mean,
            symmetry_mean,
            fractal_dimension_mean
        ]).reshape(1, -1)

        prediction = breast_cancer_model.predict(input_data)

        if prediction[0] == 1:
            st.error("Breast Cancer Detected")
        else:
            st.success("No Breast Cancer Detected")