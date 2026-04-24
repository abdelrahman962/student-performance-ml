import streamlit as st
import joblib
import numpy as np

# -------------------------------
# 1. Load models
# -------------------------------
reg_model = joblib.load("models/reg_model.pkl")
clf_model = joblib.load("models/clf_model.pkl")

# -------------------------------
# 2. Title
# -------------------------------
st.title("🎓 Student Performance Predictor")

st.write("Enter student details to predict final grade and pass/fail status.")

# -------------------------------
# 3. Inputs
# -------------------------------

st.header("📊 Academic Info")
G1 = st.number_input("First Period Grade (G1)", min_value=0, max_value=20, value=10)
G2 = st.number_input("Second Period Grade (G2)", min_value=0, max_value=20, value=10)

st.header("📚 Study & Behavior")
studytime = st.selectbox("Study Time", [1, 2, 3, 4])
absences = st.number_input("Absences", min_value=0, max_value=30, value=0)
failures = st.number_input("Past Failures", min_value=0, max_value=3, value=0)

st.header("🏠 Environment")
famsup = st.selectbox("Family Support", ["yes", "no"])
internet = st.selectbox("Internet Access", ["yes", "no"])

# -------------------------------
# 4. Convert inputs
# -------------------------------
famsup = 1 if famsup == "yes" else 0
internet = 1 if internet == "yes" else 0

# Order MUST match training
input_data = np.array([[G1, G2, studytime, absences, failures, famsup, internet]])

# -------------------------------
# 5. Prediction
# -------------------------------
if st.button("Predict"):

    # Regression
    grade_pred = reg_model.predict(input_data)[0]

    # Classification
    pass_pred = clf_model.predict(input_data)[0]

    # -------------------------------
    # 6. Display results
    # -------------------------------
    st.subheader("📈 Results")

    st.write(f"Predicted Final Grade: {round(grade_pred, 2)}")

    if pass_pred == 1:
        st.success("Status: Pass ✅")
    else:
        st.error("Status: Fail ❌")