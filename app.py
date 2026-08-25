import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("data/student_data.csv")

X = data[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignment_score"
    ]
]

y = data["performance"]

model = LogisticRegression()
model.fit(X, y)

st.title("🎓 Student Performance Predictor")

st.write("Enter student details to predict academic performance.")

study_hours = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

previous_marks = st.number_input(
    "Previous Marks",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

assignment_score = st.number_input(
    "Assignment Score",
    min_value=0.0,
    max_value=100.0,
    value=65.0
)

if st.button("Predict Performance"):

    student = pd.DataFrame([
        {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score
        }
    ])

    prediction = model.predict(student)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("GOOD PERFORMANCE ✅")
    else:
        st.warning("NEEDS IMPROVEMENT ⚠️")
