import pandas as pd
from sklearn.linear_model import LogisticRegression


# Load dataset
data = pd.read_csv("data/student_data.csv")

# Features
X = data[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignment_score"
    ]
]

# Target
y = data["performance"]

# Create and train model
model = LogisticRegression()
model.fit(X, y)


# Take student information
print("=================================")
print("Student Performance Predictor")
print("=================================")

study_hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks: "))
assignment_score = float(input("Assignment score: "))


# Create input data
student = pd.DataFrame([
    {
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score
    }
])


# Make prediction
prediction = model.predict(student)[0]


# Display result
print("\n=================================")

if prediction == 1:
    print("Prediction: GOOD PERFORMANCE ✅")
else:
    print("Prediction: NEEDS IMPROVEMENT ⚠️")

print("=================================")
