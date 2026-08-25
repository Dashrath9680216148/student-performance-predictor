import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# 1. Load the dataset
data = pd.read_csv("data/student_data.csv")

# 2. Select input features
X = data[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignment_score"
    ]
]

# 3. Select target
y = data["performance"]

# 4. Split data into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create the Machine Learning model
model = LogisticRegression()

# 6. Train the model
model.fit(X_train, y_train)

# 7. Make predictions
predictions = model.predict(X_test)

# 8. Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("=================================")
print("Student Performance Predictor")
print("=================================")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("Model trained successfully!")
