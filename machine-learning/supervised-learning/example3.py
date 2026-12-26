import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                    2, 3, 4, 5, 6, 7, 8, 9, 10, 1],

    "attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95,
                   60, 65, 70, 75, 80, 85, 90, 95, 98, 45],

    "previous_marks": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85,
                       45, 50, 55, 60, 65, 70, 75, 80, 85, 35],

    "assignment_marks": [30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
                         35, 40, 45, 50, 55, 60, 65, 70, 75, 25],

    "final_marks": [35, 40, 45, 50, 55, 60, 65, 70, 75, 80,
                    40, 45, 50, 55, 60, 65, 70, 75, 80, 30]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

X = df[[
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_marks"
]]

y = df["final_marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nActual Marks:")
print(list(y_test))

print("\nPredicted Marks:")
print(predictions)

print("\nModel Evaluation")

print("MAE:", mean_absolute_error(y_test, predictions))

print("MSE:", mean_squared_error(y_test, predictions))

print("R2 Score:", r2_score(y_test, predictions))

new_student = [[7, 85, 75, 80]]

result = model.predict(new_student)

print("\nNew Student Predicted Marks:", result[0])