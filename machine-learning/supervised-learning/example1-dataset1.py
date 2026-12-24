import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


iris = load_iris()

X = iris.data

y = iris.target

print("Features:")
print(X[:5])

print("Target:")
print(y[:5])

print("Flower Names:")
print(iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("\nTesting Data:", X_test.shape)

# Create machine learning model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

print("\nModel Training is completed")

# Predict test data
y_pred = model.predict(X_test)

print("\nActual Values:")
print(y_test)

print("\nPredicted values")
print(y_pred)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

new_flower = [[4.2, 3.1, 2.4, 0.2]]
predict_new_flower = model.predict(new_flower)

print("\nNew Flower Prediction")
print(iris.target_names[predict_new_flower[0]])