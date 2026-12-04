# Implementation-of-Logistic-Regression-Using-Gradient-Descent

## AIM:
To write a program to implement the the Logistic Regression Using Gradient Descent.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Import the required libraries (numpy, pandas) and load the dataset.
Drop the irrelevant columns (sl_no, salary) and convert the categorical columns to numeric codes.
Split the data into features (X) and target (y = status).
Initialize the weights (theta) with zeros.
Define the sigmoid function, h = 1 / (1 + e^(-Xθ)), and the cost function, J(θ) = -(1/m) Σ [y log(h) + (1 - y) log(1 - h)].
Apply gradient descent for a fixed number of iterations, updating θ = θ - α · (1/m) · Xᵀ(h - y).
Predict class 1 if h ≥ 0.5, otherwise class 0, then compute the accuracy and predict for new students. 

## Program:
```
'''
Program to implement the the Logistic Regression Using Gradient Descent.
Developed by: KAVISH RAJESHKUMAR
RegisterNumber: 212224060120
'''
import numpy as np
import pandas as pd

# Load dataset
dataset = pd.read_csv("Placement_Data.csv")
print(dataset.head())

# Preprocessing
dataset = dataset.drop(["sl_no", "salary"], axis=1)
for col in ["gender", "ssc_b", "hsc_b", "hsc_s", "degree_t",
            "workex", "specialization", "status"]:
    dataset[col] = dataset[col].astype("category")
    dataset[col] = dataset[col].cat.codes
print(dataset.dtypes)

# Features and target
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

# Feature scaling (helps gradient descent converge)
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Add bias column
X = np.c_[np.ones(X.shape[0]), X]

# Initialize parameters
theta = np.zeros(X.shape[1])

# Sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Cost function
def loss(theta, X, y):
    h = sigmoid(X.dot(theta))
    return -np.sum(y * np.log(h + 1e-9) + (1 - y) * np.log(1 - h + 1e-9)) / len(y)

# Gradient descent
def gradient_descent(theta, X, y, alpha, num_iterations):
    m = len(y)
    for i in range(num_iterations):
        h = sigmoid(X.dot(theta))
        gradient = X.T.dot(h - y) / m
        theta -= alpha * gradient
    return theta

theta = gradient_descent(theta, X, Y, alpha=0.01, num_iterations=1000)
print("Final cost:", loss(theta, X, Y))
print("Theta:", theta)

# Prediction
def predict(theta, X):
    h = sigmoid(X.dot(theta))
    return np.where(h >= 0.5, 1, 0)

y_pred = predict(theta, X)
accuracy = np.mean(y_pred == Y)
print("Accuracy:", accuracy)

# Predict for new students (must be scaled the same way as the training data)
Xraw = dataset.iloc[:, :-1].values
mu, sd = Xraw.mean(axis=0), Xraw.std(axis=0)

def predict_new(x_new):
    x_new = (np.array(x_new) - mu) / sd
    x_new = np.insert(x_new, 0, 1)
    return predict(theta, x_new.reshape(1, -1))

# [gender, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t, workex, etest_p, specialization, mba_p]
print("Predicted status:", predict_new([1, 80, 1, 90, 1, 1, 90, 1, 0, 85, 1, 85]))  # 1 = Placed, 0 = Not placed
```

## Output:
 <img width="1023" height="765" alt="image" src="https://github.com/user-attachments/assets/9145ad53-769c-4c76-a7a7-1cccbb2473b4" />



## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

