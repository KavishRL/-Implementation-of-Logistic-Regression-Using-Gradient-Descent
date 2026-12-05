# Implementation-of-Logistic-Regression-Using-Gradient-Descent

## AIM:
To write a program to implement the the Logistic Regression Using Gradient Descent.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Import numpy, pandas and matplotlib, and load the dataset (Exam 1 score, Exam 2 score, admitted label).
Separate the features X and the label y, and add a column of ones to X for the bias term.
Initialize θ with zeros.
Define the sigmoid function h = 1 / (1 + e^(-Xθ)) and the cost function J(θ) = -(1/m) Σ [y log(h) + (1 - y) log(1 - h)].
Run gradient descent for a fixed number of iterations, updating θ = θ - α · (1/m) · Xᵀ(h - y), and record the cost.
Predict class 1 if h ≥ 0.5, otherwise 0, and compute the accuracy.
Plot the cost curve and the decision boundary, and predict for a new student. 

## Program:
```
/*
Program to implement the the Logistic Regression Using Gradient Descent.
Developed by: Kavish R
RegisterNumber: 21224060120
'''

'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset: exam1, exam2, admitted
data = pd.read_csv("ex2data1.txt", header=None, names=["exam1", "exam2", "admitted"])
print(data.head())

X = data[["exam1", "exam2"]].values
y = data["admitted"].values

# Plot the raw data
plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Admitted")
plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Not admitted")
plt.xlabel("Exam 1 score"); plt.ylabel("Exam 2 score"); plt.legend()
plt.show()

# Feature scaling and bias column
mu, sigma = X.mean(axis=0), X.std(axis=0)
Xs = (X - mu) / sigma
Xb = np.c_[np.ones(Xs.shape[0]), Xs]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cost(theta, X, y):
    h = sigmoid(X @ theta)
    return -np.mean(y * np.log(h + 1e-9) + (1 - y) * np.log(1 - h + 1e-9))

def gradient_descent(X, y, alpha, iters):
    theta = np.zeros(X.shape[1])
    m = len(y)
    history = []
    for _ in range(iters):
        h = sigmoid(X @ theta)
        theta -= alpha * (X.T @ (h - y)) / m
        history.append(cost(theta, X, y))
    return theta, history

theta, history = gradient_descent(Xb, y, alpha=0.1, iters=1000)
print("Theta:", theta)
print("Final cost:", history[-1])

# Cost curve
plt.plot(history)
plt.xlabel("Iterations"); plt.ylabel("Cost"); plt.title("Cost vs iterations")
plt.show()

# Accuracy
def predict(theta, X):
    return (sigmoid(X @ theta) >= 0.5).astype(int)

print("Accuracy:", np.mean(predict(theta, Xb) == y) * 100, "%")

# Decision boundary
x1 = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
x1s = (x1 - mu[0]) / sigma[0]
x2s = -(theta[0] + theta[1] * x1s) / theta[2]
x2 = x2s * sigma[1] + mu[1]
plt.scatter(X[y == 1, 0], X[y == 1, 1], label="Admitted")
plt.scatter(X[y == 0, 0], X[y == 0, 1], label="Not admitted")
plt.plot(x1, x2, "k-", label="Decision boundary")
plt.xlabel("Exam 1 score"); plt.ylabel("Exam 2 score"); plt.legend()
plt.show()

# Predict for a new student (scores 45 and 85)
new = (np.array([45, 85]) - mu) / sigma
new = np.insert(new, 0, 1)
print("Probability of admission:", sigmoid(new @ theta))
print("Predicted class:", int(sigmoid(new @ theta) >= 0.5))
*/
```

## Output:
![logistic regression using gradient descent](sam.png)


## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

