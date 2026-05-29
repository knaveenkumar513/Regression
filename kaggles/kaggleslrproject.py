

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import pickle
import os  

# Load dataset
data = pd.read_csv(r"C:\Users\NAVEEN\visual code studio\ml\regression\tvmarketing.csv")

# Check for missing values
print("Missing values:\n", data.isnull().sum())

# Splitting data into features and target variable
X = data.iloc[:, :-1].values
y = data.iloc[:, 1].values

# Splitting into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.3)

# Creating and training the model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predicting on the test set
y_pred = regressor.predict(X_test)

# Model parameters
slope = regressor.coef_
intercept = regressor.intercept_

# Performance metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Slope:", slope)
print("Intercept:", intercept)
print("Mean Squared Error:", mse)
print("R-squared:", r2)

# Save the trained model using pickle
filename = r"C:\Users\NAVEEN\visual code studio\ml\regression\zoro_regression_model.pkl"
with open(filename, 'wb') as file:
    pickle.dump(regressor, file)

print(f"Model has been saved as {filename}")

# Check current working directory
print("Current working directory:", os.getcwd())
