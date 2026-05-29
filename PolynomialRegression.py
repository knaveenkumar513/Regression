# -*- coding: utf-8 -*-
"""
Created on Mon Apr 14 18:47:40 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\emp_sal (1).csv")

X=df[['Level']]
y=df['Salary']

from sklearn.linear_model import LinearRegression
regressor=LinearRegression()

regressor.fit(X,y)


plt.scatter(X,y,color='red')
plt.plot(X,regressor.predict(X),color='blue')
plt.title(' Linear Regression')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()






from sklearn.preprocessing import PolynomialFeatures
poly_regressor=PolynomialFeatures(degree=5)
X_poly=poly_regressor.fit_transform(X)



lin_reg2=LinearRegression()
lin_reg2.fit(X_poly,y)

plt.scatter(X,y,color='red')
plt.plot(X,lin_reg2.predict(X_poly),color='blue')
plt.title(' Polynomial Regression')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()



lin_mod_pred=regressor.predict([[6.5]])
lin_mod_pred


poly_mod_predict=lin_reg2.predict(poly_regressor.fit_transform([[6.5]]))
poly_mod_predict