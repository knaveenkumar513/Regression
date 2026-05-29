# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 21:41:51 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\emp_sal (1).csv")

X=df[['Level']]
y=df['Salary']


from sklearn.tree import DecisionTreeRegressor
dt_regressor=DecisionTreeRegressor(criterion='squared_error',splitter="best",random_state=0)
dt_regressor.fit(X,y)

y_pred_dt=dt_regressor.predict([[6.5]])
y_pred_dt
