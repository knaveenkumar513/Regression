# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 21:23:51 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\emp_sal (1).csv")

X=df[['Level']]
y=df['Salary']

from sklearn.ensemble import RandomForestRegressor
regressor_rfr=RandomForestRegressor(n_estimators=35,random_state=0)
regressor_rfr.fit(X,y)


y_pred_rfr=regressor_rfr.predict([[6.5]])
y_pred_rfr
