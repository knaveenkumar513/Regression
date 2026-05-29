# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 20:59:08 2025

@author: NAVEEN
"""


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\emp_sal (1).csv")

X=df[['Level']]
y=df['Salary']


from sklearn.neighbors import KNeighborsRegressor
regressor_knn=KNeighborsRegressor(n_neighbors=4,p=1,weights='distance',algorithm='brute')
regressor_knn.fit(X,y)


y_pred_knn=regressor_knn.predict([[6.5]])

y_pred_knn


