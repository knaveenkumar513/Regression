# -*- coding: utf-8 -*-
"""
Created on Mon Apr 14 22:57:00 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\emp_sal (1).csv")

X=df[['Level']]
y=df['Salary']




from sklearn.svm import SVR
svr=SVR(kernel="poly",gamma="scale",degree=5)
svr.fit(X,y)

y_pred_svr=svr.predict([[6.5]])
y_pred_svr



from sklearn.neighbors import   
regressor_knn=KNeighborsRegressor()
regressor_knn.fit(X,y)
