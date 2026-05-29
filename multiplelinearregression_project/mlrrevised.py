# -*- coding: utf-8 -*-
"""
Created on Fri Apr 11 21:49:54 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pickle
from sklearn.linear_model import LinearRegression



df=pd.read_csv(r'file:///C:/Users/NAVEEN/Downloads/Investment.csv')


X=df.iloc[:,:-1]
y=df.iloc[:,4]

X=pd.get_dummies(X,dtype=int)

X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=0,test_size=0.2)


regressor=LinearRegression()
regressor.fit(X_train,y_train)

y_pred=regressor.predict(X_test)

c=regressor.intercept_
c

m=regressor.coef_
m

X=np.append(arr=np.ones((50,1)).astype(int),values=X,axis=1)




import statsmodels.api as sm
X_opt=X[:,[0,1,2,3,4,5,6]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()



import statsmodels.api as sm
X_opt=X[:,[0,1,3,4,5]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()



import statsmodels.api as sm
X_opt=X[:,[0,1,2,4,5]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()



import statsmodels.api as sm
X_opt=X[:,[0,1,2,5]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()



import statsmodels.api as sm
X_opt=X[:,[0,1,2]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()



import statsmodels.api as sm
X_opt=X[:,[0,1]]

regressor.OLS=sm.OLS(endog=y,exog=X_opt).fit()
regressor.OLS.summary()