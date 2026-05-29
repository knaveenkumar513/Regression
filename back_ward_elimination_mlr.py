# -*- coding: utf-8 -*-
"""
Created on Sat Apr 12 21:12:07 2025

@author: NAVEEN
"""

import pandas as pd
import numpy as np

df=pd.read_csv(r'file:///C:/Users/NAVEEN/Downloads/archive (4)/50_Startups.csv')


y=df['Profit']

X=df.iloc[:,0:4]

X=pd.get_dummies(X,dtype=int)


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=0,test_size=0.2)


from sklearn.linear_model import LinearRegression

regressor=LinearRegression()
regressor.fit(X_train,y_train)


y_pred=regressor.predict(X_test)

c=regressor.coef_
c

m=regressor.predict(X_test)
m


import statsmodels.api as sm
X_op=X

regressor.OLS=sm.OLS(endog=y,exog=X_op).fit()
regressor.OLS.summary()


X_op=X_op.drop(['Administration'],axis=1)
regressor.OLS=sm.OLS(endog=y,exog=X_op).fit()
regressor.OLS.summary()

X_op=X_op.drop(['Marketing Spend'],axis=1)
regressor.OLS=sm.OLS(endog=y,exog=X_op).fit()
regressor.OLS.summary()



from sklearn.model_selection import train_test_split
X_train1,X_test1,y_train1,y_test1=train_test_split(X_op,y,test_size=0.2,random_state=0)

from sklearn.linear_model import LinearRegression
regressor1=LinearRegression()

regressor1.fit(X_train1,y_train1)

y_pred2=regressor1.predict(X_test1)


from sklearn.metrics import mean_squared_error

mse=round((mean_squared_error(Y_test,Y_pred))/100, 2)
rmse = round((sqrt(mse))/100 ,2)
mse ,rmse