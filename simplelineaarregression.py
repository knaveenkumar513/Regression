
import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import pickle

df=pd.read_csv(r"C:\Users\NAVEEN\Downloads\Salary_Data.csv")

X=df.iloc[:,:-1].values

y=df.iloc[:,1].values

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0)

from sklearn.linear_model import LinearRegression

regressor=LinearRegression()

regressor.fit(X_train,y_train)

y_pred=regressor.predict(X_test)



plt.scatter(X_train, y_train, color = 'red')
plt.plot(X_train, regressor.predict(X_train), color = 'blue')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()


plt.scatter(X_test, y_test, color = 'red')
plt.plot(X_train, regressor.predict(X_train), color = 'blue')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()


m_slope=regressor.coef_

print(m_slope)

c_intercept=regressor.intercept_

print(c_intercept)


y_12=m_slope*12+c_intercept
print(y_12)

y_15=m_slope*15+c_intercept
print(y_15)


from sklearn.metrics import r2_score,mean_squared_error

r2=r2_score(y_test,y_pred)
r2

mse=mean_squared_error(y_test, y_pred)
mse



















