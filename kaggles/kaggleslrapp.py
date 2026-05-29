import streamlit as st
import pickle
import numpy as np

model = pickle.load(open(r"C:\Users\NAVEEN\visual code studio\ml\regression\zoro_regression_model.pkl", 'rb'))


st.title("Sales Prediction App")


st.write("This app predicts the sales based on amount spent on  tv advertisement using a simple linear regression model.")


tvamount = st.number_input("tv advertisement:", min_value=0.0, max_value=500.0, value=1.0, step=0.5)

if st.button("Predict Sales"):

    tvamount_input = np.array([[tvamount]]) 
    prediction = model.predict(tvamount_input)

   

    st.success(f"The predicted sales for {tvamount} tv advertisement is: dollars {prediction[0]:,.2f}")
   

st.write("The model was trained using a dataset of Sales using tv advertisement.")