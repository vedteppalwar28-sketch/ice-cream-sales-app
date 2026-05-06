import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import pickle

# Load model
with open("model.pkl","rb") as f:
	model=pickle.load(f)

# Title
st.title('🍦 Ice Cream Sales Prediction App')

st.write("Predict ice cream sales based on temperature")

# Input from User
temp = st.number_input("Enter Temperature (°C)",value=25.0)

# predict button
if st.button("Predict Sales"):
	input_data=np.array([[temp,temp**2]])
	prediction=model.predict(input_data)
	prediction_value=prediction[0]
	st.success(f"Predicted Ice Cream Sales: {prediction_value:.2f} units")

# _______________________________
# Show Dataset + Graph
# _______________________________
st.subheader("📊 Dataset Visualization")

df = pd.read_csv("IceCreamSalesData.csv")

fig, ax = plt.subplots()
ax.scatter(df['Temperature (°C)'], df['Ice Cream Sales (units)'])
ax.set_xlabel("Temperature (°C)")
ax.set_ylabel("Sales")

st.pyplot(fig)

	
	
