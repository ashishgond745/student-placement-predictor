import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# Load the trained model
try:
    model = joblib.load('best_placement_model.pkl')
except FileNotFoundError:
    st.error("Model file not found. Please make sure 'best_placement_model.pkl' is in the same directory.")
    st.stop()

# Create a StandardScaler instance (assuming you used StandardScaler during training)
# In a real application, you would save and load the scaler as well.
# For this example, we'll create a new one and fit it to dummy data
# that has the same structure as your training data.
# A better approach would be to save the scaler during training and load it here.
scaler = StandardScaler()
# Fit with dummy data representing the structure of X_train
dummy_data = pd.DataFrame([[7.5, 2]], columns=['CGPA', 'Internships'])
scaler.fit(dummy_data)


st.title('Student Placement Prediction')

st.write("""
Enter the student's CGPA and the number of internships to predict if they will be placed.
""")

# Get user input
cgpa = st.number_input('CGPA', min_value=0.0, max_value=10.0, value=7.5, step=0.1)
internships = st.number_input('Number of Internships', min_value=0, max_value=10, value=2, step=1)

# Create a DataFrame for prediction
input_data = pd.DataFrame([[cgpa, internships]], columns=['CGPA', 'Internships'])

# Scale the input data
input_data_scaled = scaler.transform(input_data)

# Make prediction
if st.button('Predict'):
    prediction = model.predict(input_data_scaled)

    if prediction[0] == 1:
        st.success('Prediction: Placed')
    else:
        st.warning('Prediction: Not Placed')
