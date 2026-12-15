import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")

st.title("💳 Credit Card Fraud Detection")
st.write("Machine Learning Based Fraud Detection System")

st.subheader("Enter Transaction Details")

amount = st.number_input("Transaction Amount", min_value=0.0)
time = st.number_input("Transaction Time", min_value=0.0)

if st.button("Check Transaction"):
    st.info("Transaction details received.")
    st.write("Amount:", amount)
    st.write("Time:", time)
    st.success("Dashboard is working!")

st.write("---")
st.caption("Developed by Meghana C R | Python | Machine Learning | Streamlit")
