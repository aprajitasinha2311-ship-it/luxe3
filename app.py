
import streamlit as st
from utils import load_data, clean_data
from models import run_classification, run_regression, run_clustering, run_association
from predict import predict_new

st.set_page_config(layout="wide")
st.title("LuxeLoop AI Dashboard")

file = st.file_uploader("Upload Main Dataset", type=["csv"])

if file:
    df = load_data(file)
    df = clean_data(df)

    st.header("Dataset")
    st.dataframe(df.head())

    st.header("Classification")
    run_classification(df)

    st.header("Regression")
    run_regression(df)

    st.header("Clustering")
    run_clustering(df)

    st.header("Association Rules")
    run_association(df)

    st.header("New Customer Prediction")
    new_file = st.file_uploader("Upload New Data", key="new")
    if new_file:
        predict_new(df, new_file)
