
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def predict_new(df, file):
    new_df = pd.read_csv(file)
    new_df = new_df.fillna(method='ffill')

    num = df.select_dtypes(include=np.number)
    X = num.drop(columns=['Adoption Binary'], errors='ignore')
    y = df['Adoption Binary']

    model = RandomForestClassifier()
    model.fit(X, y)

    new_num = new_df.select_dtypes(include=np.number)

    preds = model.predict(new_num)
    probs = model.predict_proba(new_num)[:,1]

    new_df['Prediction'] = preds
    new_df['Probability'] = probs

    st.dataframe(new_df)
