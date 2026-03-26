
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from mlxtend.frequent_patterns import apriori, association_rules


def run_classification(df):
    if 'Adoption Binary' not in df.columns:
        st.warning("No target column")
        return

    num = df.select_dtypes(include=np.number)
    X = num.drop(columns=['Adoption Binary'], errors='ignore')
    y = df['Adoption Binary']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred))
    st.write("Recall:", recall_score(y_test, y_pred))
    st.write("F1:", f1_score(y_test, y_pred))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig = px.line(x=fpr, y=tpr, title="ROC Curve")
    st.plotly_chart(fig)

    imp = pd.Series(model.feature_importances_, index=X.columns)
    st.bar_chart(imp.sort_values())


def run_regression(df):
    if 'Avg Spend INR' not in df.columns:
        return
    num = df.select_dtypes(include=np.number)
    X = num.drop(columns=['Avg Spend INR'], errors='ignore')
    y = df['Avg Spend INR']

    model = LinearRegression()
    model.fit(X, y)

    st.write("Coefficients:", model.coef_)


def run_clustering(df):
    num = df.select_dtypes(include=np.number)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(num)

    kmeans = KMeans(n_clusters=3)
    labels = kmeans.fit_predict(scaled)

    st.write(pd.Series(labels).value_counts())


def run_association(df):
    cat = df.select_dtypes(include='object')
    if cat.empty:
        return
    basket = pd.get_dummies(cat)
    freq = apriori(basket, min_support=0.1, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=0.5)

    if not rules.empty:
        st.dataframe(rules[['antecedents','consequents','confidence','lift']])
