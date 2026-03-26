
import pandas as pd

def load_data(file):
    return pd.read_csv(file)

def clean_data(df):
    df = df.fillna(method='ffill')
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    return df
