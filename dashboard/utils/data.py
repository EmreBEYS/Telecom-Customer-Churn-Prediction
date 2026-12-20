import streamlit as st
import pandas as pd
from telecom_churn.data_loader import load_data
from telecom_churn.prediction import load_model
from telecom_churn.config import ROOT

resource = st.cache_resource(load_model)


@st.cache_data
def data():
    x = load_data()
    x.TotalCharges = pd.to_numeric(x.TotalCharges, errors="coerce")
    return x


def table(name):
    return pd.read_csv(ROOT / f"reports/metrics/{name}.csv")
