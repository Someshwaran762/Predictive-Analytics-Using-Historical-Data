import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Sales Forecast Dashboard",
    layout="wide"
)

st.title(
    "Predictive Analytics Using Historical Data"
)

st.subheader(
    "Sales Forecasting Dashboard"
)

df = pd.read_csv(
    "data/sales_data.csv"
)

st.write(
    "Historical Dataset"
)

st.dataframe(
    df.head(20)
)

st.line_chart(
    df.set_index('Date')['Sales']
)

model = joblib.load(
    "sales_forecast_model.pkl"
)

future = model.make_future_dataframe(
    periods=90
)

forecast = model.predict(
    future
)

st.subheader(
    "Future Sales Forecast"
)

forecast_chart = forecast[
    ['ds','yhat']
].set_index('ds')

st.line_chart(
    forecast_chart
)

st.subheader(
    "Forecast Data"
)

st.dataframe(
    forecast.tail(20)
)