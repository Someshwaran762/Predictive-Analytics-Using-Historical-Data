import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv("data/sales_data.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Rows:")
print(df.head())

# ==================================================
# PREPROCESSING
# ==================================================

df.drop_duplicates(inplace=True)

df['Date'] = pd.to_datetime(df['Date'])

df.sort_values(
    by='Date',
    inplace=True
)

print("\nMissing Values:")
print(df.isnull().sum())

# ==================================================
# EXPLORATORY DATA ANALYSIS
# ==================================================

plt.figure(figsize=(14,6))

plt.plot(
    df['Date'],
    df['Sales']
)

plt.title(
    'Historical Sales Trend'
)

plt.xlabel('Date')
plt.ylabel('Sales')

plt.tight_layout()

plt.savefig(
    'sales_trend.png'
)

plt.show()

# ==================================================
# MONTHLY SALES
# ==================================================

df['Month'] = df['Date'].dt.month

monthly_sales = (
    df.groupby('Month')['Sales']
    .sum()
)

plt.figure(figsize=(10,5))

monthly_sales.plot(
    kind='bar'
)

plt.title(
    'Monthly Sales'
)

plt.xlabel(
    'Month'
)

plt.ylabel(
    'Total Sales'
)

plt.tight_layout()

plt.savefig(
    'monthly_sales.png'
)

plt.show()

# ==================================================
# CORRELATION
# ==================================================

df['Year'] = df['Date'].dt.year
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.weekday

plt.figure(figsize=(8,5))

sns.heatmap(
    df[['Sales',
        'Month',
        'Day',
        'Weekday']]
        .corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title(
    'Correlation Heatmap'
)

plt.savefig(
    'correlation_heatmap.png'
)

plt.show()

# ==================================================
# PREPARE DATA FOR PROPHET
# ==================================================

prophet_df = df[
    ['Date', 'Sales']
].copy()

prophet_df.columns = [
    'ds',
    'y'
]

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

train_size = int(
    len(prophet_df) * 0.8
)

train = prophet_df[
    :train_size
]

test = prophet_df[
    train_size:
]

# ==================================================
# MODEL TRAINING
# ==================================================

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)

model.fit(train)

# ==================================================
# PREDICTIONS
# ==================================================

future_test = model.make_future_dataframe(
    periods=len(test)
)

forecast_test = model.predict(
    future_test
)

predictions = forecast_test[
    ['ds', 'yhat']
]

predictions = predictions.tail(
    len(test)
)

# ==================================================
# EVALUATION
# ==================================================

mae = mean_absolute_error(
    test['y'],
    predictions['yhat']
)

rmse = np.sqrt(
    mean_squared_error(
        test['y'],
        predictions['yhat']
    )
)

r2 = r2_score(
    test['y'],
    predictions['yhat']
)

print("\nModel Evaluation")

print(
    f"MAE : {mae:.2f}"
)

print(
    f"RMSE : {rmse:.2f}"
)

print(
    f"R2 Score : {r2:.4f}"
)

with open(
    "evaluation_metrics.txt",
    "w"
) as file:

    file.write(
        f"MAE : {mae:.2f}\n"
    )

    file.write(
        f"RMSE : {rmse:.2f}\n"
    )

    file.write(
        f"R2 Score : {r2:.4f}\n"
    )

# ==================================================
# FUTURE FORECAST
# ==================================================

future = model.make_future_dataframe(
    periods=90
)

forecast = model.predict(
    future
)

forecast[
    ['ds', 'yhat']
].tail()

# ==================================================
# FORECAST GRAPH
# ==================================================

fig1 = model.plot(
    forecast
)

plt.title(
    '90 Day Sales Forecast'
)

plt.savefig(
    'forecast.png'
)

plt.show()

# ==================================================
# TREND COMPONENTS
# ==================================================

fig2 = model.plot_components(
    forecast
)

plt.savefig(
    'forecast_components.png'
)

plt.show()

# ==================================================
# SAVE FORECAST
# ==================================================

forecast[
    ['ds',
     'yhat',
     'yhat_lower',
     'yhat_upper']
].to_csv(
    "forecast_results.csv",
    index=False
)

# ==================================================
# SAVE MODEL
# ==================================================

joblib.dump(
    model,
    "sales_forecast_model.pkl"
)

print(
    "\nModel Saved Successfully"
)

print(
    "Forecast Saved Successfully"
)