# ======================================================
# TIME SERIES ANALYSIS (UNIVERSAL CODE)
# ======================================================

import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("your_dataset.csv")   # 🔁 change file name

print(df.head())

# ------------------------------------------------------
# 2. CONVERT DATE COLUMN
# ------------------------------------------------------
df['Date'] = pd.to_datetime(df['Date'])   # 🔁 change column name if needed
df.set_index('Date', inplace=True)

# ------------------------------------------------------
# 3. SELECT TARGET COLUMN
# ------------------------------------------------------
data = df.iloc[:, 0]   # first column as time series

# ------------------------------------------------------
# 4. PLOT TIME SERIES
# ------------------------------------------------------
plt.figure(figsize=(10,5))
plt.plot(data)
plt.title("Time Series Trend")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# ------------------------------------------------------
# 5. CHECK STATIONARITY (ADF TEST)
# ------------------------------------------------------
result = adfuller(data)

print("\nADF Statistic:", result[0])
print("p-value:", result[1])

# ------------------------------------------------------
# 6. APPLY ARIMA MODEL
# ------------------------------------------------------
model = ARIMA(data, order=(1,1,1))   # standard model
model_fit = model.fit()

# ------------------------------------------------------
# 7. FORECAST
# ------------------------------------------------------
forecast = model_fit.forecast(steps=5)

print("\nForecast Values:\n", forecast)


#Time series analysis is used to analyze data over time.
#The dataset was converted into time format using date indexing.
#ADF test was performed to check stationarity.
#ARIMA model was applied for forecasting.
#The model successfully predicted future values based on past trends.
