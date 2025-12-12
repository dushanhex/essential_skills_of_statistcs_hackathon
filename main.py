"""
Tourist Arrivals Forecasting for November 2025
Python Implementation using Multiple Time Series Models
"""

# Install required packages (run these if needed):
# pip install pandas numpy matplotlib statsmodels prophet scikit-learn pmdarima

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

# For time series analysis
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from pmdarima import auto_arima

# ============================================
# 1. LOAD AND PREPARE DATA
# ============================================

# Your data (paste your data here or read from CSV)
data_text = """ID	Date	Value
1	01.01.2023	2246
2	02.01.2023	3633
3	03.01.2023	2982
... (truncated for brevity - use your full dataset)
1035	31.10.2025	6515"""

# If reading from CSV file:
# df = pd.read_csv('train.csv')

# Or create from your data:
df = pd.read_csv('train.csv')  # Replace with your file path

# Convert date format
df['Date'] = pd.to_datetime(df['Date'], format='%d.%m.%Y')
df = df.sort_values('Date').reset_index(drop=True)

# Set date as index
df.set_index('Date', inplace=True)

print("Data loaded successfully!")
print(f"Date range: {df.index.min()} to {df.index.max()}")
print(f"Total observations: {len(df)}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nLast few rows:\n{df.tail()}")

# ============================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================

print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Basic statistics
print("\nBasic Statistics:")
print(df['Value'].describe())

# Plot the time series
plt.figure(figsize=(15, 6))
plt.plot(df.index, df['Value'], linewidth=1)
plt.title('Daily Tourist Arrivals (2023-2025)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Number of Tourists')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('time_series_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Decomposition
print("\nPerforming seasonal decomposition...")
decomposition = seasonal_decompose(df['Value'], model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(15, 10))
decomposition.observed.plot(ax=axes[0], title='Observed')
decomposition.trend.plot(ax=axes[1], title='Trend')
decomposition.seasonal.plot(ax=axes[2], title='Seasonal')
decomposition.resid.plot(ax=axes[3], title='Residual')
plt.tight_layout()
plt.savefig('decomposition.png', dpi=300, bbox_inches='tight')
plt.show()

# Stationarity test
print("\nAugmented Dickey-Fuller Test:")
adf_result = adfuller(df['Value'])
print(f'ADF Statistic: {adf_result[0]:.4f}')
print(f'p-value: {adf_result[1]:.4f}')
print(f'Stationary: {"Yes" if adf_result[1] < 0.05 else "No"}')

# ACF and PACF
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
plot_acf(df['Value'], lags=50, ax=axes[0])
plot_pacf(df['Value'], lags=50, ax=axes[1])
axes[0].set_title('Autocorrelation Function')
axes[1].set_title('Partial Autocorrelation Function')
plt.tight_layout()
plt.savefig('acf_pacf.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# 3. MODEL 1: AUTO ARIMA
# ============================================

print("\n" + "="*60)
print("MODEL 1: AUTO ARIMA")
print("="*60)

print("Fitting Auto ARIMA model (this may take a few minutes)...")
arima_model = auto_arima(
    df['Value'],
    seasonal=True,
    m=7,  # weekly seasonality
    stepwise=True,
    suppress_warnings=True,
    error_action='ignore',
    trace=True,
    max_p=5,
    max_q=5,
    max_P=2,
    max_Q=2
)

print("\nARIMA Model Summary:")
print(arima_model.summary())

# Forecast
n_forecast_days = 30
arima_forecast = arima_model.predict(n_periods=n_forecast_days, return_conf_int=True)
arima_predictions = arima_forecast[0]
arima_conf_int = arima_forecast[1]

# ============================================
# 4. MODEL 2: EXPONENTIAL SMOOTHING (ETS)
# ============================================

print("\n" + "="*60)
print("MODEL 2: EXPONENTIAL SMOOTHING")
print("="*60)

print("Fitting Exponential Smoothing model...")
ets_model = ExponentialSmoothing(
    df['Value'],
    seasonal_periods=7,
    trend='add',
    seasonal='add'
).fit()

print("\nETS Model Summary:")
print(f"AIC: {ets_model.aic:.2f}")
print(f"BIC: {ets_model.bic:.2f}")

# Forecast
ets_predictions = ets_model.forecast(steps=n_forecast_days)

# ============================================
# 5. MODEL 3: PROPHET
# ============================================

print("\n" + "="*60)
print("MODEL 3: PROPHET")
print("="*60)

print("Fitting Prophet model...")
# Prepare data for Prophet
prophet_df = df.reset_index()
prophet_df.columns = ['ds', 'y']

# Initialize and fit model
prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05
)
prophet_model.fit(prophet_df)

# Create future dataframe
future_dates = prophet_model.make_future_dataframe(periods=n_forecast_days)

# Forecast
prophet_forecast = prophet_model.predict(future_dates)
prophet_predictions = prophet_forecast['yhat'].tail(n_forecast_days).values

# ============================================
# 6. MODEL 4: SEASONAL NAIVE
# ============================================

print("\n" + "="*60)
print("MODEL 4: SEASONAL NAIVE")
print("="*60)

# Simple seasonal naive forecast (repeat last week)
seasonal_period = 7
last_season = df['Value'].tail(seasonal_period).values
snaive_predictions = np.tile(last_season, (n_forecast_days // seasonal_period) + 1)[:n_forecast_days]

# ============================================
# 7. ENSEMBLE FORECAST
# ============================================

print("\n" + "="*60)
print("ENSEMBLE FORECAST")
print("="*60)

# Weights (can be adjusted based on model performance)
weights = {
    'arima': 0.35,
    'ets': 0.30,
    'prophet': 0.30,
    'snaive': 0.05
}

print(f"Model weights: {weights}")

# Calculate ensemble
ensemble_predictions = (
    weights['arima'] * arima_predictions +
    weights['ets'] * ets_predictions +
    weights['prophet'] * prophet_predictions +
    weights['snaive'] * snaive_predictions
)

# ============================================
# 8. CREATE FORECAST DATAFRAME
# ============================================

# Generate November 2025 dates
last_date = df.index.max()
november_dates = pd.date_range(start='2025-11-01', end='2025-11-30', freq='D')

# Create results dataframe
forecast_df = pd.DataFrame({
    'Date': november_dates,
    'ARIMA': np.round(arima_predictions),
    'ETS': np.round(ets_predictions),
    'Prophet': np.round(prophet_predictions),
    'Seasonal_Naive': np.round(snaive_predictions),
    'Ensemble': np.round(ensemble_predictions),
    'Lower_80': np.round(arima_conf_int[:, 0]),
    'Upper_80': np.round(arima_conf_int[:, 1])
})

# ============================================
# 9. VISUALIZE RESULTS
# ============================================

print("\n" + "="*60)
print("VISUALIZING FORECASTS")
print("="*60)

# Plot all forecasts
plt.figure(figsize=(16, 8))

# Historical data
plt.plot(df.index[-180:], df['Value'].tail(180), 
         label='Historical', color='black', linewidth=2)

# Forecasts
plt.plot(november_dates, arima_predictions, 
         label='ARIMA', color='blue', linewidth=2, linestyle='--')
plt.plot(november_dates, ets_predictions, 
         label='ETS', color='red', linewidth=2, linestyle='--')
plt.plot(november_dates, prophet_predictions, 
         label='Prophet', color='green', linewidth=2, linestyle='--')
plt.plot(november_dates, ensemble_predictions, 
         label='Ensemble', color='purple', linewidth=3)

# Confidence interval
plt.fill_between(november_dates, 
                 arima_conf_int[:, 0], 
                 arima_conf_int[:, 1],
                 alpha=0.2, color='blue', label='80% Confidence Interval')

plt.title('Tourist Arrivals Forecast - November 2025', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Number of Tourists', fontsize=12)
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('forecast_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# 10. PRINT SUMMARY RESULTS
# ============================================

print("\n" + "="*60)
print("NOVEMBER 2025 FORECAST SUMMARY")
print("="*60)

print("\nDetailed Daily Forecasts:")
print(forecast_df.to_string(index=False))

print("\n" + "="*60)
print("STATISTICAL SUMMARY")
print("="*60)

summary_stats = pd.DataFrame({
    'Model': ['ARIMA', 'ETS', 'Prophet', 'Ensemble'],
    'Mean': [
        arima_predictions.mean(),
        ets_predictions.mean(),
        prophet_predictions.mean(),
        ensemble_predictions.mean()
    ],
    'Total': [
        arima_predictions.sum(),
        ets_predictions.sum(),
        prophet_predictions.sum(),
        ensemble_predictions.sum()
    ],
    'Min': [
        arima_predictions.min(),
        ets_predictions.min(),
        prophet_predictions.min(),
        ensemble_predictions.min()
    ],
    'Max': [
        arima_predictions.max(),
        ets_predictions.max(),
        prophet_predictions.max(),
        ensemble_predictions.max()
    ]
})

print("\n" + summary_stats.to_string(index=False))

# ============================================
# 11. EXPORT RESULTS
# ============================================

print("\n" + "="*60)
print("EXPORTING RESULTS")
print("="*60)

# Save detailed forecast
forecast_df.to_csv('november_2025_forecast_detailed.csv', index=False)
print("✓ Detailed forecast saved: november_2025_forecast_detailed.csv")

# Create competition submission format
submission_df = pd.DataFrame({
    'ID': range(1036, 1066),  # Continuing from your last ID (1035)
    'Date': november_dates.strftime('%d.%m.%Y'),
    'Value': np.round(ensemble_predictions).astype(int)
})

submission_df.to_csv('kaggle_submission.csv', index=False)
print("✓ Kaggle submission saved: kaggle_submission.csv")

# Save model comparison
comparison_df = forecast_df[['Date', 'ARIMA', 'ETS', 'Prophet', 'Ensemble']].copy()
comparison_df['Date'] = comparison_df['Date'].dt.strftime('%d.%m.%Y')
comparison_df.to_csv('model_comparison.csv', index=False)
print("✓ Model comparison saved: model_comparison.csv")

print("\n" + "="*60)
print("FORECASTING COMPLETE!")
print("="*60)
print("\nFiles created:")
print("1. november_2025_forecast_detailed.csv - All models with confidence intervals")
print("2. kaggle_submission.csv - Ready for competition submission")
print("3. model_comparison.csv - Compare all model predictions")
print("4. time_series_plot.png - Historical data visualization")
print("5. decomposition.png - Trend and seasonality analysis")
print("6. acf_pacf.png - Autocorrelation plots")
print("7. forecast_comparison.png - All forecasts compared")

print("\n✅ Ready to submit to Kaggle!")