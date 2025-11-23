from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import torch
import timesfm
import io
import json
from datetime import datetime, timedelta
import traceback
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
from prophet import Prophet
import warnings

# Suppress warnings for cleaner logs
warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# --- MODEL INITIALIZATION ---
print("Loading TimesFM model...")
torch.set_float32_matmul_precision("high")
tfm_model = None

def load_model():
    global tfm_model
    try:
        if tfm_model is None:
            tfm_model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
            tfm_model.compile(
                timesfm.ForecastConfig(
                    max_context=1024,
                    max_horizon=256,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                )
            )
            print("TimesFM Model loaded successfully!")
    except Exception as e:
        print(f"Error loading TimesFM model: {e}")
        traceback.print_exc()

# --- PREPROCESSING FUNCTIONS ---
def detect_outliers_iqr(data, threshold=1.5):
    """Detect outliers using IQR method"""
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    return (data < lower_bound) | (data > upper_bound)

def handle_outliers(data, method='cap'):
    """Handle outliers by capping or removing"""
    outliers = detect_outliers_iqr(data)
    if method == 'cap':
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        data_clean = np.clip(data, lower_bound, upper_bound)
        return data_clean
    elif method == 'remove':
        return data[~outliers]
    return data

def decompose_series(data, period=12):
    """Decompose time series into trend, seasonal, and residual components"""
    try:
        if len(data) < 2 * period:
            return None, None, None
        decomposition = seasonal_decompose(data, model='additive', period=period, extrapolate_trend='freq')
        return decomposition.trend, decomposition.seasonal, decomposition.resid
    except:
        return None, None, None

def calculate_metrics(actuals, predictions):
    """Calculate comprehensive forecast error metrics"""
    actuals = np.array(actuals)
    predictions = np.array(predictions)
    
    # Avoid division by zero
    mask = actuals != 0
    
    mae = np.mean(np.abs(actuals - predictions))
    rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
    
    if np.any(mask):
        mape = np.mean(np.abs((actuals[mask] - predictions[mask]) / actuals[mask])) * 100
        smape = np.mean(2 * np.abs(predictions - actuals) / (np.abs(predictions) + np.abs(actuals))) * 100
    else:
        mape = np.inf
        smape = np.inf
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'SMAPE': smape
    }

# --- HYBRID FORECASTER CLASS (ADVANCED) ---
class HybridForecaster:
    def __init__(self, tfm_model):
        self.tfm_model = tfm_model
        self.arima_weight = 0.33  # Default for 3 models
        self.tfm_weight = 0.33
        self.prophet_weight = 0.34

    def optimize_weights(self, history, test_size=12):
        """
        Calcola i pesi ottimali basandosi su backtesting con multiple metriche.
        """
    
    def forecast_prophet(self, history, horizon):
        """
        Use Facebook Prophet for forecasting.
        """
        try:
            # Prepare data for Prophet
            df = pd.DataFrame({
                'ds': pd.date_range(start='2000-01-01', periods=len(history), freq='D'),
                'y': history
            })
            
            # Create and fit model
            model = Prophet(
                daily_seasonality=False,
                weekly_seasonality=False,
                yearly_seasonality=True if len(history) > 365 else False,
                seasonality_mode='multiplicative'
            )
            model.fit(df)
            
            # Make future dataframe
            future = model.make_future_dataframe(periods=horizon, freq='D')
            forecast = model.predict(future)
            
            # Return only the forecast values
            return forecast['yhat'].values[-horizon:]
        except Exception as e:
            print(f"Prophet forecast failed: {e}, using naive forecast")
            return np.array([history[-1]] * horizon)

    def forecast_arima(self, history, horizon):
        """
        Usa Auto-ARIMA per trovare i parametri ottimali.
        """
        try:
            from pmdarima import auto_arima
            
            # Auto-ARIMA con vincoli per serie finanziarie
            model = auto_arima(
                history,
                start_p=0, start_q=0,
                max_p=3, max_q=3,
                d=None,  # Auto-detect differencing
                seasonal=False,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore',
                trace=False,
                max_order=6
            )
            
            forecast_result = model.predict(n_periods=horizon, return_conf_int=True, alpha=0.2)
            predictions = forecast_result[0]
            conf_int = forecast_result[1]
            
            print(f"Auto-ARIMA selected: {model.order}")
            
            return predictions, conf_int
            
        except Exception as e:
            print(f"Auto-ARIMA failed: {e}, falling back to ARIMA(1,1,1)")
            # Fallback a ARIMA(1,1,1)
            try:
                from statsmodels.tsa.arima.model import ARIMA
                model = ARIMA(history, order=(1, 1, 1))
                model_fit = model.fit()
                forecast_result = model_fit.get_forecast(steps=horizon)
                return forecast_result.predicted_mean, forecast_result.conf_int(alpha=0.2)
            except:
                # Ultimate fallback: naive forecast
                last_val = history[-1]
                return np.array([last_val] * horizon), np.column_stack([np.array([last_val]*horizon), np.array([last_val]*horizon)])

    def forecast(self, history, horizon):
        # Implementation would continue here...
        pass

if __name__ == '__main__':
    load_model()
    app.run(debug=False, port=5000)
