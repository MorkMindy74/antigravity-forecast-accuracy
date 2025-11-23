# Antigravity Forecast Accuracy Project

## Description
Advanced Time Series Forecasting application powered by Google Research TimesFM and ensemble methods.

## Features
- Google TimesFM foundation model integration
- Hybrid forecasting with ARIMA and Prophet
- Advanced preprocessing with outlier detection
- Interactive web interface with Plotly charts
- Comprehensive forecast accuracy metrics

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python app.py
```

3. Open your browser and navigate to `http://localhost:5000`

## Usage
1. Upload your CSV/Excel file with time series data
2. Configure forecast parameters
3. Generate forecasts using the hybrid ensemble model
4. View results with interactive charts and detailed analysis

## Files Structure
- `app.py` - Main Flask application with forecasting logic
- `templates/index.html` - Web interface template
- `static/style.css` - CSS styling
- `requirements.txt` - Python dependencies
- `README.md` - This file

## Technologies Used
- Flask (Web framework)
- TimesFM (Google Research foundation model)
- Prophet (Facebook forecasting)
- ARIMA (Statistical forecasting)
- Plotly (Interactive charts)
- Pandas/Numpy (Data processing)
