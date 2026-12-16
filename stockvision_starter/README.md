# StockVision — Stock Analysis & Prediction Dashboard

A beginner-friendly Python web application built with Streamlit, yfinance, Pandas, Plotly and scikit-learn.

## Features

- Historical daily stock data
- Candlestick price chart
- 20-day and 50-day simple moving averages
- Trading volume and RSI visualizations
- Random Forest next-session closing-price experiment
- Chronological train/test split
- Mean absolute error (MAE) and previous-close baseline comparison

## Requirements

- Python 3.11–3.13 recommended
- Internet connection
- VS Code or another code editor

## Windows setup (PowerShell)

```powershell
# 1. Open this project folder in VS Code, then open Terminal.

# 2. Create a virtual environment.
py -3.12 -m venv .venv

# 3. Activate it.
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this for the current terminal only:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Then activate again.

# 4. Upgrade pip and install dependencies.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 5. Start the dashboard.
python -m streamlit run stockvision_starter/app.py
```

The browser should open automatically. If it does not, visit http://localhost:8501.

## Stop the app

Return to the terminal and press `Ctrl+C`.

## Stock ticker examples

- `AAPL` — Apple
- `MSFT` — Microsoft
- `NVDA` — NVIDIA
- `TSLA` — Tesla
- `SHOP.TO` — Shopify (Toronto listing)
- `RY.TO` — Royal Bank of Canada (Toronto listing)

## Project structure

```text
stockvision/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── stockvision/
    ├── __init__.py
    ├── data.py
    ├── indicators.py
    └── model.py
```

## Important limitations

This is an educational experiment, not a trading system. Stock prices are noisy and difficult to forecast. A lower historical MAE does not establish that a model can make profitable trades. The model estimates the next available trading session, not necessarily the next calendar day.

`yfinance` is an open-source interface to Yahoo Finance data.
