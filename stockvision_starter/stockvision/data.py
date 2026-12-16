import yfinance as yf


def get_stock_data(ticker, period="2y"):
    """
    Download daily historical prices for one ticker.

    Returns a Pandas DataFrame with Date as its index and columns such as
    Open, High, Low, Close, and Volume.
    """
    stock = yf.Ticker(ticker)
    data = stock.history(period=period, interval="1d", auto_adjust=True)

    if data.empty:
        raise ValueError("No data was returned. Check that the ticker symbol exists.")

    # Keep only the columns used by this project.
    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"The downloaded data is missing columns: {missing_columns}")

    data = data[required_columns].copy()
    data = data.dropna()
    data = data[data["Close"] > 0]
    return data
