import pandas as pd


def add_indicators(data):
    """Create technical indicators from historical price data."""
    result = data.copy()

    # Moving averages smooth out short-term price fluctuations.
    result["SMA_5"] = result["Close"].rolling(window=5).mean()
    result["SMA_20"] = result["Close"].rolling(window=20).mean()
    result["SMA_50"] = result["Close"].rolling(window=50).mean()

    # Daily percentage return.
    result["Return_1d"] = result["Close"].pct_change()

    # RSI (Relative Strength Index), using a 14-session lookback.
    price_change = result["Close"].diff()
    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)
    average_gain = gains.rolling(window=14).mean()
    average_loss = losses.rolling(window=14).mean()

    relative_strength = average_gain / average_loss.replace(0, float("nan"))
    result["RSI_14"] = 100 - (100 / (1 + relative_strength))
    result["RSI_14"] = result["RSI_14"].fillna(50)

    return result
