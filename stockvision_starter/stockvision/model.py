import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


FEATURE_COLUMNS = [
    "Close",
    "Volume",
    "Return_1d",
    "SMA_5",
    "SMA_20",
    "SMA_50",
    "RSI_14",
]


def train_and_predict(data):
    """
    Train a next-session closing-price model.

    Rows remain chronological: earlier observations train the model and
    later observations are held out for testing. After evaluation, a fresh
    model is fitted on all labelled history to estimate the next session.
    """
    dataset = data.copy()

    # Each row's target is the NEXT trading session's close.
    dataset["Target"] = dataset["Close"].shift(-1)
    dataset = dataset.dropna(subset=FEATURE_COLUMNS + ["Target"])

    if len(dataset) < 120:
        raise ValueError("Please select a longer historical period. At least 120 usable observations are recommended.")

    X = dataset[FEATURE_COLUMNS]
    y = dataset["Target"]

    # Chronological split: first 80% for training, final 20% for testing.
    split_index = int(len(dataset) * 0.8)
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    evaluation_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, test_predictions)

    # Baseline: predict tomorrow's close will equal today's close.
    baseline_predictions = X_test["Close"]
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    # Refit using all known labelled rows before making the next-session estimate.
    final_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)

    latest_features = data[FEATURE_COLUMNS].iloc[[-1]]
    next_prediction = float(final_model.predict(latest_features)[0])

    return {
        "next_prediction": next_prediction,
        "mae": float(mae),
        "baseline_mae": float(baseline_mae),
        "test_count": len(y_test),
        "test_dates": X_test.index,
        "actual": y_test,
        "predicted": test_predictions,
    }
