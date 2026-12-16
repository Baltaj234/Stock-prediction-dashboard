import streamlit as st
import plotly.graph_objects as go
from stockvision.data import get_stock_data
from stockvision.indicators import add_indicators
from stockvision.model import train_and_predict

st.set_page_config(page_title="StockVision", page_icon="📈", layout="wide")

st.title("📈 StockVision")
st.caption("Explore historical market data and experiment with a machine-learning model.")

with st.sidebar:
    st.header("Dashboard settings")
    ticker = st.text_input("Stock ticker", value="AAPL").strip().upper()
    period_label = st.selectbox("Historical period", ["1 year", "2 years", "5 years", "10 years"], index=1)
    period_map = {"1 year": "1y", "2 years": "2y", "5 years": "5y", "10 years": "10y"}
    period = period_map[period_label]
    st.info("Examples: AAPL, MSFT, NVDA, TSLA, SHOP.TO, RY.TO")
    run_button = st.button("Load stock", type="primary", use_container_width=True)

# Streamlit reruns the script when widgets change. This button gives the user
# an obvious way to request a fresh data load.
if "loaded_ticker" not in st.session_state:
    st.session_state.loaded_ticker = None
if run_button or st.session_state.loaded_ticker is None:
    st.session_state.loaded_ticker = ticker
    st.session_state.loaded_period = period

active_ticker = st.session_state.loaded_ticker
active_period = st.session_state.get("loaded_period", period)

if not active_ticker:
    st.warning("Enter a valid stock ticker.")
    st.stop()

try:
    with st.spinner(f"Downloading {active_ticker} market data..."):
        raw_data = get_stock_data(active_ticker, active_period)
except Exception as error:
    st.error(f"Could not retrieve data for {active_ticker}. Check the ticker and your internet connection.")
    st.caption(f"Technical details: {error}")
    st.stop()

if raw_data.empty or len(raw_data) < 100:
    st.error("Not enough historical data was returned. Try another ticker or a longer period.")
    st.stop()

data = add_indicators(raw_data)
latest = data.iloc[-1]
previous = data.iloc[-2]
change = latest["Close"] - previous["Close"]
change_pct = (change / previous["Close"]) * 100

st.subheader(f"{active_ticker} overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest adjusted close", f"${latest['Close']:,.2f}", f"{change_pct:+.2f}%")
c2.metric("Today's high", f"${latest['High']:,.2f}")
c3.metric("Today's low", f"${latest['Low']:,.2f}")
c4.metric("Trading volume", f"{latest['Volume']:,.0f}")

st.caption(f"Showing {len(data):,} trading sessions. Prices are adjusted by yfinance; data may be delayed or unavailable.")

st.subheader("Historical price")
show_sma = st.checkbox("Show 20-day and 50-day moving averages", value=True)
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=data.index, open=data["Open"], high=data["High"],
    low=data["Low"], close=data["Close"], name="Price"
))
if show_sma:
    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_20"], name="20-day average", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_50"], name="50-day average", line=dict(width=1.5)))
fig.update_layout(
    template="plotly_dark", height=520, xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h")
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Trading volume")
    volume_fig = go.Figure(go.Bar(x=data.index, y=data["Volume"], name="Volume"))
    volume_fig.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(volume_fig, use_container_width=True)
with right:
    st.subheader("Relative Strength Index (RSI)")
    rsi_fig = go.Figure(go.Scatter(x=data.index, y=data["RSI_14"], name="RSI"))
    rsi_fig.add_hline(y=70, line_dash="dash")
    rsi_fig.add_hline(y=30, line_dash="dash")
    rsi_fig.update_layout(template="plotly_dark", height=300, yaxis=dict(range=[0, 100]), margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(rsi_fig, use_container_width=True)

st.divider()
st.subheader("Machine-learning experiment")
st.write("The model learns relationships between recent price/volume indicators and the next trading session's closing price.")
with st.expander("What does the model learn?"):
    st.markdown("""
    - **Lagged prices:** recent closing prices from earlier sessions.
    - **Returns:** percentage changes over recent sessions.
    - **Moving averages:** average closing price over 5, 20 and 50 sessions.
    - **RSI:** a momentum indicator calculated from recent gains and losses.

    We keep the data in chronological order. Randomly shuffling stock data can accidentally train on the future and test on the past.
    """)

if st.button("Train model and estimate next close", type="primary"):
    with st.spinner("Training and evaluating the model..."):
        try:
            result = train_and_predict(data)
        except ValueError as error:
            st.error(str(error))
            st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated next close", f"${result['next_prediction']:,.2f}")
    m2.metric("Test MAE", f"${result['mae']:,.2f}")
    m3.metric("Naive baseline MAE", f"${result['baseline_mae']:,.2f}")

    st.caption(
        f"Model: Random Forest · Test observations: {result['test_count']} · "
        "The estimate is an educational model output, not a reliable forecast."
    )

    prediction_fig = go.Figure()
    prediction_fig.add_trace(go.Scatter(
        x=result["test_dates"], y=result["actual"], name="Actual close",
        line=dict(width=2)
    ))
    prediction_fig.add_trace(go.Scatter(
        x=result["test_dates"], y=result["predicted"], name="Model estimate",
        line=dict(width=2, dash="dash")
    ))
    prediction_fig.update_layout(
        template="plotly_dark", height=420,
        title="Historical test period: actual vs model estimates",
        margin=dict(l=10, r=10, t=50, b=10)
    )
    st.plotly_chart(prediction_fig, use_container_width=True)

    if result["mae"] < result["baseline_mae"]:
        st.success("On this test period, the model had lower average error than the simple previous-close baseline.")
    else:
        st.warning("On this test period, the model did not beat the simple previous-close baseline. This is useful information, not a bug.")

    st.subheader("How to interpret the result")
    st.write(
        f"The model's average absolute error on the held-out test period was ${result['mae']:,.2f}. "
        f"The simple baseline's average error was ${result['baseline_mae']:,.2f}. "
        "MAE is measured in dollars and does not tell you whether a model is profitable."
    )

st.divider()
st.subheader("Recent market data")
st.dataframe(data.tail(15).sort_index(ascending=False), use_container_width=True)

st.caption("Educational project only. Not investment advice. Market data is provided by Yahoo Finance through yfinance.")
