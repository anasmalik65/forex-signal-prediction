# ============================================
# 📈 FOREX SIGNAL DASHBOARD (LSTM + Streamlit)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from joblib import load
import os

# ==============================
# 🔑 CONFIG
# ==============================
st.set_page_config(page_title="Forex LSTM Dashboard", layout="wide")

API_KEY = "your_api_key"
SYMBOL = "EUR/USD"
INTERVAL = "5min"
OUTPUTSIZE = 150

ATR_MULT_TP = 1.5
ATR_MULT_SL = 1.0

# ==============================
# 📦 LOAD MODELS
# ==============================
@st.cache_resource
def load_models():
    feat_model = load_model("feature_predictor_nn.h5", compile=False)
    feat_scaler_X, feat_scaler_y = load("feature_scalers.joblib")

    rsi_model = load_model("rsi_predictor_v3.keras", compile=False)
    rsi_scaler_X, rsi_scaler_y = load("rsi_scalers_v3.joblib")

    signal_model = load_model("forex_lstm_model.h5", compile=False)
    signal_classes = ["Buy", "Sell", "Hold"]
    return feat_model, feat_scaler_X, feat_scaler_y, rsi_model, rsi_scaler_X, rsi_scaler_y, signal_model, signal_classes

feat_model, feat_scaler_X, feat_scaler_y, rsi_model, rsi_scaler_X, rsi_scaler_y, signal_model, signal_classes = load_models()

# ==============================
# 🕒 FETCH LIVE DATA
# ==============================
def fetch_live_ohlc(symbol=SYMBOL, interval=INTERVAL, n=OUTPUTSIZE):
    url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval={interval}&outputsize={n}&apikey={API_KEY}"
    r = requests.get(url)
    data = r.json()

    if "values" not in data:
        st.error(f"API Error: {data}")
        return pd.DataFrame()

    df = pd.DataFrame(data["values"])
    df = df.rename(columns={
        "datetime": "UTC", "open": "Open", "high": "High",
        "low": "Low", "close": "Close"
    })
    df = df.astype({"Open": float, "High": float, "Low": float, "Close": float})
    df = df.sort_values("UTC").reset_index(drop=True)
    return df


# ==============================
# 🧮 BUILD INDICATORS
# ==============================
def build_indicators(df):
    base_cols = ['High', 'Low', 'Close']
    for lag in range(1, 11):
        for col in base_cols:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    df = df.dropna().reset_index(drop=True)

    # RSI prediction
    X_rsi = df[[c for c in df.columns if c in base_cols or "lag" in c]].values
    X_rsi_scaled = rsi_scaler_X.transform(X_rsi)
    rsi_pred_scaled = rsi_model.predict(X_rsi_scaled)
    rsi_pred = rsi_scaler_y.inverse_transform(rsi_pred_scaled).flatten()
    df["RSI"] = rsi_pred

    # Feature model prediction
    X_feat = df[[c for c in df.columns if c in base_cols or "lag" in c]].values
    X_feat_scaled = feat_scaler_X.transform(X_feat)
    feat_pred_scaled = feat_model.predict(X_feat_scaled)
    feat_pred = feat_scaler_y.inverse_transform(feat_pred_scaled)

    feat_columns = ["EMA_10", "EMA_50", "ATR", "Support", "Resistance"]
    df[feat_columns] = feat_pred[:, :len(feat_columns)]

    # Sanity fix: normalize ATR if scale is too large
    if df["ATR"].mean() > 0.05:  # unrealistically large
        df["ATR"] = df["ATR"] / 100.0

    df["Rate"] = df["Close"]
    df["Daily_Range"] = df["High"] - df["Low"]
    return df


# ==============================
# 🤖 PREDICT SIGNAL
# ==============================
def predict_signal(df):
    cols = [
        "Rate", "High", "Low", "Daily_Range", "Close",
        "EMA_10", "EMA_50", "RSI", "ATR", "Support", "Resistance"
    ]

    X = df[cols].values[-20:].reshape(1, 20, len(cols))
    signal_pred = signal_model.predict(X)
    label = signal_classes[np.argmax(signal_pred)]
    confidence = signal_pred.max()

    latest = df.iloc[-1]
    entry = latest["Close"]
    atr = latest["ATR"]

    # Clamp ATR to avoid absurd values
    if atr > 0.05:
        atr = atr / 100

    if label == "Buy":
        tp = entry + atr * ATR_MULT_TP
        sl = entry - atr * ATR_MULT_SL
    elif label == "Sell":
        tp = entry - atr * ATR_MULT_TP
        sl = entry + atr * ATR_MULT_SL
    else:
        tp = sl = np.nan

    return {
        "Time": latest["UTC"],
        "Signal": label,
        "Confidence": confidence,
        "Entry_Price": entry,
        "TP": tp,
        "SL": sl,
        "ATR": atr
    }


# ==============================
# 💾 LOG SIGNALS
# ==============================
def log_signal(result):
    log_path = "signal_log.csv"
    df_log = pd.DataFrame([result])
    if os.path.exists(log_path):
        df_old = pd.read_csv(log_path)
        df_log = pd.concat([df_old, df_log]).tail(100)
    df_log.to_csv(log_path, index=False)


# ==============================
# 🎨 STREAMLIT DASHBOARD UI
# ==============================
st.title("💹 Live Forex Signal Dashboard (LSTM)")
st.markdown("**EUR/USD | Interval: 5min | Source: TwelveData API**")

refresh = st.button("🔄 Refresh Now")

if refresh:
    df_live = fetch_live_ohlc()
    if not df_live.empty:
        df_live = build_indicators(df_live)
        result = predict_signal(df_live)
        log_signal(result)

        st.subheader("📊 Latest Signal")
        col1, col2, col3 = st.columns(3)
        col1.metric("Signal", result["Signal"])
        col2.metric("Confidence", f"{result['Confidence']*100:.2f}%")
        col3.metric("Entry Price", f"{result['Entry_Price']:.5f}")

        if result["Signal"] != "Hold":
            st.metric("🎯 Take Profit (TP)", f"{result['TP']:.5f}")
            st.metric("🛑 Stop Loss (SL)", f"{result['SL']:.5f}")
            st.caption(f"ATR Used: {result['ATR']:.5f}")

        # --- Chart ---
        fig = go.Figure(data=[
            go.Candlestick(
                x=df_live["UTC"],
                open=df_live["Open"], high=df_live["High"],
                low=df_live["Low"], close=df_live["Close"],
                name="Price"
            )
        ])

        if result["Signal"] != "Hold":
            fig.add_hline(y=result["Entry_Price"], line_color="yellow", line_dash="dash", annotation_text="Entry")
            fig.add_hline(y=result["TP"], line_color="green", line_dash="dot", annotation_text="TP")
            fig.add_hline(y=result["SL"], line_color="red", line_dash="dot", annotation_text="SL")

        fig.update_layout(title="EUR/USD Live Price with Signals", xaxis_rangeslider_visible=False, height=600)
        st.plotly_chart(fig, use_container_width=True)

        # --- Trade Summary ---
        st.markdown(f"""
        ### 🧾 Trade Summary  
        **Signal:** {result['Signal']}  
        **Entry:** {result['Entry_Price']:.5f}  
        **TP:** {result['TP']:.5f}  
        **SL:** {result['SL']:.5f}  
        **Distance:** ±{abs(result['TP'] - result['SL']):.5f}  
        **ATR (normalized):** {result['ATR']:.5f}
        """)

        st.write("🕒 Last Updated:", result["Time"])
    else:
        st.error("Failed to fetch live data. Try again later.")

else:
    st.info("Click **Refresh Now** to fetch live data and generate signals.")

