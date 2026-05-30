import streamlit as st
import pandas as pd
import requests
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API = "http://localhost:8000"

from src.bist30_tickers import BIST30_TICKERS, BIST30_NAMES

MODELS = {
    "lgb": "LightGBM",
    "rf":  "Random Forest",
    "xgb": "XGBoost",
}

SIGNAL_COLORS = {
    "BUY":  "🟢",
    "SELL": "🔴",
    "HOLD": "🟡",
}

st.set_page_config(page_title="BIST30 Stock Price Direction Prediction Dashboard", layout="wide")
st.title("📈 BIST30 Stock Price Direction Prediction Dashboard")

tab1, tab2 = st.tabs(["Tek Hisse", "Tüm Hisseler"])

with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        ticker = st.selectbox("Hisse seç", BIST30_TICKERS,
                              format_func=lambda x: f"{BIST30_NAMES[x]} ({x})")
    with col2:
        horizon = st.radio("Tahmin ufku", [1, 5], horizontal=True)
    with col3:
        model_name = st.selectbox("Model", list(MODELS.keys()),
                                  format_func=lambda x: MODELS[x])

    if st.button("Tahmin Et", type="primary"):
        with st.spinner("Tahmin hesaplanıyor..."):
            res = requests.get(
                f"{API}/predict/{ticker}?horizon={horizon}&model_name={model_name}"
            ).json()

        signal = res["signal"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sinyal",          f"{SIGNAL_COLORS[signal]} {signal}")
        c2.metric("Artma İhtimali", f"{res['proba_up']*100:.1f}%")
        c3.metric("Model",           MODELS[model_name])
        c4.metric("Tahmin süresi",     f"{horizon} gün")


with tab2:
    model_name2 = st.selectbox("Model", list(MODELS.keys()),
                                format_func=lambda x: MODELS[x],
                                key="model2")

    if st.button("Tümünü Tara", type="primary"):
        with st.spinner("Tüm hisseler taranıyor..."):
            res = requests.get(f"{API}/predict/all?model_name={model_name2}").json()

        rows = []
        for t, data in res.items():
            if "error" not in data:
                rows.append({
                    "Hisse":   t,
                    "Şirket":  BIST30_NAMES[t],
                    "Sinyal":  f"{SIGNAL_COLORS[data['signal']]} {data['signal']}",
                    "İhtimal": f"{data['proba_up']*100:.1f}%",
                    "Model":   MODELS[model_name2],
                })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        buy  = sum(1 for r in rows if "BUY"  in r["Sinyal"])
        sell = sum(1 for r in rows if "SELL" in r["Sinyal"])
        hold = sum(1 for r in rows if "HOLD" in r["Sinyal"])

        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 BUY",  buy)
        c2.metric("🔴 SELL", sell)
        c3.metric("🟡 HOLD", hold)