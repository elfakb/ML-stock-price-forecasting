from fastapi import FastAPI, HTTPException
from src.fetcher import fetch_data
from src.feature_engineering import add_features
from src.preprocessor import data_preprocess, FEATURES
from src.bist30_tickers import BIST30_TICKERS, BIST30_NAMES
import models.logistic_regression as lr
import models.random_forest as rf
import models.xgboost_model as xgb
import models.lightgbm_model as lgb
import joblib
from datetime import datetime

app = FastAPI(title="BIST30 Trading API")

MODELS = {
    "lr":  lr,
    "rf":  rf,
    "xgb": xgb,
    "lgb": lgb,
}


def load_model(ticker: str, model_name: str):
    path = f"models_saved/{ticker.replace('.','_')}_{model_name}.pkl"
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model bulunamadı: {path}")


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now().isoformat()}


@app.get("/predict/all")
def predict_all(model_name: str = "lgb"):
    results = {}
    for ticker in BIST30_TICKERS:
        try:
            results[ticker] = predict(ticker, model_name=model_name)
        except Exception as e:
            results[ticker] = {"error": str(e)}
    return results


@app.get("/predict/{ticker}")
def predict(ticker: str, horizon: int = 1, model_name: str = "lgb"):
    if model_name not in MODELS:
        raise HTTPException(status_code=400, detail=f"Geçersiz model: {model_name}. Seçenekler: {list(MODELS.keys())}")

    df    = fetch_data(ticker, start="2015-01-01", end=datetime.today().strftime("%Y-%m-%d"))
    df    = add_features(df)
    X     = df[FEATURES].values[-1].reshape(1, -1)
    model = load_model(ticker, model_name)
    proba = MODELS[model_name].predict_proba(model, X)[0]

    return {
        "ticker":     ticker,
        "model":      model_name,
        "horizon":    horizon,
        "proba_up":   round(float(proba), 4),
        "signal":     "BUY" if proba > 0.65 else "SELL" if proba < 0.35 else "HOLD",
    }