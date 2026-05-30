import joblib 
import pandas as pd 
from datetime import datetime
from src.fetcher import fetch_all
from src.feature_engineering import process_all
import models.lightgbm_model as lgb
from trading.signal import generate
from src.preprocessor import FEATURES

# her hisse için son satırdaki özellikleri alıp tahmin yapacak fonksiyon

def predict_ticker(ticker, df):
    X = df[FEATURES].values[-1].reshape(1, -1)
    path = f"models_saved/{ticker.replace('.','_')}_lgb.pkl"
    model = joblib.load(path)
    proba = lgb.predict_proba(model, X)[0]
    signal = generate(proba.reshape(1,), threshold=0.65)[0]
    return {
        "ticker":   ticker,
        "proba_up": round(float(proba), 4),
        "signal":   signal,
        "date":     datetime.today().strftime("%Y-%m-%d"),
    }

if __name__ == "__main__":
    data      = fetch_all()
    processed = process_all(data)

    rows = []
    for ticker, df in processed.items():
        try:
            result = predict_ticker(ticker, df)
            rows.append(result)
            print(f"{ticker:12} | {result['signal']:4} | {result['proba_up']:.4f}")
        except Exception as e:
            print(f"{ticker} hata: {e}")

    df_results = pd.DataFrame(rows)
    df_results.to_csv(f"results/predictions_{datetime.today().strftime('%Y%m%d')}.csv", index=False)
    print("\nSonuçlar kaydedildi!")