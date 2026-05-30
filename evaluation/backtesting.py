import numpy as np
import pandas as pd
from evaluation.metrics import financial_report
from src.preprocessor import data_preprocess, FEATURES
import joblib

"""ML modeliyle “yarın artar mı / düşer mi?” tahmini yapıp bunun üzerinden strateji performansı ölçüyor."""
 

# daha önce eğitilmiş modeli yükleyip, tahmin yaparak stratejinin performansını ölçer
# 1- modeli models_saved klasöründen alır 
# 2 - featureları alır
def run(df, ticker, model_name, threshold=0.65):
    model  = joblib.load(f"models_saved/{ticker.replace('.','_')}_{model_name}.pkl")
    X      = df[FEATURES].values # 2 - featureları alır
    proba  = model.predict_proba(X)[:, 1] # 3- model ile tahmin yapar, artma olasılığını alır
    preds  = np.where(proba > threshold, 1,
             np.where(proba < (1 - threshold), -1, 0)) # 4- sinyal üretir: 1 (artar), -1 (düşer), 0 (belirsiz)

    df = df.copy()
    df["pred"]     = preds
    df["returns"]  = df["close"].pct_change().shift(-1) # getirileri hesaplar, bir sonraki günün kapanış fiyatına göre
    df["strategy"] = df["returns"] * df["pred"] # stratejinin getirisi, sinyal ile gerçek getirinin çarpımı olarak hesaplanır

    n_trades = (preds != 0).sum()
    print(f"  {model_name} | işlem: {n_trades} | ", end="")
    financial_report(df["strategy"].dropna()) # performnası için risk ve getiri raporu verir : sharpe, max drawdown, total return  metrikler
    return df

# 1 - walk_forward fonksiyonu, zaman serisi verisi üzerinde kayar pencere (walk-forward) yöntemiyle model eğitimi ve tahmin yapar.
def walk_forward(df, train_fn, predict_fn, window=252, step=21):
    all_preds  = []
    all_actual = []

    for start in range(0, len(df) - window, step):
        train = df.iloc[start:start + window] # 1- her adımda, belirli bir pencere boyutunda (örneğin, 252 gün) eğitim verisi oluşturur
        test  = df.iloc[start + window:start + window + step] # 2- eğitim verisi oluşturduktan sonra, bir sonraki adımda test verisi oluşturur (örneğin, 21 gün)= 1 ay 21 gün 

        data  = data_preprocess(train) # 3- eğitim verisini data_preprocess fonksiyonuyla hazırlar 
        model = train_fn(data["X_train"], data["y_train"]) # modeli eğitir (train_fn fonksiyonunu kullanarak)
        preds = predict_fn(model, test[FEATURES].values) # 4- eğitilmiş modeli kullanarak test verisi üzerinde tahmin yapar (predict_fn fonksiyonunu kullanarak)

        all_preds.extend(preds)
        all_actual.extend(test["target_1d"].values[:len(preds)])
        print(f"Window {start} → {start + window} tamamlandı")

    return np.array(all_preds), np.array(all_actual)


if __name__ == "__main__":
    from src.fetcher import fetch_all
    from src.feature_engineering import process_all

    data      = fetch_all()
    processed = process_all(data)

    MODELS = ["rf", "xgb", "lgb"]

    for ticker, df in processed.items():
        df_6m = df.iloc[-126:]
        print(f"\n========== {ticker} ==========")
        for model_name in MODELS:
            try:
                run(df_6m, ticker, model_name=model_name)
            except Exception as e:
                print(f"  {model_name} hata: {e}")