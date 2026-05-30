import os
import joblib
import torch
from src.fetcher import fetch_all
from src.feature_engineering import process_all
from src.preprocessor import data_preprocess, FEATURES
import models.logistic_regression as lr
import models.random_forest as rf
import models.xgboost_model as xgb
import models.lightgbm_model as lgb
import models.lstm as lstm_model
import models.bilstm as bilstm_model

os.makedirs("models_saved", exist_ok=True)


# training pipeline modelleri eğitip kaydetme için 
CLASSICAL = {
    "lr":  lr,
    "rf":  rf,
    "xgb": xgb,
    "lgb": lgb,
}

def train_ticker(ticker, df):
    print(f"\n--- {ticker} ---")
    data = data_preprocess(df)

    # klasik modeller
    for name, module in CLASSICAL.items():
        print(f"{name} eğitiliyor...")
        model = module.train(data["X_train"], data["y_train"])
        joblib.dump(model, f"models_saved/{ticker.replace('.','_')}_{name}.pkl")
        print(f"Kaydedildi: {name}")

    # lstm
    print("lstm eğitiliyor...")
    X_train = data["X_train"].values if hasattr(data["X_train"], "values") else data["X_train"]
    X_val   = data["X_val"].values   if hasattr(data["X_val"],   "values") else data["X_val"]
    model   = lstm_model.train(X_train, data["y_train"], X_val, data["y_val"])
    torch.save(model.state_dict(), f"models_saved/{ticker.replace('.','_')}_lstm.pt")
    print("Kaydedildi: lstm")

    # bilstm
    print("bilstm eğitiliyor...")
    model = bilstm_model.train(X_train, data["y_train"], X_val, data["y_val"])
    torch.save(model.state_dict(), f"models_saved/{ticker.replace('.','_')}_bilstm.pt")
    print("Kaydedildi: bilstm")


if __name__ == "__main__":
    data      = fetch_all()
    processed = process_all(data)

    for ticker, df in processed.items():
        train_ticker(ticker, df)

    print("\nTüm modeller eğitildi!")