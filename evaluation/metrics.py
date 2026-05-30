import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# burda classification_report fonksiyonu, gerçek ve tahmin edilen sınıf etiketlerini alır ve doğruluk, kesinlik, geri çağırma ve F1 skoru gibi temel sınıflandırma metriklerini hesaplar ve yazdırır.

def classification_report(y_true, y_pred):
    results = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
    }
    for k, v in results.items():
        print(f"{k:12}: {v:.4f}")
    return results

# risk metriği sharpe oranı, bir yatırımın riskine göre düzeltilmiş getirisini ölçen bir finansal metriktir.Sharpe oranı ne kadar yüksekse, yatırımın riskine göre düzeltilmiş getirisi o kadar iyidir.
def sharpe_ratio(returns, risk_free=0.0):
    excess = returns - risk_free
    return excess.mean() / excess.std() if excess.std() != 0 else 0.0

# max_drawdown, bir yatırımın belirli bir dönemdeki en yüksek değerinden en düşük değerine kadar olan düşüşü ölçen bir finansal metriktir. Max drawdown ne kadar düşükse, yatırımın en kötü performansı o kadar iyidir.
def max_drawdown(equity_curve):
    peak = np.maximum.accumulate(equity_curve)
    dd   = (equity_curve - peak) / peak
    return dd.min()


def financial_report(returns):
    equity = (1 + returns).cumprod()
    print(f"{'sharpe':12}: {sharpe_ratio(returns):.4f}")
    print(f"{'max_drawdown':12}: {max_drawdown(equity.values):.4f}")
    print(f"{'total_return':12}: {equity.iloc[-1] - 1:.4f}")


if __name__ == "__main__":
    from src.fetcher import fetch_all
    from src.feature_engineering import process_all
    from src.preprocessor import data_preprocess

    data      = fetch_all()
    processed = process_all(data)

    for ticker, df in processed.items():
        print(f"\n========== {ticker} ==========")
        data_split = data_preprocess(df)

        for name in ["lr", "rf", "xgb", "lgb"]:
            print(f"\n  --- {name} ---")
            model = joblib.load(f"models_saved/{ticker.replace('.','_')}_{name}.pkl")
            preds = model.predict(data_split["X_test"])
            classification_report(data_split["y_test"], preds)