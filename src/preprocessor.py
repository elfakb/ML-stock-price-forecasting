import numpy as np 
import pandas as pd
from sklearn.preprocessing import StandardScaler


# feature'ları ve target'ları tanımlıyoruz, ayrıca train-val-test split ve scaling işlemlerini yapacak fonksiyonlar oluşturuyoruz
FEATURES = [
    "open", "high", "low", "close", "volume",
    "ema_20", "ema_50",
        "rsi", "macd", "macd_signal",
        "bb_upper", "bb_lower", "bb_width",
        "atr", "volume_ratio",
    ]

TARGETS = ["target_1d", "target_5d"] # hedef 1 gün ve 5 gün sonrası fiyat hareketi

def split_data(df , train = 0.7, val = 0.15):
    n = len(df)
    t = int(n * train)
    v = int(n * (train + val))


    # train : %70 , validation : %15 , test : %15 olacak şekilde bölüyoruz
    return df.iloc[:t] , df.iloc[t:v] , df.iloc[v:]


# tğm veriyi scaler ile ölçeklendiriyoruz
def scale_data(train , val , test):
    sc = StandardScaler()

    train_scaled = train.copy()
    val_scaled   = val.copy()
    test_scaled  = test.copy()

    train_scaled[FEATURES ]= sc.fit_transform(train[FEATURES])
    val_scaled[FEATURES]   = sc.transform(val[FEATURES])
    test_scaled[FEATURES]  = sc.transform(test[FEATURES])

    return train_scaled , val_scaled , test_scaled 

def get_X_y(df: pd.DataFrame, target: str):
    X = df[FEATURES]   # .values kaldır
    y = df[target].values
    return X, y

def data_preprocess(df , target = "target_1d"):
    train , val , test = split_data(df)
    train , val , test = scale_data(train , val , test)

    X_train , y_train = get_X_y(train , target)
    X_val   , y_val   = get_X_y(val   , target)
    X_test  , y_test  = get_X_y(test  , target)

    return {
        "X_train" : X_train, "y_train" : y_train,
        "X_val"   : X_val,   "y_val"   : y_val,
        "X_test"  : X_test,  "y_test"  : y_test,
    }

if __name__ == "__main__":
    from src.fetcher import fetch_all
    from src.feature_engineering import process_all

    data      = fetch_all()
    processed = process_all(data)
    result    = data_preprocess(processed["THYAO.IS"])

    print("X_train:", result["X_train"].shape)
    print("X_val:  ", result["X_val"].shape)
    print("X_test: ", result["X_test"].shape)
