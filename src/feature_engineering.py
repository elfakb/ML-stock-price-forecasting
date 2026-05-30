import pandas as pd 
import numpy as np
from src.fetcher import fetch_all
"""
def add_features(df):
    df = df.copy()

    # trend indikatörleri: sma  ve ema 
    df["sma_20"] = df["Close"].rolling(window=20).mean()
    df["sma_50"] = df["Close"].rolling(window=50).mean

    df["ema_20"] = df["Close"].ewm(span = 20 , adjust = False).mean()
    df["ema_50"] = df["Close"].ewm(span = 50 , adjust = False).mean()

    # rsi: relative strength index hesaplama nedir ? herhangi bir zaman diliminde fiyatın ne kadar yükseldiğini ve ne kadar düştüğünü ölçen bir momentum indikatörüdür. genellikle 14 günlük periyot kullanılır.
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # macd: moving average convergence divergence hesaplama :12 ve 26 günlük ema arasındaki farkı gösteren bir trend indikatörüdür
    ema_12 = df["Close"].ewm(span = 12 , adjust = False).mean()
    ema_26 = df["Close"].ewm(span = 26 , adjust= False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # bollinger bands : fiyatın hareketli ortalamasının üstünde ve altında iki standart sapma çizgisi çizen bir indikatördür. genellikle 20 günlük periyot ve 2 standart sapma kullanılır.
    mid = df["Close"].rolling(5).mean()
    std = df["Close"].rolling(5).std(ddof=0)
    df["bb_upper"] = mid + 2*std
    df["bb_lower"] = mid - 2*std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / mid * 100


    # atr : average true range hesaplama : fiyatın volatilitesini ölçen bir indikatördür. genellikle 14 günlük periyot kullanılır.
    h_l = df["high"] - df["low"]
    hpc = (df["high"] - df["close"].shift(1)).abs()
    lpc = (df["low"]  - df["close"].shift(1)).abs()
    tr  = pd.concat([h_l, hpc, lpc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(com=13, adjust=False).mean()


    # hacim indikatörleri : volume ma20 ve volume ratio
    df["volume_ma20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma20"]

        # --- Hedef değişkenler ---
    df["target_1d"] = (df["close"].shift(-1) > df["close"]).astype(int)
    df["target_5d"] = (df["close"].shift(-5) > df["close"]).astype(int)

    df.dropna(inplace=True)
    return df"""

def add_features(df):
    df = df.copy()

    df["sma_20"] = df["close"].rolling(window=20).mean()
    df["sma_50"] = df["close"].rolling(window=50).mean()  # burada .mean() eksikti

    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta    = df["close"].diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs       = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    ema_12          = df["close"].ewm(span=12, adjust=False).mean()
    ema_26          = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]      = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    mid            = df["close"].rolling(5).mean()
    std            = df["close"].rolling(5).std(ddof=0)
    df["bb_upper"] = mid + 2*std
    df["bb_lower"] = mid - 2*std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / mid * 100

    h_l        = df["high"] - df["low"]
    hpc        = (df["high"] - df["close"].shift(1)).abs()
    lpc        = (df["low"]  - df["close"].shift(1)).abs()
    tr         = pd.concat([h_l, hpc, lpc], axis=1).max(axis=1)
    df["atr"]  = tr.ewm(com=13, adjust=False).mean()

    df["volume_ma20"]  = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma20"]

    # yeni — en az %1 hareket olsun
    df["target_1d"] = (df["close"].shift(-1) > df["close"]).astype(int)
    df["target_5d"] = (df["close"].shift(-5) > df["close"]).astype(int)
    # fiyat bazlı getiri feature'ları
    df["return_1d"] = df["close"].pct_change(1)
    df["return_5d"] = df["close"].pct_change(5)
    df["return_20d"] = df["close"].pct_change(20)

    # volatilite
    df["volatility_10d"] = df["return_1d"].rolling(10).std()
    df["volatility_20d"] = df["return_1d"].rolling(20).std()

    # fiyat momentum
    df["momentum_10d"] = df["close"] / df["close"].shift(10) - 1
    df["momentum_20d"] = df["close"] / df["close"].shift(20) - 1

    df.dropna(inplace=True)
    return df


def process_all(data):
    processed = {}
    for ticker, df in data.items():
        print(f"Feature üretiliyor: {ticker}")
        processed[ticker] = add_features(df)
    return processed

if __name__ == "__main__":
    data = fetch_all()
    processed = process_all(data)
    print(processed["THYAO.IS"].tail())
    