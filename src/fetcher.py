import time 
import pandas as pd 
import yfinance as yf 
from pathlib import Path
from datetime import datetime
from src.bist30_tickers import BIST30_TICKERS

CACHE_DIR = Path("data/cache")
RAW_DIR   = Path("data/raw")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


# verileri cache'leyerek indirme fonksiyonu, eğer cache varsa onu kullanır, yoksa indirir ve cache'ler
def fetch_data(ticker , start , end):
    cache_file = CACHE_DIR / f"{ticker.replace('.','_')}.parquet"

    if cache_file.exists():
        print(f"Cache'den okunuyor: {ticker}")
        return pd.read_parquet(cache_file)
    
    print(f"İndiriliyor : {ticker}")

    df = yf.download(ticker , start = start, end = end , auto_adjust = True , progress = False)

    if df.empty:
        print(f"Veri gelmedi : {ticker}")
        return pd.DataFrame()
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df.index.name = "date"
    df.to_parquet(cache_file)
    return df


def fetch_all(start="2015-01-01", end=None):
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    data = {}
    failed_data = []

    for ticker in BIST30_TICKERS:
        df = fetch_data(ticker , start , end)
        if df.empty:
            failed_data.append(ticker)
        else:
            data[ticker] = df
        time.sleep(0.5)
    print(f"Tamamlandı → {len(data)} başarılı, {len(failed_data)} başarısız")
    if failed_data:
        print(f"Başarısız : {failed_data}")
    return data

if __name__ == "__main__":
    data = fetch_all()