# BIST 30 Stock Price Direction Prediction System

## Project Overview

This project is an end-to-end machine learning system that predicts the price direction of 30 stocks in the BIST 30 index of Borsa Istanbul. Technical indicators are computed on daily OHLCV data from 2015 to present, 6 different models are trained, and results are served via a REST API and a Streamlit dashboard.

---

## Data Collection and Caching

Data is fetched in daily OHLCV (Open, High, Low, Close, Volume) format from 2015 to present using the yfinance library. A cache file is created for each ticker at `data/cache/TICKER_IS.parquet`. Parquet was chosen over CSV for significantly faster reads and smaller file sizes. On the first run, data is downloaded from the internet and saved to disk; on subsequent runs it is read directly from the cache.

---

## Feature Engineering

A total of 22 technical indicators are computed.

**Trend:** SMA20, SMA50, EMA20, EMA50 — measure the general direction of price. Price above EMA20 signals an uptrend; below signals a downtrend.

**Momentum:** RSI(14), MACD, MACD Signal, Momentum 10d and 20d — RSI above 70 indicates overbought, below 30 oversold. MACD generates buy/sell signals from the crossover of two EMAs.

**Volatility:** Bollinger Bands (upper, lower, width), ATR(14), Volatility 10d and 20d — ATR measures the magnitude of daily price movement; high ATR signals high volatility.

**Volume:** Volume MA20 and Volume Ratio — volume above average signals a strong move; below average signals a weak one.

**Returns:** Return 1d, 5d, 20d — allow the model to learn from past price movements.

**Target variables:** `target_1d` indicates whether tomorrow's close is higher than today's (1 = up, 0 = down); `target_5d` does the same for 5 days ahead.

---

## Preprocessing

Data is split into 70% train, 15% validation, and 15% test sets. StandardScaler is fit only on the training set; validation and test sets receive only a transform.

---

## Models

**Classical ML models:** Logistic Regression, Random Forest, XGBoost, and LightGBM are trained.

**Deep learning models:** LSTM and BiLSTM.

**Evaluation metrics:** Accuracy, Precision, Recall, and F1.

---

## Accuracy Results

| Ticker | LR | RF | XGB | LGB | Best |
|---|---|---|---|---|---|
| AKBNK | 0.51 | 0.52 | 0.53 | 0.54 | LGB |
| ASELS | 0.54 | 0.51 | 0.54 | 0.53 | LR/XGB |
| BIMAS | 0.50 | 0.51 | 0.49 | 0.52 | LGB |
| DSTKF | 0.55 | 0.40 | 0.40 | 0.40 | LR |
| EKGYO | 0.53 | 0.52 | 0.53 | 0.53 | LR/XGB/LGB |
| ENKAI | 0.50 | 0.50 | 0.49 | 0.48 | LR |
| EREGL | 0.50 | 0.51 | 0.48 | 0.49 | RF |
| FROTO | 0.48 | 0.46 | 0.44 | 0.45 | LR |
| GARAN | 0.49 | 0.50 | 0.51 | 0.49 | XGB |
| GUBRF | 0.52 | 0.52 | 0.51 | 0.51 | LR/RF |
| HEKTS | 0.53 | 0.46 | 0.50 | 0.49 | LR |
| ISCTR | 0.50 | 0.54 | 0.50 | 0.50 | RF |
| KCHOL | 0.50 | 0.50 | 0.50 | 0.48 | LR/RF/XGB |
| ODAS | 0.47 | 0.50 | 0.52 | 0.50 | XGB |
| PETKM | 0.52 | 0.53 | 0.53 | 0.51 | RF/XGB |
| PGSUS | 0.47 | 0.48 | 0.46 | 0.47 | RF |
| SAHOL | 0.47 | 0.51 | 0.47 | 0.47 | RF |
| SISE | 0.50 | 0.49 | 0.49 | 0.49 | LR |
| SOKM | 0.46 | 0.57 | 0.52 | 0.49 | RF |
| TAVHL | 0.50 | 0.48 | 0.50 | 0.51 | LGB |
| TCELL | 0.47 | 0.52 | 0.52 | 0.47 | RF/XGB |
| THYAO | 0.49 | 0.49 | 0.50 | 0.48 | XGB |
| TOASO | 0.49 | 0.52 | 0.51 | 0.50 | RF |
| TTKOM | 0.51 | 0.50 | 0.53 | 0.51 | XGB |
| TUPRS | 0.48 | 0.48 | 0.52 | 0.49 | XGB |
| VESTL | 0.47 | 0.48 | 0.47 | 0.46 | RF |
| YKBNK | 0.49 | 0.50 | 0.54 | 0.49 | XGB |
| DOHOL | 0.51 | 0.49 | 0.50 | 0.50 | LR |
| ARCLK | 0.46 | 0.47 | 0.46 | 0.47 | RF/LGB |
| **Average** | **0.499** | **0.499** | **0.502** | **0.497** | — |

---

## Backtesting

Backtesting measures how much the model would have earned or lost in a real trading strategy. The model generates predictions on the test set; a probability above 0.65 triggers a BUY signal, below 0.35 a SELL, and anything in between a HOLD. Three financial metrics are used: Sharpe Ratio (return per unit of risk; above 0.5 is considered acceptable), Max Drawdown (maximum loss during the worst period), and Total Return.

**Top performers over the last 6 months (LGB, threshold = 0.65):**

| Ticker | Model | Return | Sharpe |
|---|---|---|---|
| TAVHL | LGB | +36% | 0.22 |
| PGSUS | LGB | +23% | 0.11 |
| PGSUS | RF | +22% | 0.15 |
| AKBNK | XGB | +17% | 0.17 |
| SISE | XGB | +31% | 0.10 |
| THYAO | LGB | +13% | 0.06 |
| SAHOL | LGB | +10% | 0.09 |

---

## API and Dashboard

**FastAPI** — `GET /predict/{ticker}` returns a prediction for a single ticker with an optional model selection (example: `/predict/THYAO.IS?model_name=lgb&horizon=1`). `GET /predict/all` generates predictions for all 30 tickers simultaneously. The response includes the ticker, model name, horizon, probability of an upward move, and the signal (BUY/SELL/HOLD). The server is started with `uvicorn api.main:app --reload` and Swagger UI is available at `localhost:8000/docs`.

**Streamlit dashboard** — The Single Ticker tab lets the user select a ticker, model, and prediction horizon to get a signal and probability. The All Tickers tab scans all 30 tickers at once and displays the BUY/SELL/HOLD breakdown in a table. Launched with `streamlit run dashboard/app.py`.

---

## Model Persistence

Classical ML models are saved with joblib in `.pkl` format; LSTM and BiLSTM models are saved with PyTorch in `.pt` format. A total of 174 model files (29 tickers × 6 models) are stored in the `models_saved/` directory after the training scripts complete.

---

## Setup

```bash
git clone <repo_url>
cd bist30-prediction
pip install -r requirements.txt

# Fetch data and train models
python -m src.fetcher
python -m src.feature_engineering
python -m scripts.run_prediction   
python -m scripts.run_training  
python -m evaluation.metrics    

python -m evaluation.backtesting

# Start the API
uvicorn api.main:app --reload

# Launch the dashboard
streamlit run dashboard/app.py
```

## DEMO


https://github.com/user-attachments/assets/a8b9dda1-61b1-46d6-8274-7f712fb97db5



# BIST 30 Hisse Senedi Tahmin Sistemi

## Proje Özeti

Bu proje, Borsa İstanbul'daki BIST 30 endeksini oluşturan 30 hisse senedi için makine öğrenmesi ve derin öğrenme modelleri kullanarak fiyat yönü tahmini yapan uçtan uca bir sistemdir. 2015'ten bugüne günlük OHLCV verisi üzerinde teknik indikatörler hesaplanmış, 6 farklı model eğitilmiş ve sonuçlar bir REST API ile Streamlit dashboard üzerinden sunulmuştur.

---

## Veri Toplama ve Cache Sistemi

Veriler yfinance kütüphanesi aracılığıyla 2015'ten bugüne günlük OHLCV (Open, High, Low, Close, Volume) formatında çekilmiştir. Her hisse için `data/cache/TICKER_IS.parquet` formatında cache dosyası oluşturulur. Parquet formatı CSV'ye kıyasla çok daha hızlı okuma ve daha küçük dosya boyutu sağladığı için tercih edilmiştir. İlk çalıştırmada veriler internetten indirilip diske kaydedilir sonraki çalıştırmalarda doğrudan diskten okunur.

---

## Feature Engineering

Toplam 22 teknik indikatör hesaplanmıştır.

**Trend:** SMA20, SMA50, EMA20, EMA50 — fiyatın genel yönünü ölçer. Fiyat EMA20 üzerindeyse yükseliş, altındaysa düşüş trendi sinyali verir.

**Momentum:** RSI(14), MACD, MACD Signal, Momentum 10d ve 20d — RSI 70 üzeri aşırı alım, 30 altı aşırı satım bölgesidir. MACD iki EMA'nın kesişiminden alım/satım sinyali üretir.

**Volatilite:** Bollinger Bands (üst bant, alt bant, genişlik), ATR(14), Volatility 10d ve 20d — ATR günlük hareketin büyüklüğünü ölçer; yüksek ATR yüksek volatiliteye işaret eder.

**Hacim:** Volume MA20 ve Volume Ratio — hacim ortalamanın üzerindeyse güçlü hareket, altındaysa zayıf hareket sinyali.

**Getiri:** Return 1d, 5d, 20d — modelin geçmiş fiyat hareketini öğrenmesini sağlar.

**Hedef değişkenler:** `target_1d` yarınki kapanışın bugünden yüksek olup olmadığını (1=yukarı, 0=aşağı), `target_5d` ise 5 gün sonrasını tahmin eder.

---

## Preprocessing

Veri %70 train, %15 validasyon, %15 test olarak bölünmüştür. StandardScaler yalnızca train verisine fit edilmiş, val ve test setlerine sadece transform uygulanmıştır.

---

## Modeller

**Klasik ML modelleri:** Logistic Regression , Random Forest , XGBoost ve LightGBM eğitilmiştir.

**Derin öğrenme modelleri:** LSTM ve  BiLSTM 

**Değerlendirme metrikleri:** Accuracy, Precision, Recall ve F1 kullanılmıştır.

---

## Accuracy Sonuçları

| Hisse | LR | RF | XGB | LGB | En İyi |
|---|---|---|---|---|---|
| AKBNK | 0.51 | 0.52 | 0.53 | 0.54 | LGB |
| ASELS | 0.54 | 0.51 | 0.54 | 0.53 | LR/XGB |
| BIMAS | 0.50 | 0.51 | 0.49 | 0.52 | LGB |
| DSTKF | 0.55 | 0.40 | 0.40 | 0.40 | LR |
| EKGYO | 0.53 | 0.52 | 0.53 | 0.53 | LR/XGB/LGB |
| ENKAI | 0.50 | 0.50 | 0.49 | 0.48 | LR |
| EREGL | 0.50 | 0.51 | 0.48 | 0.49 | RF |
| FROTO | 0.48 | 0.46 | 0.44 | 0.45 | LR |
| GARAN | 0.49 | 0.50 | 0.51 | 0.49 | XGB |
| GUBRF | 0.52 | 0.52 | 0.51 | 0.51 | LR/RF |
| HEKTS | 0.53 | 0.46 | 0.50 | 0.49 | LR |
| ISCTR | 0.50 | 0.54 | 0.50 | 0.50 | RF |
| KCHOL | 0.50 | 0.50 | 0.50 | 0.48 | LR/RF/XGB |
| ODAS | 0.47 | 0.50 | 0.52 | 0.50 | XGB |
| PETKM | 0.52 | 0.53 | 0.53 | 0.51 | RF/XGB |
| PGSUS | 0.47 | 0.48 | 0.46 | 0.47 | RF |
| SAHOL | 0.47 | 0.51 | 0.47 | 0.47 | RF |
| SISE | 0.50 | 0.49 | 0.49 | 0.49 | LR |
| SOKM | 0.46 | 0.57 | 0.52 | 0.49 | RF |
| TAVHL | 0.50 | 0.48 | 0.50 | 0.51 | LGB |
| TCELL | 0.47 | 0.52 | 0.52 | 0.47 | RF/XGB |
| THYAO | 0.49 | 0.49 | 0.50 | 0.48 | XGB |
| TOASO | 0.49 | 0.52 | 0.51 | 0.50 | RF |
| TTKOM | 0.51 | 0.50 | 0.53 | 0.51 | XGB |
| TUPRS | 0.48 | 0.48 | 0.52 | 0.49 | XGB |
| VESTL | 0.47 | 0.48 | 0.47 | 0.46 | RF |
| YKBNK | 0.49 | 0.50 | 0.54 | 0.49 | XGB |
| DOHOL | 0.51 | 0.49 | 0.50 | 0.50 | LR |
| ARCLK | 0.46 | 0.47 | 0.46 | 0.47 | RF/LGB |
| **Ortalama** | **0.499** | **0.499** | **0.502** | **0.497** | — |



---

## Backtesting

Backtesting, modelin gerçek bir trading stratejisinde ne kadar para kazanıp kaybettiğini ölçmek için yapılmıştır. Model test verisinde tahmin üretir; olasılık 0.65 üzerindeyse BUY, 0.35 altındaysa SELL, arasındaysa HOLD sinyali verilir. Üç finansal metrik kullanılmıştır: Sharpe Ratio (risk başına getiri, 0.5 üzeri piyasada kabul görür), Max Drawdown (en kötü düşüş dönemindeki maksimum kayıp) ve Total Return (toplam getiri).

**Son 6 ay en iyi performanslar (LGB, threshold=0.65):**

| Hisse | Model | Return | Sharpe |
|---|---|---|---|
| TAVHL | LGB | +%36 | 0.22 |
| PGSUS | LGB | +%23 | 0.11 |
| PGSUS | RF | +%22 | 0.15 |
| AKBNK | XGB | +%17 | 0.17 |
| SISE | XGB | +%31 | 0.10 |
| THYAO | LGB | +%13 | 0.06 |
| SAHOL | LGB | +%10 | 0.09 |


---

## API ve Dashboard

**FastAPI** `GET /predict/{ticker}` tek hisse için model seçimiyle tahmin üretir (örnek: `/predict/THYAO.IS?model_name=lgb&horizon=1`). `GET /predict/all` tüm 30 hisse için eş zamanlı tahmin döner. Yanıt formatı ticker, model adı, ufuk, yukarı gitme olasılığı ve sinyal (BUY/SELL/HOLD) içerir. `uvicorn api.main:app --reload` ile çalıştırılır - `localhost:8000/docs` adresinde açılır.

**Streamlit dashboard** Tek Hisse tabında hisse, model ve tahmin süresi seçilerek sinyal ve olasılık bilgisi alınır. Tüm Hisseler tabında tek tıkla 30 hissenin tümü taranarak BUY/SELL/HOLD dağılımı tablo halinde gösterilir. `streamlit run dashboard/app.py` ile çalıştırılır.

---

## Model Kaydetme

Klasik ML modelleri joblib ile `.pkl` formatında, LSTM ve BiLSTM ise PyTorch ile `.pt` formatında kaydedilmiştir. 29 hisse × 6 model = toplam 174 model dosyası `models_saved/` klasöründe saklanmaktadır scriptler çalıştıktan sonra.

---

## Kurulum

```bash
git clone <repo_url>
cd bist30-prediction
pip install -r requirements.txt

# Veri indirme ve model eğitimi
python -m src.fetcher.
python -m src.feature_engineering
python -m scripts.run_prediction   
python -m scripts.run_training  
python -m evaluation.metrics    
python -m evaluation.backtesting
# API başlatma
uvicorn api.main:app --reload

# Dashboard başlatma
streamlit run dashboard/app.py
```
