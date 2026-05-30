import numpy as np 


# trading sinyali oluşturacak fonksiyon, tahmin edilen olasılığa göre BUY, SELL veya HOLD sinyali üretir
def generate(proba, threshold=0.65):
    signals = np.where(proba > threshold, "BUY",
              np.where(proba < (1 - threshold), "SELL", "HOLD"))
    return signals

def combine(proba_1d , proba_5d , treshold=0.65):
    avg = (proba_1d + proba_5d) / 2
    return generate(avg , treshold)

