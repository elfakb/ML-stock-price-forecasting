import numpy as np 
# tüm rirk pipeline : position sizing, stop loss, take profit hesaplamaları ve uygulama fonksiyonları
def position_size(capital , risk_per_trade=0.02):
    return capital * risk_per_trade

def stop_loss(entry_price , pct=0.03):
    return entry_price * (1 - pct)

def take_profit(entry_price , pct=0.06):
    return entry_price * (1 + pct)

def apply(signals, prices, capital=100_000):
    results = []

    for signal, price in zip(signals, prices):
        size   = position_size(capital)
        sl     = stop_loss(price)
        tp     = take_profit(price)

        results.append({
            "signal":      signal,
            "price":       price,
            "size":        size,
            "stop_loss":   sl,
            "take_profit": tp,
        })

    return results