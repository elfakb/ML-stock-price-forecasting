import numpy as np 


# tüm modellerin olasılık tahminlerini tutmak için
def predict_proba_all(models, X):
    probas = []
    for model, predict_proba_fn in models:
        probas.append(predict_proba_fn(model, X))
    return np.array(probas)

# birden fazla mdoelin otalamsıyal en başarılı tahminler yapması için oylama (voting) yöntemi
def voting(models, X, threshold=0.5):
    probas = predict_proba_all(models, X)
    avg    = probas.mean(axis=0)
    return (avg > threshold).astype(int), avg

def stacking(meta_model, base_probas):
    return meta_model.predict(base_probas.T)

