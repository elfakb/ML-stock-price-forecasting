import numpy as np
import torch
from mapie.classification import MapieClassifier

# modelin tahminlerinde belirsizliği ölçmek için kullanılan iki yöntem: Monte Carlo Dropout ve Conformal Prediction.
# Monte Carlo Dropout, modelin tahminlerinde rastgele dropout uygulayarak belirsizliği ölçer
# 50 farklı tahmin yaparak ortalama, alt ve üst güven aralıklarını hesaplar.
def mc_dropout_predict(model, X, n_samples=50, seq_len=20):
    from models.lstm import make_sequences

    X, _ = make_sequences(X, np.zeros(len(X)), seq_len) # lstm ve gru için sıralı veri oluşturur
    X    = torch.tensor(X, dtype=torch.float32)

    model.train()
    preds = []

    with torch.no_grad():
        for _ in range(n_samples):
            preds.append(model(X).numpy().flatten())

    preds = np.array(preds)

    mean  = preds.mean(axis=0)
    lower = np.percentile(preds, 5,  axis=0)
    upper = np.percentile(preds, 95, axis=0)

    return mean, lower, upper

# Conformal Prediction ise modelin tahminlerine güven aralıkları ekleyerek belirsizliği ölçer. Bu yöntemler, modelin tahminlerinin ne kadar güvenilir olduğunu anlamak için kullanılır.
def conformal_predict(model, X_train, y_train, X_test):
    mapie = MapieClassifier(estimator=model, cv=5)
    mapie.fit(X_train, y_train)

    preds, intervals = mapie.predict(X_test, alpha=0.1)

    return preds, intervals