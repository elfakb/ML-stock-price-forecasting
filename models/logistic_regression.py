import joblib 
from sklearn.linear_model import LogisticRegression

# logistic regression modeli, ikili sınıflandırma problemleri için kullanılan basit ve etkili bir modeldir.
# Bu model, özellikle küçük veri setleri ve az sayıda özellik içeren problemler için uygundur.

def train(X_train , y_train):
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced") # iterasyon saysıs 100 az , balanced class dengesiz veri setleri için sınıf ağırlıklarını otomatik olarak ayarlar
    model.fit(X_train , y_train)
    return model

# model ile tahmin yapar
def predict(model , X):
    return model.predict(X)

# model ile tahmin yapar, artma olasılığını verir
def predict_proba(model , X):
    return model.predict_proba(X)[:,1]

# modeli models kalsörüne kaydederiz
def save(model , path):
    joblib.dump(model , path)

def load(path):
    return joblib.load(path)
