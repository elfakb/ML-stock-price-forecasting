import joblib 
from sklearn.ensemble import RandomForestClassifier

# random forest modeli, birden fazla karar ağacının birleşiminden oluşan güçlü bir sınıflandırma algoritmasıdır.
def train(X_train , y_train):
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced") # 200 ağaç max derinlik 10 random state 42 balanced class dengesiz veri setleri için sınıf ağırlıklarını otomatik olarak ayarlar
    model.fit(X_train , y_train)
    return model 

# model ile tahmin yapar
def predict(model , X):
    return model.predict(X)
# model olasılık tahmini yapar, artma olasılığını verir
def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]
# mdoeli kaydederiz
def save(model, path):
    joblib.dump(model, path)

def load(path):
    return joblib.load(path)