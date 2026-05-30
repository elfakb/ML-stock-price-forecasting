import joblib 
from lightgbm import LGBMClassifier


# lightgbm modeli, hızlı ve etkili bir şekilde sınıflandırma yapabilen bir gradyan artırma (gradient boosting) algoritmasıdır.
# Bu model, özellikle büyük veri setleri ve yüksek boyutlu özellikler içeren problemler için uygundur.

# mdoel iğitimi 
def train(X_train , y_train):
    model = LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                        random_state=42, verbose=-1, class_weight="balanced") # parametreler ağaç sayısı 200 max derinlik ağacın 6  öğrenme hzıız stabil - verbose 1 logalrı kapamak için balanced class 
    model.fit(X_train , y_train) # model eğitimi
    return model

def predict(model , X):
    return model.predict(X)
def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]
# modeli models kalsörüne kaydederiz

def save(model, path):
    joblib.dump(model, path)

def load(path):
    return joblib.load(path)