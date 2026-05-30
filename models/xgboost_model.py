import joblib 
from xgboost import XGBClassifier

# Xgboost modeli, hızlı ve etkili bir şekilde sınıflandırma yapabilen bir gradyan artırma (gradient boosting) algoritmasıdı

def train(X_train , y_train):
    model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                        random_state=42, eval_metric="logloss", scale_pos_weight=1) # 200 ağaç max derinlik 6 stabil learning rate 0.05 random state 42 logloss eval metric scale pos weight 1 dengesiz veri setleri için sınıf ağırlıklarını otomatik olarak ayarlar
    model.fit(X_train, y_train)
    return model

def predict(model , X):
    return model.predict(X)

def predict_proba(model , X):
    return model.predict_proba(X)[:,1]

def save(model , path):
    joblib.dump(model , path)

def load(path):
    return joblib.load(path)
