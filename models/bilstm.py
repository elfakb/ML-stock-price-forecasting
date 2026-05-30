import torch
import torch.nn as nn
import numpy as np
from models.lstm import make_sequences

# bilstm modeli, sıralı veriler üzerinde çift yönlü hem ileri hem de geri LSTM kullanarak tahmin yapar. 
# Bu model, zaman serisi verilerindeki hem geçmiş hem de gelecekteki bilgileri kullanarak daha iyi tahminler yapabilir. 
# Modelin eğitimi sırasında erken durdurma (early stopping) tekniği kullanılarak, doğrulama kaybı iyileşmediğinde eğitim durdurulur ve en iyi model ağırlıkları saklanır. 
# Tahmin fonksiyonu ise, modelin çıktısını 0.5 eşik değeriyle sınıflandırarak artış veya azalış sinyali üretir.

class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            dropout=dropout, batch_first=True, bidirectional=True)
        self.fc   = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))


def train(X_train, y_train, X_val, y_val, seq_len=20, epochs=50, lr=0.001, patience=20):
    X_train, y_train = make_sequences(X_train, y_train, seq_len)
    X_val,   y_val   = make_sequences(X_val,   y_val,   seq_len)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val   = torch.tensor(X_val,   dtype=torch.float32)
    y_val   = torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1)

    model = BiLSTM(input_size=X_train.shape[2], hidden_size=64, num_layers=1, dropout=0.1)
    optimizer  = torch.optim.Adam(model.parameters(), lr=lr)
    criterion  = nn.BCELoss()
    best_val   = float("inf")
    best_state = None
    wait       = 0

    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait       = 0
        else:
            wait += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} | train: {loss.item():.4f} | val: {val_loss:.4f}")

        if wait >= patience:
            print(f"Early stopping: epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model


def predict(model, X, seq_len=20):
    return (predict_proba(model, X, seq_len) > 0.5).astype(int)


TEST_TICKERS = ["THYAO.IS"]

for ticker, df in processed.items():
    if ticker not in TEST_TICKERS:
        continue
    ...
    # lstm
    print("\n  --- lstm ---")
    X_test_np = data_split["X_test"].values
    model = lstm_model.load(f"models_saved/{ticker.replace('.','_')}_lstm.pt", input_size=15)
    preds = lstm_model.predict(model, X_test_np)
    classification_report(data_split["y_test"][:len(preds)], preds)


def save(model, path):
    torch.save(model.state_dict(), path)


def load(path, input_size, hidden_size=64, num_layers=1):
    model = BiLSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=0.0)
    model.load_state_dict(torch.load(path))
    return model