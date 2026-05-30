import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import BetaDistributionLoss
from lightning.pytorch import Trainer


def make_dataset(df: pd.DataFrame, seq_len=20, target="target_1d"):
    df = df.copy().reset_index()
    df["time_idx"] = range(len(df))
    df["group"]    = "bist"

    dataset = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target=target,
        group_ids=["group"],
        min_encoder_length=seq_len,
        max_encoder_length=seq_len,
        min_prediction_length=1,
        max_prediction_length=1,
        time_varying_unknown_reals=[target],
        time_varying_known_reals=["time_idx"],
    )
    return dataset


def train(df: pd.DataFrame, target="target_1d", seq_len=20, epochs=50):
    dataset    = make_dataset(df, seq_len, target)
    dataloader = dataset.to_dataloader(train=True, batch_size=64)

    model = TemporalFusionTransformer.from_dataset(
        dataset,
        learning_rate=0.001,
        hidden_size=64,
        attention_head_size=4,
        dropout=0.1,
        loss=BetaDistributionLoss(),
    )

    trainer = Trainer(max_epochs=epochs, enable_progress_bar=True)
    trainer.fit(model, dataloader)
    return model


def predict(model, df: pd.DataFrame, seq_len=20, target="target_1d"):
    dataset    = make_dataset(df, seq_len, target)
    dataloader = dataset.to_dataloader(train=False, batch_size=64)
    preds      = model.predict(dataloader).numpy().flatten()
    return (preds > 0.5).astype(int)


def predict_proba(model, df: pd.DataFrame, seq_len=20, target="target_1d"):
    dataset    = make_dataset(df, seq_len, target)
    dataloader = dataset.to_dataloader(train=False, batch_size=64)
    return model.predict(dataloader).numpy().flatten()


def save(model, path):
    torch.save(model.state_dict(), path)

def load(path):
    return TemporalFusionTransformer.load_from_checkpoint(path)