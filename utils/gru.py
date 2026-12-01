"""Model GRU (PyTorch) untuk prediksi curah hujan bulanan."""
from dataclasses import dataclass

import pandas as pd

from utils.rnn import (RNNParams, _Ensemble, fit as _fit, forecast_future as _forecast_future,
                       train_and_evaluate as _train_and_evaluate)


@dataclass(frozen=True)
class GRUParams(RNNParams):
    def label(self) -> str:
        return super().label("GRU")


def train_and_evaluate(series: pd.Series, test_start: str, p: GRUParams = GRUParams()) -> dict:
    return _train_and_evaluate("GRU", series, test_start, p)


def fit(series: pd.Series, p: GRUParams = GRUParams()) -> _Ensemble:
    """Latih ensemble pada seluruh data (untuk forecast ke depan)."""
    return _fit("GRU", series, p)


def forecast_future(series: pd.Series, steps: int, p: GRUParams = GRUParams(),
                    ensemble: _Ensemble | None = None) -> pd.DataFrame:
    return _forecast_future("GRU", series, steps, p, ensemble=ensemble)
