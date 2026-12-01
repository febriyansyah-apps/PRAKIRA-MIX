"""Model RNN (LSTM & GRU berbasis PyTorch) untuk prediksi curah hujan bulanan.

Ringkas cara kerja:
- Target ditransformasi log1p lalu distandardisasi (mean/std dari data training saja).
- Input tiap langkah waktu: [curah hujan terskala, sin(bulan), cos(bulan)] selama `window` bulan.
- Prediksi multi-langkah dilakukan rekursif (hasil bulan t dipakai sebagai input bulan t+1),
  sama seperti SARIMA yang memprakirakan seluruh periode uji tanpa melihat data uji.
- Beberapa jaringan dilatih dengan seed berbeda (ensemble) lalu dirata-rata.
- Interval 95% dari simulasi Monte Carlo: dropout tetap aktif + noise residual training.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from utils.model import metrics, split

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

_RNN_CLS = {"LSTM": nn.LSTM, "GRU": nn.GRU}


@dataclass(frozen=True)
class RNNParams:
    window: int = 12        # panjang jendela input (bulan)
    hidden: int = 32        # unit rekuren
    layers: int = 1         # jumlah lapisan rekuren
    dropout: float = 0.2    # dropout sebelum lapisan output (juga untuk MC Dropout)
    epochs: int = 300
    lr: float = 0.01
    n_models: int = 5       # ukuran ensemble (seed berbeda)
    seed: int = 42

    def label(self, kind: str = "RNN") -> str:
        return f"{kind}(w={self.window}, h={self.hidden}, l={self.layers})"


class _Net(nn.Module):
    def __init__(self, kind: str, hidden: int, layers: int, dropout: float):
        super().__init__()
        rnn_cls = _RNN_CLS[kind]
        self.rnn = rnn_cls(3, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class _Scaler:
    def __init__(self, y: np.ndarray):
        z = np.log1p(np.clip(y, 0, None))
        self.mu, self.sd = float(z.mean()), float(z.std() or 1.0)

    def fwd(self, y):
        return (np.log1p(np.clip(y, 0, None)) - self.mu) / self.sd

    def inv(self, z):
        return np.clip(np.expm1(np.asarray(z) * self.sd + self.mu), 0, None)


def _month_feats(index: pd.DatetimeIndex) -> np.ndarray:
    ang = 2 * np.pi * (index.month.values - 1) / 12
    return np.column_stack([np.sin(ang), np.cos(ang)])


def _windows(z: np.ndarray, mf: np.ndarray, w: int):
    X = np.stack([np.column_stack([z[i - w:i], mf[i - w:i]]) for i in range(w, len(z))])
    return X.astype(np.float32), z[w:].astype(np.float32)


def _fit_one(kind: str, X, y, p: RNNParams, seed: int) -> _Net:
    torch.manual_seed(seed)
    net = _Net(kind, p.hidden, p.layers, p.dropout)
    opt = torch.optim.Adam(net.parameters(), lr=p.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p.epochs)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    net.train()
    for _ in range(p.epochs):           # data kecil -> full batch
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(Xt), yt)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    return net


class _Ensemble:
    def __init__(self, kind: str, series: pd.Series, p: RNNParams):
        if len(series) <= p.window + 12:
            raise ValueError(f"Data training terlalu pendek untuk window {p.window} bulan.")
        self.kind, self.p, self.index = kind, p, series.index
        self.scaler = _Scaler(series.values)
        self.z = self.scaler.fwd(series.values)
        X, y = _windows(self.z, _month_feats(series.index), p.window)
        self.nets = [_fit_one(kind, X, y, p, p.seed + k) for k in range(p.n_models)]
        with torch.no_grad():
            zhat = np.mean([n(torch.from_numpy(X)).numpy() for n in self.nets], axis=0)
        self.resid_sd = float(np.std(y - zhat))
        self.fitted = pd.Series(self.scaler.inv(zhat), index=series.index[p.window:])
        self.train_loss = float(np.mean((y - zhat) ** 2))

    def _future_index(self, steps):
        return pd.date_range(self.index[-1] + pd.offsets.MonthBegin(), periods=steps, freq="MS")

    def _rollout(self, nets, steps, mc: bool, rng=None) -> np.ndarray:
        """Prediksi rekursif `steps` bulan ke depan (skala terstandar)."""
        w = self.p.window
        idx = self.index.append(self._future_index(steps))
        mf = _month_feats(idx)
        z = list(self.z[-w:])
        n0 = len(self.index) - w
        out = []
        for t in range(steps):
            x = np.column_stack([z[-w:], mf[n0 + t:n0 + t + w]])[None].astype(np.float32)
            with torch.no_grad():
                for n in nets:
                    n.train(mc)
                v = float(np.mean([n(torch.from_numpy(x)).item() for n in nets]))
            if rng is not None:
                v += rng.normal(0, self.resid_sd)
            z.append(v)
            out.append(v)
        for n in nets:
            n.eval()
        return np.array(out)

    def predict(self, steps: int) -> pd.Series:
        return pd.Series(self.scaler.inv(self._rollout(self.nets, steps, mc=False)),
                         index=self._future_index(steps))

    def predict_interval(self, steps: int, n_paths: int = 200, alpha: float = 0.05) -> pd.DataFrame:
        rng = np.random.default_rng(self.p.seed)
        torch.manual_seed(self.p.seed)
        paths = np.stack([self._rollout([self.nets[i % len(self.nets)]], steps, mc=True, rng=rng)
                          for i in range(n_paths)])
        lo, hi = np.quantile(self.scaler.inv(paths), [alpha / 2, 1 - alpha / 2], axis=0)
        return pd.DataFrame({
            "Prediksi (mm)": self.predict(steps).values,
            "Batas Bawah 95%": lo, "Batas Atas 95%": hi,
        }, index=self._future_index(steps))


def train_and_evaluate(kind: str, series: pd.Series, test_start: str, p: RNNParams = RNNParams()) -> dict:
    train, test = split(series, test_start)
    ens = _Ensemble(kind, train, p)
    pred = ens.predict(len(test))
    pred.index = test.index
    return {
        "kind": kind, "params": asdict(p),
        "train": train, "test": test, "pred": pred,
        "metrics": metrics(test, pred),
        "fitted": ens.fitted,
        "resid": (train - ens.fitted).dropna(),
        "train_loss": ens.train_loss,
        "n_params": sum(x.numel() for x in ens.nets[0].parameters()),
    }


def fit(kind: str, series: pd.Series, p: RNNParams = RNNParams()) -> _Ensemble:
    """Latih ensemble pada seluruh data (untuk forecast ke depan)."""
    return _Ensemble(kind, series, p)


def forecast_future(kind: str, series: pd.Series, steps: int, p: RNNParams = RNNParams(),
                    ensemble: _Ensemble | None = None) -> pd.DataFrame:
    return (ensemble or _Ensemble(kind, series, p)).predict_interval(steps)
