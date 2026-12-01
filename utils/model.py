"""Uji stasioneritas, pemilihan model, pelatihan, evaluasi, dan forecast SARIMA / SARIMAX.

SARIMAX = SARIMA + variabel eksogen (mis. tutupan awan, kelembapan). Nilai eksogen pada
periode yang belum teramati diisi dengan klimatologi (rata-rata bulan yang sama).
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

warnings.filterwarnings("ignore")


def adf_test(series: pd.Series) -> dict:
    stat, p, lags, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    return {
        "ADF Statistic": stat,
        "p-value": p,
        "Lag": lags,
        "Observasi": nobs,
        "Critical Value 1%": crit["1%"],
        "Critical Value 5%": crit["5%"],
        "Critical Value 10%": crit["10%"],
        "Stasioner": p < 0.05,
    }


def acf_pacf(series: pd.Series, nlags: int = 36):
    s = series.dropna()
    nlags = min(nlags, len(s) // 2 - 1)
    conf = 1.96 / np.sqrt(len(s))
    return acf(s, nlags=nlags), pacf(s, nlags=nlags, method="ywm"), conf


def split(series: pd.Series, test_start: str):
    return series[series.index < test_start], series[series.index >= test_start]


def fit_sarima(series: pd.Series, order, sorder, exog: pd.DataFrame | None = None):
    model = SARIMAX(series, exog=exog, order=order, seasonal_order=sorder,
                    enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False)


def grid_search(train: pd.Series, s: int = 12, d: int = 0, D: int = 1) -> pd.DataFrame:
    """Auto ARIMA sederhana: coba kombinasi p,q (0-2) dan P,Q (0-1), pilih AIC terkecil."""
    rows = []
    for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2)):
        try:
            res = fit_sarima(train, (p, d, q), (P, D, Q, s))
            rows.append({"Model": f"SARIMA({p},{d},{q})({P},{D},{Q}){s}",
                         "order": (p, d, q), "sorder": (P, D, Q, s),
                         "AIC": res.aic, "BIC": res.bic})
        except Exception:
            continue
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = a - p
    nz = a > 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[nz] / a[nz])) * 100),
        "sMAPE": float(np.mean(2 * np.abs(err) / (np.abs(a) + np.abs(p) + 1e-9)) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2)),
    }


def exog_climatology(exog: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Isi eksogen untuk tanggal `index` dengan rata-rata bulan yang sama dari `exog`."""
    clim = exog.groupby(exog.index.month).mean()
    return pd.DataFrame(clim.loc[index.month].values, index=index, columns=exog.columns)


def train_and_evaluate(series: pd.Series, order, sorder, test_start: str,
                       exog: pd.DataFrame | None = None, exog_test: str = "aktual") -> dict:
    """Latih pada data training, prakirakan seluruh periode uji.

    exog_test: "aktual" -> eksogen periode uji memakai observasi (skenario eksogen diketahui);
               "klimatologi" -> memakai rata-rata bulanan data training (skenario realistis).
    """
    train, test = split(series, test_start)
    ex_tr = ex_te = None
    if exog is not None:
        ex_tr = exog.loc[train.index]
        ex_te = exog.loc[test.index] if exog_test == "aktual" else exog_climatology(ex_tr, test.index)
    res = fit_sarima(train, order, sorder, ex_tr)
    pred = res.get_forecast(steps=len(test), exog=ex_te).predicted_mean.clip(lower=0)
    pred.index = test.index
    lb = acorr_ljungbox(res.resid.dropna(), lags=[12], return_df=True)
    return {
        "kind": "SARIMAX" if exog is not None else "SARIMA",
        "train": train, "test": test, "pred": pred, "result": res,
        "metrics": metrics(test, pred),
        "aic": res.aic, "bic": res.bic, "llf": res.llf,
        "ljungbox_p": float(lb["lb_pvalue"].iloc[0]),
        "fitted": res.fittedvalues.clip(lower=0),
        "resid": res.resid.iloc[sorder[-1]:],
    }


def forecast_future(series: pd.Series, order, sorder, steps: int,
                    exog: pd.DataFrame | None = None) -> pd.DataFrame:
    res = fit_sarima(series, order, sorder, exog)
    fut = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(), periods=steps, freq="MS")
    fc = res.get_forecast(steps=steps, exog=None if exog is None else exog_climatology(exog, fut))
    ci = fc.conf_int(alpha=0.05)
    return pd.DataFrame({
        "Prediksi (mm)": fc.predicted_mean.clip(lower=0).values,
        "Batas Bawah 95%": ci.iloc[:, 0].clip(lower=0).values,
        "Batas Atas 95%": ci.iloc[:, 1].clip(lower=0).values,
    }, index=fut)


def model_name(order, sorder, exog_cols=None) -> str:
    p, d, q = order
    P, D, Q, s = sorder
    base = f"({p},{d},{q})({P},{D},{Q}){s}"
    return f"SARIMAX{base} + {', '.join(exog_cols)}" if exog_cols else f"SARIMA{base}"
