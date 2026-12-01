"""Membaca dan memproses data curah hujan."""
import io

import numpy as np
import pandas as pd


def read_file(name: str, content: bytes) -> pd.DataFrame:
    """Baca CSV atau Excel dari bytes."""
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))
    return pd.read_csv(io.BytesIO(content))


def find_date_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if str(col).lower() in ("date", "tanggal", "time", "waktu", "periode", "bulan"):
            return col
    return df.columns[0]


def preprocess(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
    """
    Bersihkan data lalu ubah ke bulanan.
    Curah hujan dijumlah per bulan; variabel lain dirata-rata.
    """
    log = {"baris_awal": len(df)}
    df = df.copy()
    date_col = find_date_column(df)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    log["tanggal_tidak_valid"] = int(df[date_col].isna().sum())
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    log["duplikat"] = int(df.duplicated(subset=[date_col]).sum())
    df = df.drop_duplicates(subset=[date_col]).set_index(date_col)

    num = df.select_dtypes(include=np.number)
    log["nilai_kosong"] = int(num.isna().sum().sum())
    num = num.interpolate(limit_direction="both")

    log["nilai_negatif"] = int((num[target] < 0).sum())
    num[target] = num[target].clip(lower=0)

    # Deteksi frekuensi: harian atau sudah bulanan
    step = num.index.to_series().diff().dt.days.median()
    log["frekuensi_asal"] = "Harian" if step is not None and step < 25 else "Bulanan"

    agg = {c: "mean" for c in num.columns}
    agg[target] = "sum"
    monthly = num.resample("MS").agg(agg)
    log["jumlah_bulan"] = len(monthly)
    log["periode"] = (monthly.index.min(), monthly.index.max())
    return monthly, log
