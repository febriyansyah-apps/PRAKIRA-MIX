"""
PRAKIRA - Dashboard Prediksi Curah Hujan (SARIMA · SARIMAX · LSTM · GRU)
Jalankan:  streamlit run app.py
"""
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose

import config as C
from utils import gru as G
from utils import lstm as L
from utils import model as M
from utils import rnn as R
from utils.data import preprocess, read_file
from utils.ui import (PLOT_CONFIG, apply_theme_js, footer, img_b64, inject_css, is_dark, kpi_card,
                      page_header, rows_panel, set_brand, set_theme, theme,
                      style_fig, svg_icon, widget_header)

st.set_page_config(page_title=f"{C.APP_NAME} · {C.APP_TAGLINE}", page_icon=":material/rainy:",
                   layout="wide")
# Tema & gaya brand mengikuti pilihan pengguna.
set_theme(st.context.theme.type == "dark")
set_brand(st.session_state.get("dash_cfg", {}).get("brand", "Cloudflare"))
T = theme()
inject_css()

# Menu dikelompokkan ringkas (4 grup) agar muat di sidebar tanpa scroll
MENU_GROUPS = [
    ("Ringkasan", [("Dashboard", ":material/space_dashboard:")]),
    ("Data & Analisis", [("Upload Data", ":material/upload_file:"),
                         ("Praproses Data", ":material/cleaning_services:"),
                         ("Analisis Time Series", ":material/timeline:"),
                         ("Uji Stasioneritas (ADF)", ":material/query_stats:")]),
    ("Pemodelan", [("Identifikasi Model", ":material/manage_search:"),
                   ("Pelatihan Model", ":material/model_training:"),
                   ("Evaluasi Model", ":material/fact_check:"),
                   ("Perbandingan Model", ":material/compare:"),
                   ("Prediksi (Forecast)", ":material/online_prediction:")]),
    ("Laporan & Sistem", [("Visualisasi", ":material/insights:"),
                          ("Simpan & Ekspor", ":material/file_download:"),
                          ("Riwayat Prediksi", ":material/history:"),
                          ("Pengaturan", ":material/settings:")]),
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
SOFT = T["soft"]


def ym(ts) -> str:
    return f"{MONTHS[ts.month - 1]} {ts.year}"


def kategori(mm: float):
    for bound, name, color in C.CAT_BOUNDS:
        if mm < bound:
            return name, color
    return C.CAT_BOUNDS[-1][1], C.CAT_BOUNDS[-1][2]


# ------------------------------------------------------------------ state
ALL_PAGES = [n for _, items in MENU_GROUPS for n, _ in items]


def init_state():
    ss = st.session_state
    if "page" not in ss:  # link langsung: ?page=Evaluasi Model
        qp = st.query_params.get("page")
        ss.page = qp if qp in ALL_PAGES else "Dashboard"
    ss.setdefault("history", [])
    ss.setdefault("test_start", C.TEST_START)
    ss.setdefault("forecast", None)
    if "active_model" not in ss:  # link langsung: ?model=LSTM
        qm = st.query_params.get("model")
        ss.active_model = qm if qm in C.MODELS else C.DEFAULT_MODEL
    ss.setdefault("exog", list(C.EXOG_DEFAULT))
    ss.setdefault("exog_test", C.EXOG_TEST_MODE)
    ss.setdefault("lstm", dict(C.LSTM_DEFAULT))
    ss.setdefault("gru", dict(C.GRU_DEFAULT))
    ss.setdefault("dash_cfg", dict(brand="Cloudflare", show_wf=True, show_kpi=True, show_warn=True,
                                   show_diag=True, chart_pos="Kiri", kpi_pos="Atas",
                                   ratio="68 : 32", chart_h=275))
    if "raw" not in ss:
        p = Path(C.DEFAULT_DATA_PATH)
        ss.raw = pd.read_csv(p)
        ss.source = p.name


@st.cache_data(show_spinner=False)
def cached_preprocess(raw: pd.DataFrame, target: str):
    return preprocess(raw, target)


@st.cache_data(show_spinner="Mencari model terbaik (Auto ARIMA)...")
def cached_grid(train: pd.Series, d: int):
    return M.grid_search(train, s=C.SEASONAL_PERIOD, d=d, D=1)


@st.cache_resource(show_spinner="Melatih model SARIMA...")
def cached_train(series: pd.Series, order, sorder, test_start):
    return M.train_and_evaluate(series, order, sorder, test_start)


@st.cache_resource(show_spinner="Melatih model SARIMAX...")
def cached_train_x(series: pd.Series, exog: pd.DataFrame, order, sorder, test_start, mode):
    return M.train_and_evaluate(series, order, sorder, test_start, exog=exog, exog_test=mode)


@st.cache_data(show_spinner="Menghitung prakiraan...")
def cached_forecast(series: pd.Series, order, sorder, steps: int, exog: pd.DataFrame | None = None):
    return M.forecast_future(series, order, sorder, steps, exog=exog)


@st.cache_resource(show_spinner="Melatih model RNN (ensemble, ±20 detik)...")
def cached_train_rnn(kind: str, series: pd.Series, test_start, params: tuple):
    return R.train_and_evaluate(kind, series, test_start, R.RNNParams(**dict(params)))


@st.cache_resource(show_spinner="Melatih model RNN pada seluruh data...")
def cached_rnn_full(kind: str, series: pd.Series, params: tuple):
    return R.fit(kind, series, R.RNNParams(**dict(params)))


@st.cache_data(show_spinner="Menghitung prakiraan RNN (Monte Carlo)...")
def cached_forecast_rnn(kind: str, series: pd.Series, params: tuple, steps: int):
    return R.forecast_future(kind, series, steps, ensemble=cached_rnn_full(kind, series, params))


def goto(page):
    st.session_state.page = page
    st.query_params["page"] = page


def _model_changed():
    ss_ = st.session_state
    ss_.active_model = ss_.sb_model
    st.query_params["model"] = ss_.sb_model
    ss_.forecast = None  # forecast lama milik model sebelumnya


def _theme_changed(key: str):
    """Toggle mode gelap -> simpan pilihan & muat ulang halaman (lihat apply_theme_js)."""
    st.session_state.want_dark = st.session_state[key]
    st.session_state._apply_theme = True


init_state()
ss = st.session_state
monthly, prep_log = cached_preprocess(ss.raw, C.TARGET_COLUMN)
series = monthly[C.TARGET_COLUMN]
train_s, test_s = M.split(series, ss.test_start)

if "order" not in ss:
    best = cached_grid(train_s, 0).iloc[0]
    ss.order = tuple(int(x) for x in best["order"])
    ss.sorder = tuple(int(x) for x in best["sorder"])
exog_cols = [c for c in ss.exog if c in monthly.columns and c != C.TARGET_COLUMN]
exog_df = monthly[exog_cols] if exog_cols else None
AVAILABLE = [m for m in C.MODELS if m != "SARIMAX" or exog_cols]
if ss.active_model not in AVAILABLE:
    ss.active_model = "SARIMA"
lstm_key = tuple(sorted(ss.lstm.items()))
gru_key = tuple(sorted(ss.gru.items()))


def get_result(kind: str) -> dict:
    if kind == "SARIMAX":
        return cached_train_x(series, exog_df, ss.order, ss.sorder, ss.test_start, ss.exog_test)
    if kind == "LSTM":
        return cached_train_rnn("LSTM", series, ss.test_start, lstm_key)
    if kind == "GRU":
        return cached_train_rnn("GRU", series, ss.test_start, gru_key)
    return cached_train(series, ss.order, ss.sorder, ss.test_start)


def name_of(kind: str) -> str:
    if kind == "SARIMAX":
        return M.model_name(ss.order, ss.sorder, exog_cols)
    if kind == "LSTM":
        return L.LSTMParams(**ss.lstm).label()
    if kind == "GRU":
        return G.GRUParams(**ss.gru).label()
    return M.model_name(ss.order, ss.sorder)


def forecast_of(kind: str, steps: int) -> pd.DataFrame:
    if kind == "LSTM":
        return cached_forecast_rnn("LSTM", series, lstm_key, steps)
    if kind == "GRU":
        return cached_forecast_rnn("GRU", series, gru_key, steps)
    return cached_forecast(series, ss.order, ss.sorder, steps, exog_df if kind == "SARIMAX" else None)


def is_sarima(r: dict) -> bool:
    return r.get("kind") in ("SARIMA", "SARIMAX")


res = get_result(ss.active_model)
mname = name_of(ss.active_model)
p0, p1 = prep_log["periode"]
clim = series.groupby(series.index.month).mean()  # normal klimatologi per bulan


def enrich_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan kategori BMKG, sifat hujan (% normal), dan status peringatan dini."""
    out = fc.copy()
    normal = np.array([clim.get(i.month, np.nan) for i in out.index])
    pct = out["Prediksi (mm)"].values / np.where(normal > 0, normal, np.nan) * 100
    out["Normal (mm)"] = normal
    out["% Normal"] = pct
    out["Kategori"] = [kategori(v)[0] for v in out["Prediksi (mm)"]]
    out["Sifat Hujan"] = np.where(pct < C.SIFAT_LOW, "Bawah Normal",
                                  np.where(pct > C.SIFAT_HIGH, "Atas Normal", "Normal"))
    status = []
    for v, s in zip(out["Prediksi (mm)"], out["Sifat Hujan"]):
        if v >= 300 or (s == "Atas Normal" and v >= 200):
            status.append("Waspada hujan lebat / longsor")
        elif v < 100 and s == "Bawah Normal":
            status.append("Waspada kekeringan")
        else:
            status.append("Aman")
    out["Peringatan Dini"] = status
    return out


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"""
<div class="brand"><img src="{img_b64(C.ORG_LOGO_PATH)}">
  <div><div class="t1">{C.APP_NAME} · {C.ORG_NAME}</div>
  <div class="t2">{C.ORG_SUBTITLE}</div></div></div>
""", unsafe_allow_html=True)
    with st.container(key="model_row"):
        ss.sb_model = ss.active_model
        st.radio(":material/model_training: Model aktif", AVAILABLE, key="sb_model", horizontal=True,
                 on_change=_model_changed,
                 help="Model yang dipakai di Dashboard, Evaluasi, Prediksi, dan Ekspor.")
    for group, items in MENU_GROUPS:
        if group == "Ringkasan":
            for name, icon in items:
                st.button(name, icon=icon, key=f"nav_{name}", on_click=goto, args=(name,),
                          type="primary" if ss.page == name else "secondary", width="stretch")
        else:
            is_open = any(n == ss.page for n, _ in items)
            with st.expander(group, expanded=is_open):
                for name, icon in items:
                    st.button(name, icon=icon, key=f"nav_{name}", on_click=goto, args=(name,),
                              type="primary" if ss.page == name else "secondary", width="stretch")
    st.markdown(f"""
<div class="dsinfo"><b>{ss.source}</b><br>
<span>Periode</span>{ym(p0)} – {ym(p1)} ({len(series)} bln)</div>""", unsafe_allow_html=True)
    with st.container(key="theme_row"):
        st.toggle(":material/dark_mode: Mode gelap", value=is_dark(), key="sb_dark",
                  on_change=_theme_changed, args=("sb_dark",))


# ------------------------------------------------------------------ helpers
def show(fig, where=st, **kw):
    return where.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, **kw)


RANGE_BTNS = dict(buttons=[dict(count=1, label="1T", step="year", stepmode="backward"),
                           dict(count=3, label="3T", step="year", stepmode="backward"),
                           dict(count=5, label="5T", step="year", stepmode="backward"),
                           dict(step="all", label="Semua")],
                  bgcolor=T["rs_bg"], activecolor=T["rs_active"], font=dict(size=11), x=0, y=1.02)


def line_actual(height=300, title="Curah Hujan Aktual", rangeslider=False):
    fig = go.Figure(go.Scatter(x=series.index, y=series, name="Aktual",
                               line=dict(color=C.ACTUAL_COLOR, width=1.8),
                               hovertemplate="%{y:.1f} mm"))
    fig.update_yaxes(title="Curah Hujan (mm)")
    if rangeslider:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=.06), rangeselector=RANGE_BTNS)
    return style_fig(fig, title, height)


def line_test(height=300, title="Aktual vs Prediksi (Data Uji)"):
    fig = go.Figure()
    fig.add_scatter(x=res["test"].index, y=res["test"], name="Aktual", mode="lines+markers",
                    line=dict(color=C.ACTUAL_COLOR, width=2), marker=dict(size=5),
                    hovertemplate="%{y:.1f} mm")
    fig.add_scatter(x=res["pred"].index, y=res["pred"], name="Prediksi", mode="lines+markers",
                    line=dict(color=C.PRED_COLOR, width=2, dash="dash"), marker=dict(size=5),
                    hovertemplate="%{y:.1f} mm")
    fig.update_yaxes(title="Curah Hujan (mm)")
    return style_fig(fig, title, height)


def fmt(x, n=2):
    return f"{x:,.{n}f}"


def to_excel(sheets: dict) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31])
    return buf.getvalue()


def model_quality(mape_or_smape: float):
    if mape_or_smape < 10:
        return "Sangat baik", "#15803D"
    if mape_or_smape < 20:
        return "Baik", "#16A34A"
    if mape_or_smape < 50:
        return "Cukup", "#B45309"
    return "Lemah", "#DC2626"


def forecast_figure(fc, hist_months=36, height=400, title="Prakiraan Curah Hujan"):
    fig = go.Figure()
    hist = series[-hist_months:]
    fig.add_scatter(x=hist.index, y=hist, name="Aktual", line=dict(color=C.ACTUAL_COLOR, width=2),
                    hovertemplate="%{y:.1f} mm")
    fig.add_scatter(x=fc.index, y=fc["Batas Atas 95%"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fc.index, y=fc["Batas Bawah 95%"], mode="lines", fill="tonexty",
                    line=dict(width=0), fillcolor="rgba(249,115,22,.14)", name="Interval 95%",
                    hoverinfo="skip")
    fig.add_scatter(x=fc.index, y=[clim[i.month] for i in fc.index], name="Normal",
                    mode="lines", line=dict(color=SOFT, width=1.4, dash="dot"),
                    hovertemplate="%{y:.1f} mm")
    fig.add_scatter(x=fc.index, y=fc["Prediksi (mm)"], name="Prediksi", mode="lines+markers",
                    line=dict(color=C.PRED_COLOR, width=2.4), marker=dict(size=6),
                    hovertemplate="%{y:.1f} mm")
    fig.add_vline(x=series.index[-1], line_dash="dot", line_color=T["faint"])
    fig.update_yaxes(title="Curah Hujan (mm)")
    return style_fig(fig, title, height)


def compare_table(allres: dict) -> pd.DataFrame:
    rows = []
    for k, r in allres.items():
        m_ = r["metrics"]
        rows.append({"Model": k, "Spesifikasi": name_of(k), "MAE": m_["MAE"], "RMSE": m_["RMSE"],
                     "MAPE": m_["MAPE"], "sMAPE": m_["sMAPE"], "R²": m_["R2"],
                     "AIC": r.get("aic", np.nan)})
    return pd.DataFrame(rows).set_index("Model")


adf = M.adf_test(series)
adf_s = M.adf_test(series.diff(C.SEASONAL_PERIOD))
met = res["metrics"]
page = ss.page

# ================================================================== PAGES
if page == "Dashboard":
    dc = ss.dash_cfg
    hdr_l, hdr_m, hdr_r = st.columns([3.6, 0.9, 0.9])
    with hdr_l:
        page_header("Dashboard", "Ringkasan curah hujan, performa model, dan prakiraan ke depan.",
                    chip=f"Model aktif · {mname}")
    with hdr_m:
        st.write("")
        with st.popover("Layout", icon=":material/tune:", width="stretch"):
            st.caption("Atur gaya, posisi, ukuran, dan visibilitas widget Dashboard.")
            cur_brand = dc.get("brand", "Cloudflare")
            new_brand = st.radio("Gaya Tampilan", ["Cloudflare", "Fortinet"],
                                 index=["Cloudflare", "Fortinet"].index(cur_brand),
                                 horizontal=True, key="cfg_brand")
            if new_brand != cur_brand:
                dc["brand"] = new_brand
                st.rerun()
            c_tog = st.columns(2)
            dc["show_wf"] = c_tog[0].checkbox("Alur Kerja", value=dc["show_wf"], key="cfg_wf")
            dc["show_kpi"] = c_tog[1].checkbox("Kartu KPI", value=dc["show_kpi"], key="cfg_kpi")
            dc["show_warn"] = c_tog[0].checkbox("Peringatan Dini", value=dc["show_warn"], key="cfg_warn")
            dc["show_diag"] = c_tog[1].checkbox("Diagnostik", value=dc["show_diag"], key="cfg_diag")
            c_pos = st.columns(2)
            dc["chart_pos"] = c_pos[0].radio("Posisi Grafik", ["Kiri", "Kanan"],
                                             index=["Kiri", "Kanan"].index(dc["chart_pos"]),
                                             horizontal=True, key="cfg_cpos")
            dc["kpi_pos"] = c_pos[1].radio("Posisi KPI", ["Atas", "Bawah"],
                                           index=["Atas", "Bawah"].index(dc["kpi_pos"]),
                                           horizontal=True, key="cfg_kpos")
            ratios = {"75 : 25": 3.0, "68 : 32": 2.15, "58 : 42": 1.4, "50 : 50": 1.0}
            dc["ratio"] = st.select_slider("Proporsi Grafik : Panel", options=list(ratios.keys()),
                                           value=dc["ratio"], key="cfg_ratio")
            dc["chart_h"] = st.slider("Tinggi Grafik (px)", 220, 420, int(dc["chart_h"]), step=15,
                                      key="cfg_ch")
            if st.button("Reset Layout", icon=":material/restart_alt:", width="stretch"):
                ss.dash_cfg = dict(brand="Cloudflare", show_wf=True, show_kpi=True, show_warn=True,
                                   show_diag=True, chart_pos="Kiri", kpi_pos="Atas",
                                   ratio="68 : 32", chart_h=275)
                st.rerun()
    with hdr_r:
        st.write("")
        with st.popover("Panduan", icon=":material/help:", width="stretch"):
            st.markdown("""
**Alur Kerja PRAKIRA (mulai dari langkah 1 → 5):**
1. **Upload & Praproses** — Unggah data CSV/XLSX (atau pakai data bawaan *ERA5 Danau Batur*) lalu cek kelengkapan data bulanan.
2. **Eksplorasi & Uji ADF** — Lihat tren, pola musiman, dan uji stasioneritas sebelum menentukan orde SARIMA.
3. **Pelatihan Model** — Atur parameter **SARIMA**, **SARIMAX** (dengan variabel cuaca), **LSTM**, atau **GRU** lalu klik *Train*.
4. **Evaluasi & Perbandingan** — Bandingkan **RMSE, MAE, sMAPE, R²** semua model pada data uji yang sama.
5. **Forecast & Ekspor** — Buat prakiraan 1–36 bulan ke depan beserta peringatan dini BMKG, lalu unduh Excel/CSV.

**Tips membaca metrik:**
- **RMSE / MAE**: semakin kecil semakin akurat (satuan mm).
- **sMAPE**: persentase error simetris (aman untuk bulan kering).
- **Model aktif** dapat diganti kapan saja di sidebar kiri.
""")

    # ---- Panduan Alur Kerja (5 langkah)
    if dc["show_wf"]:
        wf_steps = [
            ("1. Data", ":material/upload_file:", "Upload Data", f"{len(series)} bln siap"),
            ("2. Eksplorasi", ":material/timeline:", "Analisis Time Series", "Tren & Uji ADF"),
            ("3. Latih Model", ":material/model_training:", "Pelatihan Model", "SARIMA/X · LSTM · GRU"),
            ("4. Bandingkan", ":material/compare:", "Perbandingan Model", f"sMAPE {fmt(met['sMAPE'], 1)}%"),
            ("5. Forecast", ":material/online_prediction:", "Prediksi (Forecast)", "Prakiraan & Ekspor"),
        ]
        wf_cols = st.columns(len(wf_steps))
        for i, (col, (lbl, ic, target, hint)) in enumerate(zip(wf_cols, wf_steps)):
            with col.container(key=f"wf_step_{i}"):
                st.button(lbl, icon=ic, on_click=goto, args=(target,), width="stretch", key=f"wf_{i}")
                st.markdown(f'<div class="wf-hint">{hint}</div>', unsafe_allow_html=True)

    # ---- Filter & data
    years = sorted(int(y) for y in series.index.year.unique())
    yr0, yr1 = ss.get("dash_years", (years[0], years[-1]))
    horizon = ss.get("dash_h", 12)
    sub = series[(series.index.year >= yr0) & (series.index.year <= yr1)]
    annual = sub.groupby(sub.index.year).sum()
    fc = enrich_forecast(forecast_of(ss.active_model, horizon))

    def _render_kpi():
        c = st.columns(4)
        with c[0]:
            kpi_card("rain", C.ACTUAL_COLOR, "Total Curah Hujan", f"{fmt(sub.sum(), 0)} mm",
                     f"{len(sub)} bln · {yr0}–{yr1}", spark=annual.values)
        with c[1]:
            wet = sub.idxmax()
            kpi_card("droplet", C.ACTUAL_COLOR, "Rata-rata Bulanan", f"{fmt(sub.mean(), 1)} mm",
                     f"Normal {fmt(clim.mean(), 0)} mm · Puncak {ym(wet)}", spark=sub.values[-36:])
        with c[2]:
            q, qc = model_quality(met["sMAPE"])
            kpi_card("target", "#64748B" if met["sMAPE"] < 50 else "#DC2626",
                     "Akurasi Model (sMAPE)", f"{fmt(met['sMAPE'])} %",
                     f"RMSE {fmt(met['RMSE'], 1)} mm · R² {fmt(met['R2'], 3)}", tag=(q, qc),
                     spark=(res["test"] - res["pred"]).abs().values)
        with c[3]:
            nxt = fc.iloc[0]
            w0 = nxt["Peringatan Dini"]
            is_warn0 = w0 != "Aman"
            w0_color = "#DC2626" if "lebat" in w0 else "#D97706" if "kering" in w0 else "#64748B"
            kpi_card("trend", w0_color if is_warn0 else C.ACTUAL_COLOR,
                     f"Prakiraan {ym(fc.index[0])}",
                     f"{fmt(nxt['Prediksi (mm)'], 0)} mm",
                     f"Normal {fmt(nxt['Normal (mm)'], 0)} mm ({fmt(nxt['% Normal'], 0)}%) ·",
                     tag=(w0 if is_warn0 else kategori(nxt["Prediksi (mm)"])[0], w0_color),
                     spark=fc["Prediksi (mm)"].values)

    if dc["show_kpi"] and dc["kpi_pos"] == "Atas":
        _render_kpi()

    # ---- Area utama: Cloudflare Technical / Analytics Grid (dinamis posisi & ukuran)
    has_side = dc["show_warn"] or dc["show_diag"]
    ch = int(dc["chart_h"])
    w_ratio = {"75 : 25": 3.0, "68 : 32": 2.15, "58 : 42": 1.4, "50 : 50": 1.0}[dc["ratio"]]
    if not has_side:
        left, right = st.container(), None
    elif dc["chart_pos"] == "Kiri":
        left, right = st.columns([w_ratio, 1])
    else:
        right, left = st.columns([1, w_ratio])
    with left, st.container(border=True):
        widget_header("Analitik & Prakiraan Curah Hujan", f"{yr0}–{yr1} · Horizon {horizon} bln", C.PRIMARY)
        f = st.columns([1.8, 2.5, 1.1])
        yr0, yr1 = f[0].select_slider("Rentang tahun", options=years, value=(years[0], years[-1]),
                                      key="dash_years")
        overlays = f[1].pills("Lapisan grafik", ["Rata-rata 12 bln", "Fitted model", "Prakiraan"],
                              selection_mode="multi", default=["Rata-rata 12 bln", "Prakiraan"],
                              key="dash_overlay")
        horizon = f[2].select_slider("Horizon", options=[3, 6, 12, 18, 24], value=12,
                                     format_func=lambda v: f"{v} bln", key="dash_h")

        t1, t2, t3, t4 = st.tabs([
            ":material/show_chart: Tren & Prakiraan",
            ":material/compare_arrows: Aktual vs Prediksi",
            ":material/calendar_month: Pola Musiman",
            ":material/bar_chart: Rincian Tahunan",
        ])
        with t1:
            fig = go.Figure()
            fig.add_scatter(x=sub.index, y=sub, name="Aktual", line=dict(color=C.ACTUAL_COLOR, width=1.8),
                            hovertemplate="%{y:.1f} mm")
            if "Rata-rata 12 bln" in (overlays or []):
                ma = series.rolling(12, center=True).mean().reindex(sub.index)
                fig.add_scatter(x=ma.index, y=ma, name="Rata-rata 12 bln",
                                line=dict(color=T["ink"], width=2), hovertemplate="%{y:.1f} mm")
            if "Fitted model" in (overlays or []):
                fv = res["fitted"].iloc[C.SEASONAL_PERIOD if is_sarima(res) else 0:]
                fv = fv.reindex(sub.index).dropna()
                fig.add_scatter(x=fv.index, y=fv, name="Fitted", line=dict(color="#10B981", width=1.4),
                                hovertemplate="%{y:.1f} mm")
            if "Prakiraan" in (overlays or []) and yr1 == years[-1]:
                fig.add_scatter(x=fc.index, y=fc["Batas Atas 95%"], mode="lines", line=dict(width=0),
                                showlegend=False, hoverinfo="skip")
                fig.add_scatter(x=fc.index, y=fc["Batas Bawah 95%"], mode="lines", fill="tonexty",
                                line=dict(width=0), fillcolor="rgba(249,115,22,.14)",
                                name="Interval 95%", hoverinfo="skip")
                fig.add_scatter(x=fc.index, y=fc["Prediksi (mm)"], name="Prakiraan",
                                line=dict(color=C.PRED_COLOR, width=2.2, dash="dash"),
                                hovertemplate="%{y:.1f} mm")
            fig.update_xaxes(rangeselector=RANGE_BTNS)
            fig.update_yaxes(title="mm / bulan")
            show(style_fig(fig, "", ch))
        with t2:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.7, .3],
                                vertical_spacing=.06)
            fig.add_scatter(x=res["test"].index, y=res["test"], name="Aktual", mode="lines+markers",
                            line=dict(color=C.ACTUAL_COLOR, width=2), row=1, col=1,
                            hovertemplate="%{y:.1f} mm")
            fig.add_scatter(x=res["pred"].index, y=res["pred"], name="Prediksi", mode="lines+markers",
                            line=dict(color=C.PRED_COLOR, width=2, dash="dash"), row=1, col=1,
                            hovertemplate="%{y:.1f} mm")
            err = res["test"] - res["pred"]
            fig.add_bar(x=err.index, y=err, name="Error", row=2, col=1, hovertemplate="%{y:.1f} mm",
                        marker_color=np.where(err >= 0, "#60A5FA", "#FDBA74"))
            fig.update_yaxes(title_text="mm", row=1, col=1)
            fig.update_yaxes(title_text="Error", row=2, col=1)
            show(style_fig(fig, "", ch))
        with t3:
            sel_year = st.segmented_control("Bandingkan tahun", years[::-1][:6], default=years[-1],
                                            key="dash_season_year") or years[-1]
            g = series.groupby(series.index.month)
            fig = go.Figure()
            fig.add_scatter(x=MONTHS, y=g.max().values, mode="lines", line=dict(width=0),
                            showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=MONTHS, y=g.min().values, mode="lines", fill="tonexty", line=dict(width=0),
                            fillcolor="rgba(37,99,235,.08)", name="Rentang min–maks", hoverinfo="skip")
            fig.add_bar(x=MONTHS, y=clim.values, name="Normal", marker_color=T["bar_soft"],
                        hovertemplate="%{y:.1f} mm")
            yv = series[series.index.year == sel_year]
            fig.add_scatter(x=[MONTHS[m - 1] for m in yv.index.month], y=yv.values, name=str(sel_year),
                            mode="lines+markers", line=dict(color=C.PRED_COLOR, width=2.4),
                            hovertemplate="%{y:.1f} mm")
            fig.update_yaxes(title="mm / bulan")
            show(style_fig(fig, "", max(200, ch - 37)))
        with t4:
            dc1, dc2 = st.columns([1, 1.3])
            with dc1:
                all_annual = series.groupby(series.index.year).sum()
                fig = go.Figure(go.Bar(
                    x=[str(y) for y in all_annual.index], y=all_annual.values,
                    marker_color=[C.ACTUAL_COLOR if yr0 <= y <= yr1 else T["faint"] for y in all_annual.index],
                    hovertemplate="%{x}: %{y:,.0f} mm<extra></extra>"))
                fig.add_hline(y=all_annual.mean(), line_dash="dot", line_color=T["ink"], opacity=.5)
                fig.update_layout(clickmode="event+select")
                ev = show(style_fig(fig, "Total Tahunan (klik batang)", ch + 20, unified=False),
                          on_select="rerun", selection_mode="points", key="dash_annual")
            pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
            pick = int(pts[0]["x"]) if pts else years[-1]
            with dc2:
                yv = series[series.index.year == pick]
                anom = yv.values - clim.reindex(yv.index.month).values
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_bar(x=[MONTHS[m - 1] for m in yv.index.month], y=yv.values, name=str(pick),
                            marker_color=[kategori(v)[1] for v in yv.values], hovertemplate="%{y:.1f} mm")
                fig.add_scatter(x=MONTHS, y=clim.values, name="Normal", mode="lines+markers",
                                line=dict(color=T["ink"], width=1.6, dash="dot"), marker=dict(size=4),
                                hovertemplate="%{y:.1f} mm")
                fig.add_scatter(x=[MONTHS[m - 1] for m in yv.index.month], y=anom, name="Anomali",
                                mode="markers", marker=dict(color=C.PRED_COLOR, size=7, symbol="diamond"),
                                hovertemplate="%{y:+.1f} mm", secondary_y=True)
                fig.update_yaxes(title_text="mm", secondary_y=False)
                fig.update_yaxes(title_text="Anomali", secondary_y=True, showgrid=False)
                style_fig(fig, f"Bulanan {pick} (warna = BMKG)", ch + 20)
                fig.update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top", x=0, xanchor="left"),
                                  margin=dict(b=55), height=ch + 20)
                show(fig)

    if right is not None:
        with right:
            warn_n = int((fc["Peringatan Dini"] != "Aman").sum())
            if dc["show_warn"]:
                with st.container(border=True):
                    widget_header("Status Peringatan Dini", f"{warn_n} waspada / {horizon} bln",
                                  "#DC2626" if warn_n else "#22C55E")
                    mx = max(fc["Batas Atas 95%"].max(), 1)
                    rows = []
                    for idx, r in fc.head(3).iterrows():
                        cat, _ = kategori(r["Prediksi (mm)"])
                        w = r["Peringatan Dini"]
                        is_w = w != "Aman"
                        wc = "#DC2626" if "lebat" in w else "#D97706" if "kering" in w else "#64748B"
                        bar_c = wc if is_w else C.ACTUAL_COLOR
                        rows.append(
                            f'<div class="fc-row"><span class="m">{ym(idx)}</span>'
                            f'<div style="flex:1;margin:0 8px"><div style="display:flex;justify-content:space-between">'
                            f'<span class="tag" style="background:{wc}1A;color:{wc}">{w if is_w else cat}</span>'
                            f'<span class="v">{fmt(r["Prediksi (mm)"], 0)} mm</span></div>'
                            f'<div class="bar"><div style="width:{min(r["Prediksi (mm)"] / mx * 100, 100):.0f}%;'
                            f'background:{bar_c}"></div></div>'
                            f'<div style="font-size:11px;color:var(--muted);margin-top:2px">{r["Sifat Hujan"]} '
                            f'({fmt(r["% Normal"], 0)}%)</div></div></div>')
                    st.markdown("".join(rows), unsafe_allow_html=True)
                    st.button("Prakiraan Lengkap & Ekspor", icon=":material/arrow_forward:", width="stretch",
                              on_click=goto, args=("Prediksi (Forecast)",), key="dash_go_fc")

            if dc["show_diag"]:
                with st.container(border=True):
                    ok = adf_s["Stasioner"]
                    widget_header("Diagnostik Model & ADF", mname, "#22C55E" if ok else "#D97706")
                    span_txt = f"{ym(res['train'].index[0])}–{ym(res['train'].index[-1])} / {ym(res['test'].index[0])}–{ym(res['test'].index[-1])}"
                    info_rows = [
                        ("MAE / RMSE", f"{fmt(met['MAE'])} / {fmt(met['RMSE'])} mm"),
                        ("sMAPE / R²", f"{fmt(met['sMAPE'])}% / {fmt(met['R2'], 4)}"),
                        ("ADF (D=1)", f"p = {fmt(adf_s['p-value'], 4)} ({'Stasioner' if ok else 'Belum'})"),
                        ("Train / Test", span_txt),
                    ]
                    if is_sarima(res):
                        info_rows.append(("AIC / Ljung-Box", f"{fmt(res['aic'])} / p={fmt(res['ljungbox_p'], 3)}"))
                    else:
                        lp = res["params"]
                        info_rows.append(("Arsitektur", f"{res['kind']} {lp['layers']}×{lp['hidden']} ({lp['n_models']}x)"))
                    html_rows = "".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in info_rows)
                    st.markdown(html_rows, unsafe_allow_html=True)
                    st.button("Bandingkan Semua Model", icon=":material/compare:", width="stretch",
                              on_click=goto, args=("Perbandingan Model",), key="dash_go_cmp")

    if dc["show_kpi"] and dc["kpi_pos"] == "Bawah":
        _render_kpi()

elif page == "Upload Data":
    page_header("Upload Data", "Masukkan dataset curah hujan untuk dianalisis dan dimodelkan.")
    _, mid, _ = st.columns([1, 2, 1])
    with mid, st.container(border=True):
        st.markdown(f"<div style='text-align:center;margin:6px 0'>{svg_icon('upload', 40, C.PRIMARY, 1.6)}</div>"
                    "<h3 style='text-align:center;margin:0'>Upload Dataset Curah Hujan</h3>"
                    "<p style='text-align:center;color:var(--muted)'>Format Excel (.xlsx) atau CSV (.csv). "
                    "Wajib ada kolom tanggal dan kolom "
                    f"<b>{C.TARGET_COLUMN}</b> (curah hujan, mm). Data harian otomatis "
                    "diubah menjadi bulanan.</p>", unsafe_allow_html=True)
        up = st.file_uploader("Drag & drop file di sini", type=["csv", "xlsx"])
        st.caption(f"Ukuran maksimal file: {C.MAX_UPLOAD_MB} MB")
        if up is not None:
            try:
                df = read_file(up.name, up.getvalue())
                if C.TARGET_COLUMN not in df.columns:
                    st.error(f"Kolom '{C.TARGET_COLUMN}' tidak ditemukan. Kolom: {list(df.columns)}")
                else:
                    st.dataframe(df.head(10), width="stretch")
                    if st.button("Gunakan dataset ini", type="primary", width="stretch",
                                 icon=":material/check_circle:"):
                        ss.raw, ss.source = df, up.name
                        for k in ("order", "sorder", "forecast"):
                            ss.pop(k, None)
                        st.toast("Dataset dipakai. Model dihitung ulang.", icon=":material/check_circle:")
                        st.rerun()
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
        if st.button("Kembalikan ke dataset bawaan", width="stretch", icon=":material/restart_alt:"):
            for k in ("raw", "order", "sorder", "forecast"):
                ss.pop(k, None)
            st.rerun()
    st.subheader("Data yang sedang dipakai")
    st.caption(f"{ss.source} — {len(ss.raw):,} baris, {ss.raw.shape[1]} kolom")
    st.dataframe(ss.raw.head(20), width="stretch")

elif page == "Praproses Data":
    page_header("Praproses Data", "Pembersihan data dan agregasi ke data bulanan.")
    c = st.columns(4)
    with c[0]:
        kpi_card("file", "#2563EB", "Baris Awal", f"{prep_log['baris_awal']:,}", prep_log["frekuensi_asal"])
    with c[1]:
        kpi_card("alert", "#DC2626", "Nilai Kosong", f"{prep_log['nilai_kosong']}", "diinterpolasi")
    with c[2]:
        kpi_card("minus", "#F59E0B", "Nilai Negatif", f"{prep_log['nilai_negatif']}", "dijadikan 0 mm")
    with c[3]:
        kpi_card("calendar", "#16A34A", "Data Bulanan", f"{prep_log['jumlah_bulan']}", "hasil agregasi")
    st.write("")
    st.markdown(f"""
**Langkah praproses:**
1. Konversi kolom tanggal, urutkan, hapus tanggal tidak valid ({prep_log['tanggal_tidak_valid']}) dan duplikat ({prep_log['duplikat']}).
2. Isi nilai kosong dengan interpolasi linier.
3. Nilai curah hujan negatif (artefak reanalysis ERA5) dijadikan 0.
4. Agregasi bulanan: **{C.TARGET_COLUMN} dijumlah** (mm/bulan), variabel lain **dirata-rata**.
""")
    st.subheader("Data bulanan hasil praproses")
    st.dataframe(monthly.round(2), width="stretch", height=380)
    st.subheader("Statistik deskriptif")
    st.dataframe(monthly.describe().T.round(2), width="stretch")

elif page == "Analisis Time Series":
    page_header("Analisis Time Series", "Pola tren dan musiman curah hujan bulanan.")
    show(line_actual(380, "Curah Hujan Bulanan", rangeslider=True))
    c = st.columns(2)
    dfm = series.to_frame("RR")
    dfm["Bulan"] = pd.Categorical([MONTHS[m - 1] for m in dfm.index.month], MONTHS, ordered=True)
    fig = px.box(dfm.sort_values("Bulan"), x="Bulan", y="RR", color_discrete_sequence=[C.ACTUAL_COLOR])
    show(style_fig(fig, "Sebaran Curah Hujan per Bulan", unified=False), c[0])
    yearly = series.groupby(series.index.year).sum()
    fig = px.bar(x=yearly.index, y=yearly.values, labels={"x": "Tahun", "y": "Total (mm)"},
                 color_discrete_sequence=[C.ACTUAL_COLOR])
    show(style_fig(fig, "Total Curah Hujan Tahunan"), c[1])
    dec = seasonal_decompose(series, model="additive", period=C.SEASONAL_PERIOD)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.06,
                        subplot_titles=("Tren", "Musiman", "Residual"))
    for i, comp in enumerate([dec.trend, dec.seasonal, dec.resid], start=1):
        fig.add_scatter(x=comp.index, y=comp, line=dict(color=C.ACTUAL_COLOR, width=1.6),
                        showlegend=False, row=i, col=1, hovertemplate="%{y:.1f}")
    show(style_fig(fig, "Dekomposisi Aditif", 560))

elif page == "Uji Stasioneritas (ADF)":
    page_header("Uji Stasioneritas (ADF)", "Augmented Dickey-Fuller test. H0: data tidak stasioner.")
    c = st.columns(2)
    for col, title, r in [(c[0], "Data Asli", adf), (c[1], f"Setelah Differencing Musiman (lag {C.SEASONAL_PERIOD})", adf_s)]:
        with col:
            rows_panel(title, [(k, fmt(v, 4) if isinstance(v, float) else str(v))
                               for k, v in r.items() if k != "Stasioner"],
                       badge="Stasioner (p < 0,05)" if r["Stasioner"] else "Tidak stasioner (p ≥ 0,05)",
                       warn=not r["Stasioner"], icon="activity")
    st.write("")
    st.info("Kesimpulan: jika data asli belum stasioner tetapi stasioner setelah differencing musiman, "
            "gunakan d = 0 dan D = 1 pada model SARIMA.", icon=":material/lightbulb:")
    fig = go.Figure(go.Scatter(x=series.index, y=series.diff(C.SEASONAL_PERIOD),
                               line=dict(color=C.ACTUAL_COLOR), hovertemplate="%{y:.1f}"))
    show(style_fig(fig, "Seri setelah differencing musiman"))

elif page == "Identifikasi Model":
    page_header("Identifikasi Model", "Plot ACF/PACF dan pencarian model otomatis (Auto ARIMA).")
    a, p, conf = M.acf_pacf(series.diff(C.SEASONAL_PERIOD))
    c = st.columns(2)
    for col, vals, title in [(c[0], a, "ACF"), (c[1], p, "PACF")]:
        fig = go.Figure(go.Bar(x=list(range(len(vals))), y=vals, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>",
                               marker_color=[C.PRED_COLOR if abs(v) > conf and i else C.ACTUAL_COLOR
                                             for i, v in enumerate(vals)]))
        fig.add_hline(y=conf, line_dash="dash", line_color="#DC2626")
        fig.add_hline(y=-conf, line_dash="dash", line_color="#DC2626")
        fig.update_xaxes(title="Lag")
        show(style_fig(fig, f"{title} (setelah differencing musiman)", unified=False), col)
    st.caption("Batang oranye = lag signifikan (di luar batas kepercayaan 95%).")
    st.subheader("Auto ARIMA – kandidat model (urut AIC)")
    grid = cached_grid(train_s, 0)
    st.dataframe(grid[["Model", "AIC", "BIC"]].round(2), width="stretch", height=320)
    if st.button(f"Pakai model terbaik: {grid.iloc[0]['Model']}", type="primary",
                 icon=":material/auto_awesome:"):
        ss.order = tuple(int(x) for x in grid.iloc[0]["order"])
        ss.sorder = tuple(int(x) for x in grid.iloc[0]["sorder"])
        st.toast("Model diterapkan. Lihat menu Evaluasi Model.", icon=":material/check_circle:")
        st.rerun()

elif page == "Pelatihan Model":
    page_header("Pelatihan Model", "Atur parameter SARIMA, SARIMAX, LSTM, dan GRU lalu latih model.",
                chip=f"Model aktif · {mname}")
    years = sorted(set(series.index.year))
    tab_s, tab_x, tab_l, tab_g = st.tabs([":material/show_chart: SARIMA", ":material/hub: SARIMAX (eksogen)",
                                          ":material/neurology: LSTM", ":material/memory: GRU"])
    with tab_s, st.form("train"):
        st.caption("Orde (p,d,q)(P,D,Q)s dipakai bersama oleh SARIMA dan SARIMAX.")
        c = st.columns(6)
        p_ = c[0].number_input("p", 0, 5, ss.order[0]); d_ = c[1].number_input("d", 0, 2, ss.order[1])
        q_ = c[2].number_input("q", 0, 5, ss.order[2]); P_ = c[3].number_input("P", 0, 3, ss.sorder[0])
        D_ = c[4].number_input("D", 0, 2, ss.sorder[1]); Q_ = c[5].number_input("Q", 0, 3, ss.sorder[2])
        ts = st.selectbox("Data testing mulai tahun (berlaku untuk semua model)", years[2:],
                          index=years[2:].index(int(ss.test_start[:4]))
                          if int(ss.test_start[:4]) in years[2:] else len(years[2:]) - 2)
        if st.form_submit_button("Train Model", type="primary", icon=":material/play_arrow:"):
            ss.order, ss.sorder = (p_, d_, q_), (P_, D_, Q_, C.SEASONAL_PERIOD)
            ss.test_start = f"{ts}-01-01"
            ss.forecast = None
            st.rerun()
    with tab_x:
        cands = [c for c in monthly.columns if c != C.TARGET_COLUMN]
        if not cands:
            st.warning("Dataset tidak memiliki variabel selain curah hujan, SARIMAX tidak tersedia.",
                       icon=":material/warning:")
        else:
            corr = monthly.corr()[C.TARGET_COLUMN].drop(C.TARGET_COLUMN)
            with st.form("train_x"):
                ex = st.multiselect("Variabel eksogen", cands, default=[c for c in ss.exog if c in cands],
                                    format_func=lambda v: f"{v} (r = {corr[v]:+.2f})")
                mode = st.radio("Nilai eksogen pada periode uji", ["klimatologi", "aktual"],
                                index=["klimatologi", "aktual"].index(ss.exog_test), horizontal=True,
                                format_func=lambda v: {"klimatologi": "Klimatologi (realistis)",
                                                       "aktual": "Aktual / observasi (eksogen diketahui)"}[v])
                st.caption("Untuk prakiraan ke depan, eksogen selalu diisi klimatologi (rata-rata bulan yang "
                           "sama) karena nilai sebenarnya belum diketahui. Mode *aktual* menunjukkan batas atas "
                           "akurasi bila eksogen dapat diprakirakan sempurna. Hindari memilih variabel yang "
                           "saling berkorelasi sangat tinggi (multikolinearitas).")
                if st.form_submit_button("Train SARIMAX", type="primary", icon=":material/play_arrow:"):
                    if not ex:
                        st.error("Pilih minimal satu variabel eksogen.")
                    else:
                        ss.exog, ss.exog_test, ss.forecast = ex, mode, None
                        st.rerun()
    def _rnn_form(tab, kind: str, state_key: str):
        with tab, st.form(f"train_{state_key}"):
            rp = ss[state_key]
            c = st.columns(4)
            w_ = c[0].number_input("Window (bulan)", 3, 36, rp["window"], key=f"{state_key}_w",
                                   help=f"Jumlah bulan sebelumnya yang dibaca {kind} untuk memprediksi 1 bulan.")
            h_ = c[1].select_slider(f"Unit {kind}", [8, 16, 32, 64, 128], rp["hidden"], key=f"{state_key}_h")
            l_ = c[2].number_input(f"Lapisan {kind}", 1, 3, rp["layers"], key=f"{state_key}_l")
            dr_ = c[3].slider("Dropout", 0.0, 0.5, float(rp["dropout"]), 0.05, key=f"{state_key}_dr")
            c = st.columns(4)
            ep_ = c[0].number_input("Epoch", 50, 2000, rp["epochs"], step=50, key=f"{state_key}_ep")
            lr_ = c[1].select_slider("Learning rate", [0.001, 0.003, 0.005, 0.01, 0.02, 0.05], rp["lr"],
                                     key=f"{state_key}_lr")
            n_ = c[2].number_input("Ensemble (jumlah model)", 1, 10, rp["n_models"], key=f"{state_key}_n")
            sd_ = c[3].number_input("Seed", 0, 9999, rp["seed"], key=f"{state_key}_sd")
            st.caption("Input: curah hujan (log1p, distandardisasi) + sin/cos bulan. Prediksi periode uji dibuat "
                       "rekursif tanpa melihat data uji. Interval 95% dari Monte Carlo Dropout + noise residual.")
            if st.form_submit_button(f"Train {kind}", type="primary", icon=":material/play_arrow:"):
                ss[state_key] = dict(window=int(w_), hidden=int(h_), layers=int(l_), dropout=float(dr_),
                                     epochs=int(ep_), lr=float(lr_), n_models=int(n_), seed=int(sd_))
                ss.forecast = None
                st.rerun()

    _rnn_form(tab_l, "LSTM", "lstm")
    _rnn_form(tab_g, "GRU", "gru")

    st.success(f"Model aktif: **{mname}** — training {len(res['train'])} bulan, testing {len(res['test'])} bulan. "
               "Ganti model aktif di sidebar.", icon=":material/check_circle:")
    if is_sarima(res):
        c = st.columns(4)
        c[0].metric("AIC", fmt(res["aic"]), border=True); c[1].metric("BIC", fmt(res["bic"]), border=True)
        c[2].metric("Log Likelihood", fmt(res["llf"]), border=True)
        c[3].metric("Ljung-Box p (lag 12)", fmt(res["ljungbox_p"], 4), border=True)
        with st.expander("Ringkasan statistik model (statsmodels)"):
            st.text(res["result"].summary().as_text())
    else:
        c = st.columns(4)
        c[0].metric("Parameter per jaringan", f"{res['n_params']:,}", border=True)
        c[1].metric("Ensemble", f"{res['params']['n_models']} model", border=True)
        c[2].metric("MSE training", fmt(res["train_loss"], 4), border=True)
        c[3].metric("RMSE uji", f"{fmt(met['RMSE'])} mm", border=True)

elif page == "Evaluasi Model":
    page_header("Evaluasi Model", f"Kinerja {mname} pada data testing.", chip=mname)
    c = st.columns(5)
    for col, (k, v, u) in zip(c, [("MAE", met["MAE"], " mm"), ("RMSE", met["RMSE"], " mm"),
                                  ("MAPE", met["MAPE"], " %"), ("sMAPE", met["sMAPE"], " %"),
                                  ("R²", met["R2"], "")]):
        col.metric(k, fmt(v, 4 if k == "R²" else 2) + u, border=True)
    st.caption("Catatan: MAPE bisa sangat besar pada bulan kering (curah hujan mendekati 0 mm), "
               "karena itu sMAPE ikut ditampilkan sebagai pembanding.")
    show(line_test(360))
    resid = res["resid"]
    c = st.columns(3)
    fig = go.Figure(go.Scatter(x=resid.index, y=resid, line=dict(color=C.ACTUAL_COLOR), hovertemplate="%{y:.1f}"))
    show(style_fig(fig, "Residual Model (Training)"), c[0])
    fig = px.histogram(resid, nbins=25, color_discrete_sequence=[C.ACTUAL_COLOR])
    fig.update_layout(showlegend=False)
    show(style_fig(fig, "Distribusi Residual", unified=False), c[1])
    fig = px.scatter(x=res["test"], y=res["pred"], labels={"x": "Aktual (mm)", "y": "Prediksi (mm)"},
                     color_discrete_sequence=[C.PRED_COLOR])
    lim = float(max(res["test"].max(), res["pred"].max()))
    fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(color=SOFT, dash="dot"))
    show(style_fig(fig, "Aktual vs Prediksi (garis ideal)", unified=False), c[2])
    tbl = pd.DataFrame({"Aktual (mm)": res["test"], "Prediksi (mm)": res["pred"]})
    tbl["Error (mm)"] = tbl["Aktual (mm)"] - tbl["Prediksi (mm)"]
    tbl.index = [ym(i) for i in tbl.index]
    tbl.index.name = "Bulan"
    st.dataframe(tbl.round(2), width="stretch")

elif page == "Perbandingan Model":
    page_header("Perbandingan Model", "SARIMA vs SARIMAX vs LSTM vs GRU pada periode uji yang sama "
                f"({ym(test_s.index[0])} – {ym(test_s.index[-1])}, {len(test_s)} bulan).",
                chip=f"Model aktif · {mname}")
    if "SARIMAX" not in AVAILABLE:
        st.info("SARIMAX tidak tersedia karena dataset tidak memiliki variabel eksogen.", icon=":material/info:")
    allres = {k: get_result(k) for k in AVAILABLE}
    cmp = compare_table(allres)
    best = cmp["RMSE"].idxmin()

    c = st.columns(len(AVAILABLE) + 1)
    for col, k in zip(c, AVAILABLE):
        m_ = allres[k]["metrics"]
        with col:
            kpi_card("cpu", C.MODEL_COLORS[k], k, f"RMSE {fmt(m_['RMSE'], 1)}",
                     f"MAE {fmt(m_['MAE'], 1)} · sMAPE {fmt(m_['sMAPE'], 1)} % · R² {fmt(m_['R2'], 3)}",
                     tag=("Terbaik", "#15803D") if k == best else None,
                     spark=(allres[k]["test"] - allres[k]["pred"]).abs().values)
    with c[-1]:
        kpi_card("target", "#15803D", "Model terbaik (RMSE)", best, name_of(best))
        if best != ss.active_model:
            st.button(f"Jadikan {best} model aktif", icon=":material/check_circle:", width="stretch",
                      on_click=lambda b=best: (ss.__setitem__("sb_model", b), _model_changed()))

    st.write("")
    err_cols = ["MAE", "RMSE", "MAPE", "sMAPE"]
    st.dataframe(
        cmp.style.format({**{k: "{:.2f}" for k in err_cols}, "R²": "{:.4f}",
                          "AIC": lambda v: "–" if pd.isna(v) else f"{v:.2f}"})
        .highlight_min(subset=err_cols, props="font-weight:700;color:#16A34A")
        .highlight_max(subset=["R²"], props="font-weight:700;color:#16A34A"),
        width="stretch")
    st.caption("Hijau tebal = nilai terbaik per metrik. AIC hanya sebanding antar model statistik "
               "(SARIMA/SARIMAX) dengan data yang sama; LSTM dan GRU tidak memiliki AIC. "
               f"SARIMAX periode uji memakai eksogen **{ss.exog_test}** "
               "(ubah di Pelatihan Model › SARIMAX).")

    left, right = st.columns([2, 1])
    with left, st.container(border=True):
        fig = go.Figure()
        fig.add_scatter(x=test_s.index, y=test_s, name="Aktual", mode="lines+markers",
                        line=dict(color=C.ACTUAL_COLOR, width=2.6), marker=dict(size=6),
                        hovertemplate="%{y:.1f} mm")
        for k, r in allres.items():
            fig.add_scatter(x=r["pred"].index, y=r["pred"], name=k, mode="lines+markers",
                            line=dict(color=C.MODEL_COLORS[k], width=2, dash="dash"), marker=dict(size=5),
                            hovertemplate="%{y:.1f} mm")
        fig.update_yaxes(title="Curah Hujan (mm)")
        show(style_fig(fig, "Aktual vs Prediksi Data Uji", 380))
    with right, st.container(border=True):
        long = cmp[["MAE", "RMSE"]].reset_index().melt(id_vars="Model", var_name="Metrik", value_name="mm")
        fig = px.bar(long, x="Metrik", y="mm", color="Model", barmode="group", text_auto=".0f",
                     color_discrete_map=C.MODEL_COLORS)
        show(style_fig(fig, "MAE & RMSE (lebih kecil lebih baik)", 380, unified=False))

    c = st.columns(2)
    with c[0], st.container(border=True):
        fig = go.Figure()
        for k, r in allres.items():
            e = (r["test"] - r["pred"]).abs()
            fig.add_bar(x=e.index, y=e, name=k, marker_color=C.MODEL_COLORS[k], hovertemplate="%{y:.1f} mm")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="|Error| (mm)")
        show(style_fig(fig, "Error Absolut per Bulan", 340))
    with c[1], st.container(border=True):
        h = st.select_slider("Horizon prakiraan", [6, 12, 18, 24], 12, format_func=lambda v: f"{v} bln",
                             key="cmp_h")
        fig = go.Figure()
        hist = series[-24:]
        fig.add_scatter(x=hist.index, y=hist, name="Aktual", line=dict(color=C.ACTUAL_COLOR, width=2),
                        hovertemplate="%{y:.1f} mm")
        fcs = {k: forecast_of(k, h) for k in AVAILABLE}
        for k, f_ in fcs.items():
            fig.add_scatter(x=f_.index, y=f_["Prediksi (mm)"], name=k, mode="lines+markers",
                            line=dict(color=C.MODEL_COLORS[k], width=2), marker=dict(size=4),
                            hovertemplate="%{y:.1f} mm")
        fig.add_vline(x=series.index[-1], line_dash="dot", line_color=T["faint"])
        fig.update_yaxes(title="mm / bulan")
        show(style_fig(fig, "Prakiraan ke Depan per Model", 300))
    tbl = pd.DataFrame({k: f_["Prediksi (mm)"] for k, f_ in fcs.items()})
    tbl.index = [ym(i) for i in tbl.index]
    tbl.index.name = "Bulan"
    with st.expander("Tabel prakiraan per model (mm)"):
        st.dataframe(tbl.round(1), width="stretch")
    st.caption("Catatan: periode uji hanya 24 bulan dan data training ±96 bulan, sehingga selisih kecil antar "
               "model belum tentu bermakna. LSTM/GRU umumnya butuh data lebih panjang; hasilnya juga dipengaruhi "
               "seed dan hyperparameter (atur di Pelatihan Model › LSTM / GRU).")

elif page == "Prediksi (Forecast)":
    page_header("Prediksi (Forecast)", f"Prakiraan curah hujan dengan {mname} (dilatih ulang pada seluruh data).",
                chip=mname)
    c = st.columns([3, 1])
    h = c[0].slider("Jumlah bulan ke depan", 1, 36, 12)
    c[1].write("")
    if c[1].button("Jalankan Forecast", type="primary", width="stretch", icon=":material/play_arrow:"):
        ss.forecast = forecast_of(ss.active_model, h)
        ss.history.append({"Waktu": datetime.now().strftime("%Y-%m-%d %H:%M"), "Dataset": ss.source,
                           "Model": mname, "Horizon (bulan)": h,
                           "Periode": f"{ym(ss.forecast.index[0])} – {ym(ss.forecast.index[-1])}",
                           "Rata-rata Prediksi (mm)": round(ss.forecast.iloc[:, 0].mean(), 2),
                           "MAPE Uji (%)": round(met["MAPE"], 2)})
        st.toast("Forecast selesai dan disimpan ke riwayat.", icon=":material/check_circle:")
    fc = ss.forecast
    if fc is not None:
        efc = enrich_forecast(fc)
        k = st.columns(4)
        k[0].metric("Total prakiraan", f"{fmt(efc['Prediksi (mm)'].sum(), 0)} mm", border=True)
        k[1].metric("Bulan terbasah", ym(efc["Prediksi (mm)"].idxmax()),
                    f"{fmt(efc['Prediksi (mm)'].max(), 0)} mm", delta_color="off", border=True)
        k[2].metric("Waspada hujan lebat", int(efc["Peringatan Dini"].str.contains("lebat").sum()), border=True)
        k[3].metric("Waspada kekeringan", int(efc["Peringatan Dini"].str.contains("kering").sum()), border=True)
        show(forecast_figure(fc))
        out = efc[["Prediksi (mm)", "Kategori", "Sifat Hujan", "Peringatan Dini", "% Normal",
                   "Normal (mm)", "Batas Bawah 95%", "Batas Atas 95%"]].copy()
        out.index = [ym(i) for i in out.index]
        st.dataframe(
            out, width="stretch",
            column_config={
                "Prediksi (mm)": st.column_config.ProgressColumn(
                    "Prediksi (mm)", format="%.1f", min_value=0, max_value=float(out["Batas Atas 95%"].max())),
                "Batas Bawah 95%": st.column_config.NumberColumn(format="%.1f"),
                "Batas Atas 95%": st.column_config.NumberColumn(format="%.1f"),
                "Normal (mm)": st.column_config.NumberColumn(format="%.1f"),
                "% Normal": st.column_config.NumberColumn(format="%.0f%%"),
                "Peringatan Dini": st.column_config.TextColumn(width="large"),
            })
        st.caption("Kategori BMKG: Rendah < 100, Menengah 100–300, Tinggi 300–500, Sangat Tinggi > 500 mm/bulan. "
                   f"Sifat hujan: Bawah Normal < {C.SIFAT_LOW}%, Normal {C.SIFAT_LOW}–{C.SIFAT_HIGH}%, "
                   f"Atas Normal > {C.SIFAT_HIGH}% dari rata-rata bulan yang sama.")
    else:
        st.info("Klik **Jalankan Forecast** untuk membuat prediksi.", icon=":material/info:")

elif page == "Visualisasi":
    page_header("Visualisasi", "Visualisasi tambahan curah hujan dan variabel cuaca.")
    pv = series.to_frame("RR")
    pv["Tahun"], pv["Bulan"] = pv.index.year, pv.index.month
    heat = pv.pivot(index="Tahun", columns="Bulan", values="RR")
    heat.columns = MONTHS[: heat.shape[1]]
    fig = px.imshow(heat, color_continuous_scale=T["scale"], aspect="auto", text_auto=".0f",
                    labels=dict(color="mm", x="Bulan", y="Tahun"))
    fig.update_yaxes(dtick=1)
    show(style_fig(fig, "Heatmap Curah Hujan (Tahun × Bulan)", 440, unified=False))
    c = st.columns(2)
    fig = px.bar(x=MONTHS, y=clim.values, labels={"x": "Bulan", "y": "Rata-rata (mm)"},
                 color=clim.values, color_continuous_scale=T["scale"])
    fig.update_layout(coloraxis_showscale=False)
    show(style_fig(fig, "Klimatologi Bulanan (Rata-rata)"), c[0])
    corr = monthly.corr()[C.TARGET_COLUMN].drop(C.TARGET_COLUMN).sort_values()
    fig = px.bar(x=corr.values, y=corr.index, orientation="h",
                 color=corr.values, color_continuous_scale="RdBu", range_color=[-1, 1],
                 labels={"x": "Korelasi", "y": ""}, text=[f"{v:+.2f}" for v in corr.values])
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(range=[-1.15, 1.15])
    show(style_fig(fig, f"Korelasi {C.TARGET_COLUMN} dengan Variabel Lain", unified=False), c[1])
    others = [col for col in monthly.columns if col != C.TARGET_COLUMN]
    if others:
        var = st.segmented_control("Bandingkan curah hujan dengan", others, default=others[0], key="viz_var") or others[0]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=series.index, y=series, name=C.TARGET_COLUMN, marker_color=T["bar_soft"],
                    hovertemplate="%{y:.1f} mm")
        fig.add_scatter(x=monthly.index, y=monthly[var], name=var, line=dict(color=C.PRED_COLOR, width=2),
                        secondary_y=True, hovertemplate="%{y:.2f}")
        fig.update_yaxes(title_text="mm", secondary_y=False)
        fig.update_yaxes(title_text=var, secondary_y=True, showgrid=False)
        show(style_fig(fig, f"{C.TARGET_COLUMN} vs {var}", 360))
    st.caption("Keterangan: T2M suhu, D2M titik embun, RH kelembapan, WS10 angin, SP tekanan, "
               "SSR radiasi matahari, ET evapotranspirasi, CC tutupan awan.")

elif page == "Simpan & Ekspor":
    page_header("Simpan & Ekspor", "Unduh data dan hasil pemodelan.")
    evalt = pd.DataFrame({"Aktual (mm)": res["test"], "Prediksi (mm)": res["pred"]})
    mt = pd.DataFrame([{"Model": mname, **{k: round(v, 4) for k, v in met.items()},
                        "AIC": res.get("aic"), "BIC": res.get("bic")}]).set_index("Model")
    inc_cmp = st.toggle("Sertakan perbandingan SARIMA · SARIMAX · LSTM · GRU di file Excel", value=False,
                        help="Melatih semua model bila belum (LSTM/GRU ±20 detik).")
    c = st.columns(3)
    c[0].download_button("Data Bulanan (CSV)", monthly.to_csv().encode(), "data_bulanan.csv",
                         width="stretch", icon=":material/download:")
    c[1].download_button("Hasil Evaluasi (CSV)", evalt.to_csv().encode(), "evaluasi_testing.csv",
                         width="stretch", icon=":material/download:")
    if ss.forecast is not None:
        c[2].download_button("Hasil Forecast (CSV)", enrich_forecast(ss.forecast).to_csv().encode(),
                             "forecast.csv", width="stretch", icon=":material/download:")
    else:
        c[2].button("Forecast belum dibuat", disabled=True, width="stretch", icon=":material/block:")
    sheets = {"Data Bulanan": monthly, "Evaluasi": evalt, "Metrik": mt}
    if ss.forecast is not None:
        sheets["Forecast"] = enrich_forecast(ss.forecast)
    if inc_cmp:
        allres = {k: get_result(k) for k in AVAILABLE}
        sheets["Perbandingan Metrik"] = compare_table(allres)
        sheets["Perbandingan Uji"] = pd.DataFrame({"Aktual (mm)": test_s,
                                                   **{k: r["pred"] for k, r in allres.items()}})
        sheets["Perbandingan Forecast"] = pd.DataFrame(
            {k: forecast_of(k, 12)["Prediksi (mm)"] for k in AVAILABLE})
    st.download_button("Unduh Semua (Excel .xlsx)", to_excel(sheets), "PRAKIRA_hasil.xlsx",
                       type="primary", width="stretch", icon=":material/table:")
    st.dataframe(mt, width="stretch")

elif page == "Riwayat Prediksi":
    page_header("Riwayat Prediksi", "Daftar forecast yang dijalankan pada sesi ini.")
    if ss.history:
        st.dataframe(pd.DataFrame(ss.history), width="stretch")
        if st.button("Hapus riwayat", icon=":material/delete:"):
            ss.history = []
            st.rerun()
    else:
        st.info("Belum ada riwayat. Jalankan forecast di menu Prediksi (Forecast).", icon=":material/info:")
    st.caption("Riwayat tersimpan selama sesi browser aktif dan hilang saat halaman dimuat ulang.")

elif page == "Pengaturan":
    page_header("Pengaturan", "Konfigurasi aplikasi.")
    rows_panel("Konfigurasi Aktif", [
        ("Nama Aplikasi", C.APP_NAME), ("Instansi", C.ORG_NAME), ("Kolom target", C.TARGET_COLUMN),
        ("Periode musiman (s)", str(C.SEASONAL_PERIOD)), ("Testing mulai", ss.test_start),
        ("Model aktif", mname), ("Eksogen SARIMAX", ", ".join(exog_cols) or "–"),
        ("Eksogen periode uji", ss.exog_test), ("LSTM", L.LSTMParams(**ss.lstm).label()),
        ("GRU", G.GRUParams(**ss.gru).label()),
        ("Dataset", ss.source),
        ("Tema tampilan", "Gelap" if is_dark() else "Terang"),
        ("Pembuat", C.AUTHOR_NAME), ("Lisensi", "MIT")], icon="layers")
    st.write("")
    st.toggle("Mode gelap", value=is_dark(), key="settings_dark", on_change=_theme_changed,
              args=("settings_dark",))
    st.caption("Pilihan tema disimpan di browser ini dan dipakai lagi saat aplikasi dibuka. "
               "Halaman dimuat ulang sekali agar semua elemen ikut berganti.")
    st.info("Untuk mengganti logo, nama instansi, atau warna: ubah file **config.py** dan timpa "
            "gambar di folder **assets/** (PNG atau SVG), lalu commit & push ke GitHub.",
            icon=":material/info:")
    if st.button("Reset semua model ke pengaturan bawaan", icon=":material/restart_alt:"):
        for k in ("order", "sorder"):
            ss.pop(k, None)
        ss.test_start = C.TEST_START
        ss.exog, ss.exog_test = list(C.EXOG_DEFAULT), C.EXOG_TEST_MODE
        ss.lstm, ss.gru = dict(C.LSTM_DEFAULT), dict(C.GRU_DEFAULT)
        ss.forecast = None
        st.rerun()

# ------------------------------------------------------------------ footer & tema
footer()

if ss.pop("_apply_theme", None) is not None:
    apply_theme_js(ss.want_dark)


@st.fragment(run_every=2)
def _theme_watch():
    """Jika tema diganti lewat menu Streamlit (⋮ › Settings), muat ulang tampilan kustom."""
    if (st.context.theme.type == "dark") != is_dark():
        st.rerun(scope="app")


_theme_watch()
