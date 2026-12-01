"""Komponen tampilan: CSS, ikon SVG, kartu, panel, dan tema grafik."""
import base64
from pathlib import Path

import numpy as np
import streamlit as st

import config as C

# Ikon garis (gaya Lucide, viewBox 24) - konsisten & profesional, tanpa emoji.
ICONS = {
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "rain": '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M16 14v6M8 14v6M12 16v6"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "trend": '<path d="M22 7 13.5 15.5 8.5 10.5 2 17"/><path d="M16 7h6v6"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>',
    "minus": '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "upload": '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M12 12v9M8 16l4-4 4 4"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
}


def svg_icon(name: str, size: int = 22, color: str = "currentColor", stroke: float = 2) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS.get(name, "")}</svg>')


def img_b64(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    mime = "image/svg+xml" if p.suffix.lower() == ".svg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def sparkline(values, color: str, w: int = 240, h: int = 30) -> str:
    v = np.asarray([x for x in values if x == x], float)
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    rng = hi - lo or 1
    xs = np.linspace(0, w, len(v))
    ys = h - 3 - (v - lo) / rng * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"0,{h} {pts} {w},{h}"
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<polygon points="{area}" fill="{color}" opacity=".10"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>')


# Palet warna konten untuk mode terang & gelap (sidebar tetap gelap di kedua mode).
PALETTES = {
    False: {"bg": "#F4F6FA", "card": "#FFFFFF", "ink": "#0F172A", "ink2": "#334155", "muted": "#64748B",
            "muted2": "#475569", "border": "#E5EAF1", "line": "#F1F5F9", "track": "#EEF2F7",
            "ok-bg": "#ECFDF3", "ok": "#15803D", "warn-bg": "#FEF3C7", "warn": "#92400E", "hover": "#F5F8FF",
            "shadow": "rgba(15,23,42,.04)", "shadow2": "rgba(15,23,42,.08)"},
    True: {"bg": "#0B1220", "card": "#111A2E", "ink": "#E6EDF7", "ink2": "#CBD5E1", "muted": "#94A3B8",
           "muted2": "#A3B1C6", "border": "#22304D", "line": "#1B2741", "track": "#1E2A44",
           "ok-bg": "rgba(34,197,94,.14)", "ok": "#4ADE80", "warn-bg": "rgba(245,158,11,.16)", "warn": "#FBBF24",
           "hover": "#16223A", "shadow": "rgba(0,0,0,.25)", "shadow2": "rgba(0,0,0,.45)"},
}
# Warna grafik yang bergantung tema (dipakai di app.py lewat theme())
PLOT_THEME = {
    False: {"ink": "#0F172A", "text": "#475569", "grid": "#F1F5F9", "axis": "#E2E8F0", "soft": "#94A3B8",
            "faint": "#CBD5E1", "bar_soft": "#BFDBFE", "rs_bg": "#F1F5F9", "rs_active": "#DBEAFE",
            "hover_bg": "#FFFFFF", "scale": "Blues"},
    True: {"ink": "#E6EDF7", "text": "#A3B1C6", "grid": "#1B2741", "axis": "#22304D", "soft": "#64748B",
           "faint": "#334155", "bar_soft": "#1E3A6E", "rs_bg": "#1B2741", "rs_active": "#1E3A6E",
           "hover_bg": "#111A2E",
           "scale": [[0, "#0F1E3A"], [0.35, "#1E3A8A"], [0.7, "#2563EB"], [1, "#7DD3FC"]]},
}
_DARK = False


def set_theme(dark: bool):
    global _DARK
    _DARK = bool(dark)


def theme() -> dict:
    return PLOT_THEME[_DARK]


def is_dark() -> bool:
    return _DARK


def apply_theme_js(dark: bool):
    """Simpan pilihan tema ke kunci localStorage milik Streamlit, lalu muat ulang halaman
    agar seluruh widget (tabel, slider, input) ikut berganti tema."""
    val = "Dark" if dark else "Light"
    st.html("<script>localStorage.setItem('stActiveTheme-' + window.parent.location.pathname + '-v2', "
            f"JSON.stringify('{val}')); window.parent.location.reload();</script>",
            unsafe_allow_javascript=True)


def footer():
    yr = __import__("datetime").date.today().year
    st.markdown(
        f'<div class="foot"><div><b>{C.APP_NAME}</b> · {C.APP_TAGLINE} · © {yr}</div>'
        f'<div>Dibuat oleh <b>{C.AUTHOR_NAME}</b> · '
        f'Dirilis di bawah <a href="{C.LICENSE_URL}" target="_blank">Lisensi MIT</a></div></div>',
        unsafe_allow_html=True)


def inject_css():
    pal = PALETTES[_DARK]
    vars_ = "".join(f"--{k}:{v};" for k, v in pal.items())
    css = f"""
<style>
:root {{ {vars_} }}
.foot {{ margin-top:36px; padding:16px 4px 6px; border-top:1px solid var(--border); display:flex;
         justify-content:space-between; gap:8px 16px; flex-wrap:wrap; font-size:12.5px; color:var(--muted); }}
.foot b {{ color:var(--ink2); }}
.foot a {{ color:{C.PRIMARY if not _DARK else '#60A5FA'}; text-decoration:none; }}
.foot a:hover {{ text-decoration:underline; }}
section[data-testid="stSidebar"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {{
    background:#3A4A66 !important; }}
.st-key-model_row {{ margin-top:22px; padding:8px 12px 2px; border-radius:10px;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }}
.st-key-model_row label p {{ font-size:12.5px; }}
.st-key-theme_row {{ margin-top:14px; padding:8px 12px; border-radius:10px;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }}
.stApp {{ background:var(--bg); }}
.block-container {{ padding-top:1.4rem; padding-bottom:2rem; max-width:1440px; }}
header[data-testid="stHeader"] {{ background:transparent; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,{C.SIDEBAR_BG} 0%,#0B1A30 100%); }}
section[data-testid="stSidebar"] * {{ color:#D6E0EE; }}
section[data-testid="stSidebar"] .stButton button {{
    justify-content:flex-start; border:none; background:transparent; min-height:36px;
    padding:.35rem .75rem; border-radius:8px; font-weight:500; font-size:13.5px; width:100%;
    transition:background .15s ease;
}}
section[data-testid="stSidebar"] .stButton button:hover {{ background:rgba(255,255,255,.07); }}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {{
    background:rgba(59,130,246,.22); box-shadow:inset 3px 0 0 #60A5FA; }}
section[data-testid="stSidebar"] .stButton button[kind="primary"] * {{ color:#fff; font-weight:600; }}
section[data-testid="stSidebar"] .stButton {{ margin-bottom:-12px; }}
section[data-testid="stSidebar"] .stButton button > div,
section[data-testid="stSidebar"] .stButton button > div > span {{ justify-content:flex-start !important; width:100%; gap:10px; }}
section[data-testid="stSidebar"] .stButton button p {{ text-align:left; }}
.nav-group {{ font-size:10.5px; font-weight:700; letter-spacing:1.2px; text-transform:uppercase;
              color:#7F93B0 !important; margin:16px 0 4px 10px; }}

.brand {{ display:flex; align-items:center; gap:10px; padding-bottom:12px; margin-bottom:12px;
          border-bottom:1px solid rgba(255,255,255,.08); }}
.brand img {{ width:38px; height:38px; object-fit:contain; }}
.brand .t1 {{ font-weight:700; font-size:14px; letter-spacing:.5px; color:#fff !important; }}
.brand .t2 {{ font-size:10.5px; line-height:1.25; color:#93A5BF !important; }}
.app {{ display:flex; align-items:center; gap:11px; margin:4px 0 6px; }}
.app img {{ width:42px; height:42px; }}
.app .t1 {{ font-weight:800; font-size:20px; letter-spacing:1px; color:#fff !important; }}
.app .t2 {{ font-size:11px; line-height:1.25; color:#93A5BF !important; }}
.dsinfo {{ background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:10px;
           padding:10px 12px; font-size:11.5px; line-height:1.75; margin-top:22px; }}
.dsinfo b {{ font-size:12px; color:#fff !important; }}
.dsinfo span {{ color:#93A5BF !important; display:inline-block; width:68px; }}

/* Konten */
.ph {{ display:flex; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:16px; flex-wrap:wrap; }}
.page-title {{ font-size:26px !important; line-height:1.2; font-weight:800; color:var(--ink); margin:0; letter-spacing:-.3px; }}
.page-sub {{ color:var(--muted); margin:3px 0 0; font-size:14px; }}
.chip {{ display:inline-flex; align-items:center; gap:6px; background:var(--card); border:1px solid var(--border);
         border-radius:999px; padding:5px 12px; font-size:12.5px; color:var(--ink2); font-weight:500; }}
.chip .dot {{ width:8px; height:8px; border-radius:50%; background:#22C55E; }}
.card {{ background:var(--card); border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px var(--shadow);
         border:1px solid var(--border); height:100%; }}
.kpi {{ display:flex; flex-direction:column; gap:10px; min-height:142px; transition:box-shadow .15s, transform .15s; }}
.kpi:hover {{ box-shadow:0 8px 24px var(--shadow2); transform:translateY(-1px); }}
.kpi .top {{ display:flex; align-items:center; gap:10px; }}
.kpi .ic {{ width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center; flex-shrink:0; }}
.kpi .lb {{ font-size:12.5px; color:var(--muted); font-weight:500; }}
.kpi .bot {{ display:flex; flex-direction:column; gap:6px; }}
.kpi .val {{ font-size:22px; font-weight:800; color:var(--ink); line-height:1.15; letter-spacing:-.3px; white-space:nowrap; }}
.kpi .sub {{ font-size:11.5px; color:var(--muted); margin-top:3px; }}
.kpi .spark {{ width:100%; height:30px; display:block; }}
.tag {{ display:inline-block; border-radius:6px; padding:1px 7px; font-size:11px; font-weight:600; }}
.panel-title {{ display:flex; align-items:center; gap:8px; font-weight:700; font-size:14.5px; color:var(--ink); margin-bottom:8px; }}
.row {{ display:flex; justify-content:space-between; padding:7px 0; font-size:13px;
        border-bottom:1px solid var(--line); color:var(--muted2); }}
.row:last-of-type {{ border-bottom:none; }}
.row b {{ color:var(--ink); font-weight:600; }}
.badge {{ display:flex; align-items:center; gap:6px; background:var(--ok-bg); color:var(--ok); border-radius:8px;
          padding:7px 10px; font-size:12.5px; margin-top:10px; font-weight:500; }}
.badge.warn {{ background:var(--warn-bg); color:var(--warn); }}
.fc-row {{ display:flex; align-items:center; justify-content:space-between; padding:8px 0; border-bottom:1px solid var(--line); font-size:13px; }}
.fc-row:last-child {{ border-bottom:none; }}
.fc-row .m {{ color:var(--ink2); font-weight:600; width:72px; }}
.fc-row .v {{ color:var(--ink); font-weight:700; }}
.bar {{ height:6px; border-radius:6px; background:var(--track); overflow:hidden; margin-top:4px; }}
.bar > div {{ height:100%; border-radius:6px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:var(--card); border-radius:14px; border-color:var(--border) !important; }}
[data-testid="stMetric"] {{ background:var(--card); }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ font-size:24px !important; font-weight:700;
    white-space:nowrap; overflow:visible !important; text-overflow:clip !important; }}
[data-testid="stMetricLabel"] p {{ font-size:13px; color:var(--muted); }}
.stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; font-size:13px; }}
[class*="st-key-qa_wrap"] .stButton button {{ background:var(--card); border:1px solid var(--border); color:var(--ink);
    font-weight:600; min-height:46px; border-radius:10px; transition:all .15s; padding:.3rem .5rem; }}
[class*="st-key-qa_wrap"] .stButton button * {{ white-space:nowrap; font-size:13px; }}
[class*="st-key-qa_wrap"] .stButton button:hover {{ border-color:{C.PRIMARY}; color:{C.PRIMARY};
    background:var(--hover); transform:translateY(-1px); }}
/* ---------- Responsif: tablet (kolom jadi 2 per baris) ---------- */
@media (max-width: 1100px) {{
  [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap !important; row-gap:12px; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:calc(50% - 1rem) !important; flex:1 1 calc(50% - 1rem) !important; }}
  .block-container {{ padding-left:1.2rem; padding-right:1.2rem; }}
}}
/* ---------- Responsif: ponsel (1 kolom, elemen lebih ringkas) ---------- */
@media (max-width: 640px) {{
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:100% !important; flex:1 1 100% !important; }}
  .block-container {{ padding:3.2rem .75rem 1.5rem; }}
  .page-title {{ font-size:21px !important; }}
  .page-sub {{ font-size:13px; }}
  .ph {{ margin-bottom:10px; }}
  .chip {{ font-size:11.5px; padding:4px 10px; }}
  .card {{ padding:13px 14px; border-radius:12px; margin-bottom:4px; }}
  [data-testid="stHorizontalBlock"] {{ row-gap:14px; }}
  .kpi {{ min-height:auto; }}
  .kpi .val {{ font-size:19px; }}
  .row {{ font-size:12.5px; }}
  .row b {{ text-align:right; max-width:60%; }}
  .stTabs [data-baseweb="tab-list"] {{ overflow-x:auto; flex-wrap:nowrap; }}
  .stTabs [data-baseweb="tab"] {{ font-size:12px; padding:6px 8px; white-space:nowrap; }}
  [data-testid="stDataFrame"] {{ font-size:12px; }}
  .js-plotly-plot .rangeselector {{ display:none; }}
  [class*="st-key-qa_wrap"] .stButton button {{ min-height:42px; }}
}}
</style>
"""
    # Baris kosong memutus blok HTML di parser markdown -> hapus agar CSS tidak tampil sebagai teks.
    st.markdown("\n".join(l for l in css.splitlines() if l.strip()), unsafe_allow_html=True)


def page_header(title: str, subtitle: str, chip: str = ""):
    c = f'<span class="chip"><span class="dot"></span>{chip}</span>' if chip else ""
    st.markdown(f'<div class="ph"><div><div class="page-title">{title}</div>'
                f'<div class="page-sub">{subtitle}</div></div>{c}</div>', unsafe_allow_html=True)


def kpi_card(icon: str, color: str, label: str, value: str, sub: str = "",
             spark=None, tag: tuple[str, str] | None = None):
    sp = sparkline(spark, color) if spark is not None else ""
    tg = (f' <span class="tag" style="background:{tag[1]}1A;color:{tag[1]}">{tag[0]}</span>'
          if tag else "")
    st.markdown(f"""
<div class="card kpi">
  <div class="top"><div class="ic" style="background:{color}14">{svg_icon(icon, 19, color)}</div>
    <div class="lb">{label}</div></div>
  <div class="bot"><div><div class="val">{value}</div><div class="sub">{sub}{tg}</div></div>{sp}</div>
</div>""", unsafe_allow_html=True)


def rows_panel(title: str, rows: list[tuple[str, str]], badge: str = "", warn: bool = False,
               icon: str = ""):
    html = "".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in rows)
    ic = svg_icon(icon, 17, C.PRIMARY) if icon else ""
    b = (f'<div class="badge {"warn" if warn else ""}">'
         f'{svg_icon("alert" if warn else "check", 15, "#92400E" if warn else "#15803D")}{badge}</div>'
         if badge else "")
    st.markdown(f'<div class="card"><div class="panel-title">{ic}{title}</div>{html}{b}</div>',
                unsafe_allow_html=True)


PLOT_CONFIG = {"displaylogo": False,
               "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}


def style_fig(fig, title: str = "", height: int = 330, unified: bool = True):
    t = theme()
    card = PALETTES[_DARK]["card"]
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=t["ink"])),
        height=height, margin=dict(l=8, r=8, t=44 if title else 8, b=8),
        paper_bgcolor=card, plot_bgcolor=card,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    font=dict(size=11.5, color=t["text"])),
        font=dict(family="Inter, sans-serif", size=12, color=t["text"]),
        hovermode="x unified" if unified else "closest",
        hoverlabel=dict(bgcolor=t["hover_bg"], bordercolor=t["axis"], font=dict(color=t["ink"], size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=t["axis"], ticks="outside", tickcolor=t["axis"])
    fig.update_yaxes(showgrid=True, gridcolor=t["grid"], zeroline=False)
    fig.update_annotations(font_color=t["ink"])  # judul subplot
    return fig
