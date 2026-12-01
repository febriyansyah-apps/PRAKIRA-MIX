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


# Palet warna per gaya brand (Cloudflare vs Fortinet) dan mode terang/gelap.
BRAND_THEMES = {
    "Cloudflare": {
        "primary": "#F38020", "sidebar_bg": "#16191F", "sidebar_end": "#101217",
        "active_tint": "rgba(243,128,32,.15)", "radius": "8px",
        "whdr_bg_l": "transparent", "whdr_bg_d": "transparent",
        "whdr_pad": "0 0 8px 0", "whdr_margin": "0 0 10px 0",
        "whdr_size": "13px", "whdr_case": "none", "whdr_radius": "0",
        "bg_l": "#F9FAFB", "bg_d": "#0F1115", "card_l": "#FFFFFF", "card_d": "#16191F",
        "border_l": "#E5E7EB", "border_d": "#262A33",
    },
    "Fortinet": {
        "primary": "#DA291C", "sidebar_bg": "#1A1D24", "sidebar_end": "#111318",
        "active_tint": "rgba(218,41,28,.18)", "radius": "5px",
        "whdr_bg_l": "#F3F4F6", "whdr_bg_d": "#1C2129",
        "whdr_pad": "7px 12px", "whdr_margin": "-16px -16px 10px -16px",
        "whdr_size": "11.5px", "whdr_case": "uppercase", "whdr_radius": "4px 4px 0 0",
        "bg_l": "#F0F2F5", "bg_d": "#0D1117", "card_l": "#FFFFFF", "card_d": "#161B22",
        "border_l": "#DCE1E8", "border_d": "#2B323B",
    },
}
_BRAND = "Cloudflare"


def set_brand(name: str):
    global _BRAND
    _BRAND = name if name in BRAND_THEMES else "Cloudflare"


def brand() -> dict:
    return BRAND_THEMES[_BRAND]


def _palettes() -> dict:
    b = brand()
    return {
        False: {"bg": b["bg_l"], "card": b["card_l"], "whdr": b["whdr_bg_l"], "ink": "#1D1F20", "ink2": "#36393A",
                "muted": "#6B7280", "muted2": "#4B5563", "border": b["border_l"], "line": "#F3F4F6", "track": "#E5E7EB",
                "ok-bg": "#ECFDF3", "ok": "#15803D", "warn-bg": "#FFF7ED", "warn": "#C2410C", "hover": "#F3F4F6",
                "shadow": "rgba(0,0,0,.02)", "shadow2": "rgba(0,0,0,.06)"},
        True: {"bg": b["bg_d"], "card": b["card_d"], "whdr": b["whdr_bg_d"], "ink": "#F3F4F6", "ink2": "#D1D5DB",
               "muted": "#9CA3AF", "muted2": "#9CA3AF", "border": b["border_d"], "line": "#1F232B", "track": "#262A33",
               "ok-bg": "rgba(34,197,94,.14)", "ok": "#4ADE80", "warn-bg": "rgba(243,128,32,.16)", "warn": "#FB923C",
               "hover": "#1E222A", "shadow": "rgba(0,0,0,.2)", "shadow2": "rgba(0,0,0,.4)"},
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
    b = brand()
    pal = _palettes()[_DARK]
    vars_ = "".join(f"--{k}:{v};" for k, v in pal.items())
    pri = b["primary"]
    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{ {vars_} }}
html, body, .stApp {{ font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family:'Material Symbols Rounded' !important; }}
[data-testid="stAppDeployButton"] {{ display:none !important; }}
.foot {{ margin-top:20px; padding:12px 4px 4px; border-top:1px solid var(--border); display:flex;
         justify-content:space-between; gap:8px 16px; flex-wrap:wrap; font-size:12px; color:var(--muted); }}
.foot b {{ color:var(--ink2); }}
.foot a {{ color:{pri if not _DARK else '#60A5FA'}; text-decoration:none; }}
.foot a:hover {{ text-decoration:underline; }}
section[data-testid="stSidebar"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {{
    background:#3A4A66 !important; }}
.st-key-model_row {{ margin:6px 0 8px; padding:8px 10px; border-radius:8px;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }}
.st-key-model_row [data-testid="stWidgetLabel"] p {{ font-size:11.5px; font-weight:600; color:#9CA3AF !important; margin-bottom:4px; }}
.st-key-model_row div[role="radiogroup"] {{
    display:grid !important; grid-template-columns:1fr 1fr; gap:4px 8px; width:100%;
}}
.st-key-model_row div[role="radiogroup"] label {{
    margin:0 !important; padding:2px 0; width:100%; align-items:center;
}}
.st-key-model_row label p {{ font-size:12px; font-weight:500; }}
.st-key-theme_row {{ margin-top:8px; padding:6px 10px; border-radius:8px;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }}
.stApp {{ background:var(--bg); }}
.block-container {{ padding-top:.85rem; padding-bottom:1rem; max-width:1440px; }}
header[data-testid="stHeader"] {{ background:transparent; height:2.2rem; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,{b["sidebar_bg"]} 0%,{b["sidebar_end"]} 100%);
    border-right:1px solid rgba(255,255,255,.06); }}
section[data-testid="stSidebar"] > div:first-child {{ padding-top:0 !important; }}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
    height:auto !important; min-height:0 !important; padding:.35rem .75rem 0 !important; margin-bottom:0 !important;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top:.15rem !important; }}
section[data-testid="stSidebar"] * {{ color:#D1D5DB; }}
section[data-testid="stSidebar"] .stButton button {{
    justify-content:flex-start; border:none; background:transparent; min-height:29px;
    padding:.18rem .65rem; border-radius:6px; font-weight:500; font-size:12.5px; width:100%;
    transition:background .15s ease;
}}
section[data-testid="stSidebar"] .stButton button:hover {{ background:rgba(255,255,255,.07); }}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {{
    background:{b["active_tint"]}; box-shadow:inset 3px 0 0 {pri}; }}
section[data-testid="stSidebar"] .stButton button[kind="primary"] * {{ color:#fff; font-weight:600; }}
section[data-testid="stSidebar"] .stButton {{ margin-bottom:-14px; }}
section[data-testid="stSidebar"] .stButton button > div,
section[data-testid="stSidebar"] .stButton button > div > span {{ justify-content:flex-start !important; width:100%; gap:9px; }}
section[data-testid="stSidebar"] .stButton button p {{ text-align:left; }}
.nav-group {{ font-size:10px; font-weight:700; letter-spacing:1.1px; text-transform:uppercase;
              color:#7F93B0 !important; margin:8px 0 2px 8px; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] {{
    background:transparent !important; border:none !important; box-shadow:none !important; margin:2px 0 -6px !important;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] details {{
    border:none !important; background:transparent !important;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{
    padding:4px 6px !important; border-radius:6px; min-height:28px !important;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{
    background:rgba(255,255,255,.05) !important;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {{
    font-size:11px !important; font-weight:700 !important; letter-spacing:.8px;
    text-transform:uppercase; color:#9CA3AF !important;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
    padding:2px 0 6px 6px !important;
}}

.brand {{ display:flex; align-items:center; gap:9px; padding-bottom:8px; margin:-8px 0 6px;
          border-bottom:1px solid rgba(255,255,255,.08); }}
.brand img {{ width:32px; height:32px; object-fit:contain; }}
.brand .t1 {{ font-weight:700; font-size:13px; letter-spacing:.4px; color:#fff !important; line-height:1.2; }}
.brand .t2 {{ font-size:10px; line-height:1.2; color:#93A5BF !important; }}
.dsinfo {{ background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:8px;
           padding:7px 10px; font-size:11px; line-height:1.5; margin-top:10px; }}
.dsinfo b {{ font-size:11.5px; color:#fff !important; }}
.dsinfo span {{ color:#93A5BF !important; display:inline-block; width:54px; }}

/* Konten */
.ph {{ display:flex; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:10px; flex-wrap:wrap; }}
.page-title {{ font-size:24px !important; line-height:1.15; font-weight:800; color:var(--ink); margin:0; letter-spacing:-.3px; }}
.page-sub {{ color:var(--muted); margin:2px 0 0; font-size:13px; }}
.chip {{ display:inline-flex; align-items:center; gap:6px; background:var(--card); border:1px solid var(--border);
         border-radius:999px; padding:4px 11px; font-size:12px; color:var(--ink2); font-weight:500; }}
.chip .dot {{ width:8px; height:8px; border-radius:50%; background:#22C55E; }}
.card {{ background:var(--card); border-radius:{b["radius"]}; padding:12px 15px; box-shadow:0 1px 2px var(--shadow);
         border:1px solid var(--border); height:100%; }}
.whdr {{ display:flex; align-items:center; justify-content:space-between; background:var(--whdr);
         margin:{b["whdr_margin"]}; padding:{b["whdr_pad"]}; border-bottom:1px solid var(--line);
         border-radius:{b["whdr_radius"]}; font-size:{b["whdr_size"]}; font-weight:700;
         letter-spacing:.2px; text-transform:{b["whdr_case"]}; color:var(--ink); }}
.whdr .wdot {{ width:7px; height:7px; border-radius:50%; display:inline-block; margin-right:7px; }}
.whdr .wmeta {{ font-size:11.5px; font-weight:500; text-transform:none; letter-spacing:0; color:var(--muted); }}
.kpi {{ display:flex; flex-direction:column; gap:5px; min-height:106px; transition:border-color .15s; }}
.kpi:hover {{ border-color:{pri}88; }}
.kpi .top {{ display:flex; align-items:center; gap:8px; }}
.kpi .ic {{ width:30px; height:30px; border-radius:8px; display:flex; align-items:center; justify-content:center; flex-shrink:0; }}
.kpi .lb {{ font-size:12px; color:var(--muted); font-weight:500; }}
.kpi .bot {{ display:flex; flex-direction:column; gap:3px; }}
.kpi .val {{ font-size:20px; font-weight:800; color:var(--ink); line-height:1.15; letter-spacing:-.3px; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.kpi .sub {{ font-size:11px; color:var(--muted); margin-top:1px; }}
.kpi .spark {{ width:100%; height:22px; display:block; }}
.tag {{ display:inline-block; border-radius:6px; padding:1px 7px; font-size:11px; font-weight:600; }}
.panel-title {{ display:flex; align-items:center; gap:8px; font-weight:700; font-size:14.5px; color:var(--ink); margin-bottom:8px; }}
.row {{ display:flex; justify-content:space-between; padding:6px 0; font-size:12.5px;
        border-bottom:1px solid var(--line); color:var(--muted2); }}
.row:last-of-type {{ border-bottom:none; }}
.row b {{ color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums; }}
.badge {{ display:flex; align-items:center; gap:6px; background:var(--ok-bg); color:var(--ok); border-radius:8px;
          padding:7px 10px; font-size:12.5px; margin-top:10px; font-weight:500; }}
.badge.warn {{ background:var(--warn-bg); color:var(--warn); }}
.fc-row {{ display:flex; align-items:center; justify-content:space-between; padding:7px 0; border-bottom:1px solid var(--line); font-size:12.5px; }}
.fc-row:last-child {{ border-bottom:none; }}
.fc-row .m {{ color:var(--ink2); font-weight:600; width:68px; }}
.fc-row .v {{ color:var(--ink); font-weight:700; font-variant-numeric:tabular-nums; }}
.bar {{ height:3px; border-radius:3px; background:var(--track); overflow:hidden; margin-top:4px; }}
.bar > div {{ height:100%; border-radius:6px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:var(--card); border-radius:{b["radius"]}; border-color:var(--border) !important; }}
[data-testid="stMetric"] {{ background:var(--card); }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ font-size:24px !important; font-weight:700;
    white-space:nowrap; overflow:visible !important; text-overflow:clip !important; }}
[data-testid="stMetricLabel"] p {{ font-size:13px; color:var(--muted); }}
.stTabs [data-baseweb="tab-list"] {{ gap:4px; background:var(--bg); padding:4px; border-radius:10px;
    border:1px solid var(--border); margin-bottom:6px; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; font-size:12.5px; padding:5px 12px; border-radius:7px;
    color:var(--muted); border:none !important; background:transparent; transition:all .15s ease; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ background:var(--card); color:var(--ink) !important;
    box-shadow:0 1px 3px var(--shadow); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none !important; }}
[class*="st-key-qa_wrap"] .stButton button {{ background:var(--card); border:1px solid var(--border); color:var(--ink);
    font-weight:600; min-height:46px; border-radius:10px; transition:all .15s; padding:.3rem .5rem; }}
[class*="st-key-qa_wrap"] .stButton button * {{ white-space:nowrap; font-size:13px; }}
[class*="st-key-qa_wrap"] .stButton button:hover {{ border-color:{C.PRIMARY}; color:{C.PRIMARY};
    background:var(--hover); transform:translateY(-1px); }}
[class*="st-key-wf_step"] .stButton button {{ background:var(--card); border:1px solid var(--border); color:var(--ink);
    font-weight:600; min-height:40px; border-radius:10px; transition:all .15s; padding:.25rem .6rem;
    justify-content:flex-start; text-align:left; }}
[class*="st-key-wf_step"] .stButton button * {{ white-space:nowrap; font-size:12.5px; }}
[class*="st-key-wf_step"] .stButton button:hover {{ border-color:{C.PRIMARY}; color:{C.PRIMARY};
    background:var(--hover); transform:translateY(-1px); }}
.wf-hint {{ font-size:11px; color:var(--muted); margin:-6px 0 6px 2px; }}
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


def widget_header(title: str, meta: str = "", dot_color: str = "#22C55E"):
    m = f'<span class="wmeta">{meta}</span>' if meta else ""
    st.markdown(f'<div class="whdr"><span><span class="wdot" style="background:{dot_color}"></span>'
                f'{title}</span>{m}</div>', unsafe_allow_html=True)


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
    card = _palettes()[_DARK]["card"]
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
