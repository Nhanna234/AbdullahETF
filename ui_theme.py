"""Visual theme: forest-green sidebar, gold accent, serif headings, cream workspace."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
:root { --forest:#14302a; --forest2:#1d4137; --gold:#b8860b; --cream:#f6f3ea; --ink:#1f2a27; --muted:#6b7a74; --line:#e3dccb; }
html, body, [class*="css"] { font-family:'Inter', system-ui, sans-serif; color:var(--ink); }
.stApp { background: var(--cream); }
h1, h2, h3, .serif { font-family:'Fraunces', Georgia, serif !important; letter-spacing:-.01em; color:var(--ink); }
[data-testid="stSidebar"] { background: var(--forest); }
[data-testid="stSidebar"] * { color:#e8efe9 !important; }
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNavLink"] { border-radius:10px; }
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {
  background: var(--forest2); border-left:3px solid var(--gold); }
.block-container { padding-top: 1.2rem; max-width: 1320px; }
.crumb { color:var(--muted); font-size:.85rem; margin-bottom:6px; }
.pagehead { background:#fff; border:1px solid var(--line); border-left:4px solid var(--gold); border-radius:14px;
            padding:18px 22px; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center; gap:16px; }
.pagehead h1 { margin:0; font-size:2.1rem; font-weight:700; }
.pagehead p { margin:.25rem 0 0 0; color:var(--muted); }
.signal { text-align:right; }
.signal .k { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; }
.signal .v { font-family:'Fraunces', Georgia, serif; font-size:1.7rem; font-weight:700; color:var(--forest); }
.card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; margin-bottom:14px; }
.kpi { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px; height:100%; }
.kpi .lbl { color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.07em; font-weight:600; }
.kpi .val { font-family:'Fraunces', Georgia, serif; color:var(--forest); font-size:1.6rem; font-weight:700; margin-top:4px; }
.kpi .sub { color:var(--muted); font-size:.8rem; margin-top:2px; }
.pos { color:#1f7a4d !important; } .neg { color:#b42318 !important; }
.badge { display:inline-block; padding:5px 12px; border-radius:999px; font-size:.78rem; font-weight:700; letter-spacing:.02em; }
.badge-on { background:#e3f1e8; color:#1f7a4d; border:1px solid #b9dcc6; }
.badge-off { background:#fbe7e4; color:#b42318; border:1px solid #f2c0b9; }
.muted { color:var(--muted); font-size:.88rem; }
.stButton > button[kind="primary"], .stDownloadButton > button { background:var(--forest); color:#fff; border:none; border-radius:10px; }
.stButton > button[kind="primary"]:hover { background:var(--forest2); color:#fff; }
.stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { background:transparent; border-radius:10px 10px 0 0; padding:8px 14px; color:var(--muted); }
.stTabs [aria-selected="true"] { color:var(--forest) !important; font-weight:700; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "") -> None:
    st.markdown(f"""<div class="kpi"><div class="lbl">{label}</div>
    <div class="val {tone}">{value}</div><div class="sub">{sub}</div></div>""", unsafe_allow_html=True)


def header(crumb: str, title: str, sub: str, right_html: str = "") -> None:
    st.markdown(f"""<div class="crumb">{crumb}</div>
    <div class="pagehead"><div><h1>{title}</h1><p>{sub}</p></div>{right_html}</div>""", unsafe_allow_html=True)


def pct(x, d=1):
    import numpy as np
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{d}f}%"


def num(x, d=2):
    import numpy as np
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
