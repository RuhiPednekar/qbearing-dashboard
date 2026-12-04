from urllib.parse import quote

import plotly.graph_objects as go
import streamlit as st

CYAN, PURPLE, GREEN, RED, AMBER = "#22D3EE", "#A78BFA", "#34D399", "#FB7185", "#FBBF24"
FONT = "Inter, sans-serif"

# ---------- Vector icon set (24x24, stroke-based) ----------
ICONS = {
    "home": '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "bars": '<line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="16"/>',
    "atom": '<circle cx="12" cy="12" r="1"/><path d="M20.2 20.2c2.04-2.03.02-7.36-4.5-11.9-4.54-4.52-9.87-6.54-11.9-4.5-2.04 2.03-.02 7.36 4.5 11.9 4.54 4.52 9.87 6.54 11.9 4.5Z"/><path d="M15.7 15.7c4.52-4.54 6.54-9.87 4.5-11.9-2.03-2.04-7.36-.02-11.9 4.5-4.52 4.54-6.54 9.87-4.5 11.9 2.03 2.04 7.36.02 11.9-4.5Z"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
}

# Sidebar order must match the page order in app.py
NAV_ICON_ORDER = ["home", "target", "bars", "atom", "activity", "wrench"]


def icon(name, size=18, color="currentColor", stroke=1.8):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:middle">{ICONS[name]}</svg>')


def _mask_url(name):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="black" stroke-width="1.8" stroke-linecap="round" '
           f'stroke-linejoin="round">{ICONS[name]}</svg>')
    return f'url("data:image/svg+xml,{quote(svg)}")'


def _nav_css():
    css = """
[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    display:flex; align-items:center; gap:12px; margin:0;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label p::before {
    content:""; width:18px; height:18px; flex:none; background-color:currentColor; opacity:.75;
    -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat;
    -webkit-mask-size:contain; mask-size:contain;
    -webkit-mask-position:center; mask-position:center;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p::before {
    opacity:1; background-color:#22D3EE;
}
"""
    for i, name in enumerate(NAV_ICON_ORDER, start=1):
        u = _mask_url(name)
        css += (f'[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type({i}) '
                f'p::before {{ -webkit-mask-image:{u}; mask-image:{u}; }}\n')
    return css


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp, button, input, textarea { font-family:'Inter',sans-serif !important; }
.stApp {
    background:
        radial-gradient(900px 500px at 8% -8%, rgba(34,211,238,.14), transparent 60%),
        radial-gradient(800px 500px at 100% 0%, rgba(167,139,250,.16), transparent 55%),
        #070B16;
    color:#E2E8F0;
}
#MainMenu, footer { visibility:hidden; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1400px; }
::-webkit-scrollbar { width:8px; height:8px; }
::-webkit-scrollbar-thumb { background:#243049; border-radius:8px; }

[data-testid="stMarkdownContainer"] p, label { color:#CBD5E1; }
h1,h2,h3,h4 { color:#F8FAFC; letter-spacing:-.01em; }
[data-testid="stMarkdownContainer"] > h3 {
    margin-top:.4rem; padding-left:12px; border-left:3px solid #22D3EE;
}
hr { border-color:rgba(255,255,255,.08) !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0C1426 0%,#0A101F 100%);
    border-right:1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"] div[role="radiogroup"] { gap:6px; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width:100%; padding:10px 14px; border-radius:12px;
    border:1px solid transparent; cursor:pointer; transition:all .18s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background:rgba(255,255,255,.05); }
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display:none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background:linear-gradient(135deg,rgba(34,211,238,.18),rgba(167,139,250,.18));
    border-color:rgba(34,211,238,.45); box-shadow:0 0 18px rgba(34,211,238,.12);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color:#fff; font-weight:600; }

.brand { display:flex; align-items:center; gap:12px; padding:6px 4px 14px; }
.brand-logo {
    width:42px; height:42px; border-radius:12px; display:grid; place-items:center;
    background:linear-gradient(135deg,#0EA5E9,#8B5CF6); box-shadow:0 6px 20px rgba(14,165,233,.35);
}
.brand-name { font-weight:800; font-size:18px; letter-spacing:.04em; color:#F8FAFC; }
.brand-sub  { font-size:10px; letter-spacing:.16em; color:#7C8DA6; }
.side-label { font-size:11px; letter-spacing:.14em; color:#64748B; margin:16px 0 8px; font-weight:600; }

/* ---------- Hero ---------- */
.hero {
    padding:26px 30px; border-radius:20px; margin-bottom:1.2rem;
    background:linear-gradient(120deg,rgba(14,165,233,.16),rgba(139,92,246,.16));
    border:1px solid rgba(255,255,255,.10); box-shadow:0 10px 40px rgba(0,0,0,.25);
}
.hero-row { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:16px; }
.hero-kicker { font-size:11px; letter-spacing:.22em; color:#7DD3FC; font-weight:600; }
.hero h1 {
    margin:4px 0 0; padding:0; font-size:2.1rem; font-weight:800; letter-spacing:-.02em;
    background:linear-gradient(90deg,#fff,#7DD3FC 50%,#C4B5FD);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.hero p { margin:6px 0 0; color:#A5B4CC !important; }
.chips { display:flex; gap:8px; flex-wrap:wrap; }
.chip {
    display:inline-flex; align-items:center; gap:7px; padding:5px 13px; border-radius:999px;
    font-size:12px; color:#CBD5E1; background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.10);
}
.dot { width:8px; height:8px; border-radius:50%; background:#34D399; display:inline-block; animation:pulse 2s infinite; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(52,211,153,.6)} 70%{box-shadow:0 0 0 8px rgba(52,211,153,0)} 100%{box-shadow:0 0 0 0 rgba(52,211,153,0)} }

/* ---------- Cards ---------- */
.metric-card {
    position:relative; overflow:hidden; min-height:118px; padding:18px 20px; border-radius:16px;
    background:linear-gradient(145deg,rgba(255,255,255,.07),rgba(255,255,255,.02));
    border:1px solid rgba(255,255,255,.08); backdrop-filter:blur(10px);
    transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.metric-card::before {
    content:""; position:absolute; inset:0 0 auto 0; height:3px;
    background:linear-gradient(90deg,var(--accent),transparent);
}
.metric-card:hover { transform:translateY(-4px); border-color:var(--accent); box-shadow:0 12px 30px rgba(0,0,0,.35); }
.mc-top { display:flex; justify-content:space-between; align-items:center; }
.mc-icon {
    width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
    background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.08);
}
.metric-label { color:#94A3B8; font-size:12px; letter-spacing:.08em; font-weight:600; }
.metric-value { color:#F8FAFC; font-size:30px; font-weight:800; margin-top:8px; letter-spacing:-.02em; }
.metric-note  { color:var(--accent); font-size:12px; margin-top:4px; }

.section-card {
    padding:20px; border-radius:16px; border:1px solid rgba(255,255,255,.08);
    background:linear-gradient(145deg,rgba(255,255,255,.06),rgba(255,255,255,.02));
    transition:border-color .2s ease;
}
.section-card:hover { border-color:rgba(34,211,238,.5); }

div[data-testid="stMetric"] {
    background:linear-gradient(145deg,rgba(255,255,255,.06),rgba(255,255,255,.02));
    border:1px solid rgba(255,255,255,.08); padding:16px 18px; border-radius:14px;
}
div[data-testid="stMetricLabel"] p { color:#94A3B8; font-size:13px; }
div[data-testid="stMetricValue"] { font-weight:700; color:#F8FAFC; }

/* ---------- Charts, tables, expanders, alerts ---------- */
div[data-testid="stPlotlyChart"] {
    background:linear-gradient(145deg,rgba(255,255,255,.05),rgba(255,255,255,.015));
    border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:8px; overflow:hidden;
}
div[data-testid="stDataFrame"] { border-radius:14px; overflow:hidden; border:1px solid rgba(255,255,255,.08); }
div[data-testid="stExpander"] { border-radius:14px; border:1px solid rgba(255,255,255,.08); background:rgba(255,255,255,.03); }
div[data-testid="stAlert"] { border-radius:14px; }
div[data-testid="stFileUploader"] section {
    border:1.5px dashed rgba(34,211,238,.45); border-radius:16px; background:rgba(34,211,238,.04);
}

/* ---------- Tabs as pills ---------- */
div[data-baseweb="tab-list"] { gap:8px; }
button[data-baseweb="tab"] {
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.07);
    border-radius:10px; padding:8px 16px; font-weight:600; transition:all .15s ease;
}
button[data-baseweb="tab"]:hover { background:rgba(255,255,255,.09); }
button[data-baseweb="tab"][aria-selected="true"] {
    background:linear-gradient(135deg,#0EA5E9,#8B5CF6); border-color:transparent;
    box-shadow:0 6px 18px rgba(99,102,241,.35);
}
button[data-baseweb="tab"][aria-selected="true"] p { color:#fff !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none; }

/* ---------- Buttons ---------- */
.stButton button, .stDownloadButton button {
    background:linear-gradient(135deg,#0EA5E9,#6366F1); color:#fff; border:none;
    border-radius:10px; font-weight:600; padding:.5rem 1.2rem;
    transition:transform .15s ease, box-shadow .15s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
    transform:translateY(-2px); box-shadow:0 8px 20px rgba(14,165,233,.35); color:#fff;
}

/* ---------- Pipeline stepper ---------- */
.pipe { display:flex; flex-direction:column; gap:10px; margin-top:8px; }
.pipe-step {
    display:flex; gap:14px; align-items:center; padding:12px 14px; border-radius:14px;
    background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.06); transition:all .2s ease;
}
.pipe-step.active {
    background:linear-gradient(135deg,rgba(34,211,238,.13),rgba(167,139,250,.10));
    border-color:rgba(34,211,238,.55); box-shadow:0 0 22px rgba(34,211,238,.12);
}
.pipe-num {
    min-width:36px; height:36px; border-radius:10px; display:grid; place-items:center;
    font-weight:800; font-size:13px; color:#94A3B8; background:rgba(255,255,255,.06);
}
.pipe-step.active .pipe-num { color:#fff; background:linear-gradient(135deg,#0EA5E9,#8B5CF6); }
.pipe-tag   { font-size:10px; letter-spacing:.16em; color:#64748B; font-weight:600; }
.pipe-step.active .pipe-tag { color:#7DD3FC; }
.pipe-title { font-size:15px; font-weight:600; color:#E2E8F0; }
.pipe-desc  { display:none; font-size:12.5px; color:#94A3B8; margin-top:3px; }
.pipe-step.active .pipe-desc { display:block; }

.callout {
    padding:14px 18px; border-radius:14px; margin-top:10px; font-size:14px;
    background:rgba(34,211,238,.07); border:1px solid rgba(34,211,238,.25); color:#CBD5E1;
}
</style>
"""

PIPE = [
    ("01", "DATA INPUT", "PRONOSTIA / FEMTO Bearing1_1–1_7", "Raw vibration snapshots (2,560 samples at 25.6 kHz), horizontal channel."),
    ("02", "PREPROCESSING", "4 Features → Angles", "RMS, kurtosis, skewness, crest factor → log(RMS) → percentile clip → scale to [0, π]."),
    ("03", "QUANTUM PROCESSING", "4-Qubit Quantum Kernel", "ZZFeatureMap (2 reps, full entanglement) → fidelity kernel → SVM (QSVM). Also a custom VQC."),
    ("04", "CLASSIFICATION", "Healthy / Faulty", "Faulty = last 100 windows before failure. Evaluated on a held-out bearing."),
]


def inject_css():
    st.markdown(CSS + "<style>" + _nav_css() + "</style>", unsafe_allow_html=True)


def brand():
    st.markdown(
        f'<div class="brand"><div class="brand-logo">{icon("atom", 24, "#fff")}</div><div>'
        '<div class="brand-name">Q-BEARING</div>'
        '<div class="brand-sub">QUANTUM PREDICTIVE MAINTENANCE</div></div></div>',
        unsafe_allow_html=True)


def side_label(text):
    st.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def status_chip(label, ok):
    color = GREEN if ok else RED
    st.markdown(
        f'<div style="margin-bottom:6px"><span class="chip">'
        f'<i class="dot" style="background:{color};animation:none"></i>{label}</span></div>',
        unsafe_allow_html=True)


def hero(page):
    st.markdown(
        '<div class="hero"><div class="hero-row"><div>'
        '<div class="hero-kicker">QUANTUM PREDICTIVE MAINTENANCE</div>'
        '<h1>Q-BEARING / INTELLIGENCE</h1>'
        '<p>Quantum machine learning for intelligent bearing health monitoring</p></div>'
        f'<div class="chips"><span class="chip"><i class="dot"></i>{page}</span>'
        '<span class="chip">PRONOSTIA</span><span class="chip">Qiskit · 4 qubits</span></div>'
        '</div></div>', unsafe_allow_html=True)


def metric_card(label, value, note="", accent=CYAN, icon_name="cpu"):
    st.markdown(
        f'<div class="metric-card" style="--accent:{accent}">'
        f'<div class="mc-top"><span class="metric-label">{label}</span>'
        f'<span class="mc-icon">{icon(icon_name, 18, accent)}</span></div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def pipeline(active):
    items = ""
    for i, (n, tag, title, desc) in enumerate(PIPE):
        cls = "pipe-step active" if i == active else "pipe-step"
        items += (f'<div class="{cls}"><div class="pipe-num">{n}</div><div>'
                  f'<div class="pipe-tag">{tag}</div><div class="pipe-title">{title}</div>'
                  f'<div class="pipe-desc">{desc}</div></div></div>')
    st.markdown(f'<div class="pipe">{items}</div>', unsafe_allow_html=True)


def style_fig(fig, height=340, **kw):
    layout = dict(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=20, r=20, t=44, b=20),
        font=dict(family=FONT, color="#CBD5E1"),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor=CYAN, font_family=FONT),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    layout.update(kw)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def gauge(value, title, threshold=0.5):
    """Fault-probability gauge (value in 0..1)."""
    color = RED if value >= threshold else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 42}},
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,.03)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, threshold * 100], "color": "rgba(52,211,153,.12)"},
                {"range": [threshold * 100, 100], "color": "rgba(251,113,133,.14)"},
            ],
            "threshold": {"line": {"color": AMBER, "width": 3}, "value": threshold * 100},
        },
    ))
    return style_fig(fig, height=260)
