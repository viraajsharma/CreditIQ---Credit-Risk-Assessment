import streamlit as st
import joblib
import pandas as pd
import numpy as np
import shap

# =====================================================
# 1. MODEL LOADING  (UNCHANGED PATTERN, wrapped for status)
# =====================================================
MODEL_LOADED = False
MODEL_ERROR = None
try:
    artifact = joblib.load("Models/creditiq_model.pkl")
    model = artifact["model"]
    classifier = model.named_steps["classifier"]
    features = artifact["features"]
    threshold = artifact["threshold"]
    MODEL_LOADED = True
except Exception as e:  # noqa: BLE001
    MODEL_ERROR = str(e)

# =====================================================
# 2. PAGE CONFIG  (must be first Streamlit call)
# =====================================================
st.set_page_config(
    page_title="CreditIQ | Intelligent Credit Risk Platform",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# 3. NAV STATE + CALLBACK  (set BEFORE radio is created)
# =====================================================
if "nav" not in st.session_state:
    st.session_state["nav"] = "Dashboard"


def goto(page_name: str) -> None:
    st.session_state["nav"] = page_name


# =====================================================
# 4. GLOBAL STYLES
# =====================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --sidebar:#101828;
        --sidebar-2:#1D2939;
        --bg:#F5F7FA;
        --card:#FFFFFF;
        --primary:#2563EB;
        --primary-hover:#1D4ED8;
        --text:#101828;
        --text-2:#667085;
        --border:#EAECF0;
        --green:#16A34A;
        --amber:#D97706;
        --red:#DC2626;
        --green-soft:#ECFDF3;
        --amber-soft:#FFFBEB;
        --red-soft:#FEF2F2;
        --blue-soft:#EFF4FF;
    }

    html, body, [class*="css"], .stApp {
        font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
        background:var(--bg);
        color:var(--text);
    }
    .block-container {
        padding-top:2.2rem !important;
        padding-bottom:3rem !important;
        max-width:1240px;
    }

    /* ================= SIDEBAR ================= */
    section[data-testid="stSidebar"] {
        background:var(--sidebar);
        border-right:1px solid #1A2433;
        min-width:260px !important;
        max-width:260px !important;
    }
    section[data-testid="stSidebar"] > div { padding-top:1rem; }
    section[data-testid="stSidebar"] * { color:#D0D5DD; }

    /* Nav radio → styled list */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap:2px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        display:flex; align-items:center;
        padding:10px 14px 10px 34px;
        border-radius:8px;
        cursor:pointer;
        position:relative;
        transition:background .15s ease, color .15s ease;
        margin:0 8px 2px 8px;
        font-size:13.5px;
        font-weight:500;
        color:#98A2B3 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background:var(--sidebar-2);
        color:#F9FAFB !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background:var(--sidebar-2);
        color:#FFFFFF !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before {
        content:"";
        position:absolute;
        left:14px; top:50%;
        transform:translateY(-50%);
        width:3px; height:16px;
        background:var(--primary);
        border-radius:2px;
    }
    /* hide radio circles */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display:none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
        color:inherit !important;
        font-size:13.5px !important;
        font-weight:500 !important;
        margin:0 !important;
    }

    .iq-side-brand {
        display:flex; align-items:center; gap:11px;
        padding:6px 18px 22px 18px;
        border-bottom:1px solid #1A2433;
        margin-bottom:14px;
    }
    .iq-side-mark {
        width:34px; height:34px; border-radius:9px;
        background:var(--primary);
        display:flex; align-items:center; justify-content:center;
        color:#FFFFFF; font-weight:700; font-size:16px;
        letter-spacing:-.02em;
    }
    .iq-side-name { font-size:15px; font-weight:700; color:#FFFFFF; letter-spacing:-.01em; }
    .iq-side-tag  { font-size:10.5px; color:#98A2B3; margin-top:1px; }

    .iq-side-status {
        margin:22px 18px 0 18px;
        padding:11px 13px;
        background:var(--sidebar-2);
        border-radius:9px;
        border:1px solid #1A2433;
        display:flex; align-items:center; gap:9px;
        font-size:12px; color:#D0D5DD;
    }
    .iq-status-dot {
        width:8px; height:8px; border-radius:50%;
        background:var(--green);
        box-shadow:0 0 0 3px rgba(22,163,74,.18);
        flex-shrink:0;
    }
    .iq-status-dot.err { background:var(--red); box-shadow:0 0 0 3px rgba(220,38,38,.18); }

    .iq-side-footer {
        margin:14px 18px 0 18px;
        padding-top:14px;
        border-top:1px solid #1A2433;
        font-size:10.5px;
        color:#667085;
        line-height:1.5;
    }

    /* ================= CARDS ================= */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background:var(--card);
        border:1px solid var(--border) !important;
        border-radius:14px !important;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
    }

    /* ================= TYPOGRAPHY ================= */
    h1,h2,h3,h4 { color:var(--text); letter-spacing:-.01em; }
    h1 { font-size:28px !important; font-weight:600 !important; margin:0 !important; }
    h2 { font-size:19px !important; font-weight:600 !important; }
    h3 { font-size:15.5px !important; font-weight:600 !important; }
    p, .stCaption, [data-testid="stCaptionContainer"] { color:var(--text-2); }

    /* ================= INPUTS ================= */
    .stNumberInput input,
    .stTextInput input,
    .stNumberInput div[data-baseweb="input"],
    .stTextInput div[data-baseweb="input"] {
        background:#FFFFFF !important;
        color:#101828 !important;
        border-radius:9px !important;
        border:1px solid var(--border) !important;
        font-size:13.5px !important;
    }
    .stNumberInput input::placeholder,
    .stTextInput input::placeholder { color:#98A2B3 !important; }
    .stNumberInput input:focus,
    .stTextInput input:focus {
        border-color:var(--primary) !important;
        box-shadow:0 0 0 3px rgba(37,99,235,.15) !important;
        outline:none !important;
    }
    .stNumberInput button {
        background:#F9FAFB !important;
        color:#344054 !important;
        border:1px solid var(--border) !important;
    }
    .stNumberInput button:hover { background:var(--blue-soft) !important; color:var(--primary) !important; }
    .stNumberInput label, .stTextInput label, .stCheckbox label,
    label[data-testid="stWidgetLabel"] {
        color:#344054 !important;
        font-size:12.5px !important;
        font-weight:500 !important;
    }

    /* ================= BUTTONS ================= */
    .stButton > button,
    .stFormSubmitButton > button {
        background:var(--primary) !important;
        color:#FFFFFF !important;
        border:1px solid var(--primary) !important;
        border-radius:9px !important;
        padding:10px 18px !important;
        font-weight:600 !important;
        font-size:13.5px !important;
        box-shadow:0 1px 2px rgba(37,99,235,.18);
        transition:background .15s ease, box-shadow .15s ease;
        min-height:40px;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background:var(--primary-hover) !important;
        border-color:var(--primary-hover) !important;
        color:#FFFFFF !important;
        box-shadow:0 4px 12px rgba(37,99,235,.28);
    }
    .stButton > button:focus,
    .stFormSubmitButton > button:focus {
        color:#FFFFFF !important;
        box-shadow:0 0 0 3px rgba(37,99,235,.28) !important;
        outline:none !important;
    }
    .stButton > button p,
    .stFormSubmitButton > button p {
        color:#FFFFFF !important;
        font-weight:600 !important;
        font-size:13.5px !important;
    }

    /* ================= PAGE PRIMITIVES ================= */
    .iq-eyebrow {
        font-size:11px;
        font-weight:600;
        color:var(--primary);
        text-transform:uppercase;
        letter-spacing:.09em;
        margin-bottom:8px;
    }
    .iq-h1 {
        font-size:28px;
        font-weight:600;
        color:var(--text);
        margin:0 0 8px 0;
        letter-spacing:-.02em;
    }
    .iq-sub { font-size:14px; color:var(--text-2); margin:0 0 22px 0; line-height:1.55; }

    .iq-notice {
        background:#FFFAEB;
        border:1px solid #FEF0C7;
        border-left:3px solid var(--amber);
        border-radius:9px;
        padding:11px 15px;
        font-size:13px;
        color:#7A2E0E;
        margin:0 0 24px 0;
        line-height:1.5;
    }

    /* ================= FORM SECTIONS ================= */
    .iq-sec-head {
        font-size:13px;
        font-weight:600;
        color:var(--text);
        text-transform:uppercase;
        letter-spacing:.06em;
        margin:0 0 4px 0;
    }
    .iq-sec-desc {
        font-size:12.5px;
        color:var(--text-2);
        margin:0 0 18px 0;
    }

    /* ================= RESULT CARDS ================= */
    .iq-prob-card {
        background:var(--card);
        border:1px solid var(--border);
        border-radius:14px;
        padding:26px 28px;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
        height:100%;
    }
    .iq-prob-label {
        font-size:11.5px;
        font-weight:600;
        color:var(--text-2);
        text-transform:uppercase;
        letter-spacing:.05em;
        margin-bottom:12px;
    }
    .iq-prob-value {
        font-size:52px;
        font-weight:700;
        line-height:1;
        letter-spacing:-.03em;
        color:var(--text);
    }
    .iq-prob-unit {
        font-size:24px;
        color:var(--text-2);
        font-weight:600;
        margin-left:2px;
    }
    .iq-prob-sub {
        font-size:13px;
        color:var(--text-2);
        margin-top:12px;
        line-height:1.55;
    }
    .iq-bar-track {
        margin-top:22px;
        height:8px;
        background:#F2F4F7;
        border-radius:5px;
        overflow:hidden;
        position:relative;
    }
    .iq-bar-fill { height:100%; border-radius:5px; }
    .iq-bar-scale {
        display:flex; justify-content:space-between;
        font-size:10.5px; color:#98A2B3; margin-top:6px;
    }

    .iq-pill {
        display:inline-flex; align-items:center; gap:7px;
        padding:7px 14px; border-radius:999px;
        font-size:13px; font-weight:600;
        letter-spacing:.01em;
    }
    .iq-pill.low  { background:var(--green-soft); color:var(--green); }
    .iq-pill.mod  { background:var(--amber-soft); color:var(--amber); }
    .iq-pill.high { background:var(--red-soft);   color:var(--red);   }
    .iq-dot { width:7px; height:7px; border-radius:50%; display:inline-block; }

    .iq-expl {
        border-radius:10px; padding:16px 18px;
        font-size:13.5px; line-height:1.55;
        border:1px solid transparent;
    }
    .iq-expl.low  { background:var(--green-soft); border-color:#ABEFC6; color:#05603A; }
    .iq-expl.mod  { background:var(--amber-soft); border-color:#FEDF89; color:#7A2E0E; }
    .iq-expl.high { background:var(--red-soft);   border-color:#FECDCA; color:#912018; }
    .iq-expl-title { font-weight:600; margin-bottom:4px; font-size:13.5px; }

    /* ================= SHAP ================= */
    .iq-shap-card {
        background:var(--card);
        border:1px solid var(--border);
        border-radius:14px;
        padding:22px 24px;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
    }
    .iq-shap-row {
        display:grid;
        grid-template-columns:200px 1fr 92px;
        align-items:center;
        gap:14px;
        padding:9px 0;
        border-bottom:1px solid #F2F4F7;
        font-size:13px;
    }
    .iq-shap-row:last-child { border-bottom:none; }
    .iq-shap-feat {
        color:#344054; font-weight:500; font-size:12.5px;
        overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
    }
    .iq-shap-track {
        position:relative; height:22px;
        background:#F9FAFB; border-radius:5px; overflow:hidden;
    }
    .iq-shap-mid {
        position:absolute; top:0; bottom:0; left:50%;
        width:1px; background:#E4E7EC;
    }
    .iq-shap-bar { position:absolute; top:3px; bottom:3px; border-radius:3px; }
    .iq-shap-val {
        font-family:'SF Mono','Monaco',monospace;
        font-size:11.5px; text-align:right; font-weight:500;
    }
    .iq-shap-val.pos { color:var(--red); }
    .iq-shap-val.neg { color:var(--green); }

    .iq-legend {
        display:flex; gap:20px; font-size:12px; color:var(--text-2);
        margin-top:16px; padding-top:14px; border-top:1px solid var(--border);
    }
    .iq-legend-item { display:flex; align-items:center; gap:7px; }
    .iq-legend-swatch { width:10px; height:10px; border-radius:2px; }

    .iq-note {
        background:#F9FAFB; border:1px solid var(--border);
        border-radius:9px; padding:13px 15px;
        font-size:12.5px; color:#475467; line-height:1.6;
        margin-top:18px;
    }

    /* ================= REPAYMENT METRICS ================= */
    .iq-rep-grid {
        display:grid;
        grid-template-columns:repeat(4,1fr);
        gap:14px;
        margin:6px 0 20px 0;
    }
    @media (max-width:900px) { .iq-rep-grid { grid-template-columns:repeat(2,1fr); } }
    .iq-rep-card {
        background:var(--card);
        border:1px solid var(--border);
        border-radius:12px;
        padding:16px 18px;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
    }
    .iq-rep-label {
        font-size:11px; font-weight:600; color:var(--text-2);
        text-transform:uppercase; letter-spacing:.05em; margin-bottom:8px;
    }
    .iq-rep-value { font-size:24px; font-weight:600; color:var(--text); }

    /* ================= DASHBOARD / INFO ================= */
    .iq-welcome {
        background:var(--card);
        border:1px solid var(--border);
        border-radius:14px;
        padding:28px 30px;
        margin-bottom:20px;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
        display:flex;
        justify-content:space-between;
        align-items:center;
        gap:24px;
        flex-wrap:wrap;
    }
    .iq-welcome h1 { margin:0 0 8px 0 !important; }
    .iq-welcome p { margin:0; font-size:14px; color:var(--text-2); max-width:620px; }

    .iq-grid-3 {
        display:grid;
        grid-template-columns:repeat(3,1fr);
        gap:16px;
    }
    @media (max-width:900px) { .iq-grid-3 { grid-template-columns:1fr; } }
    .iq-card {
        background:var(--card);
        border:1px solid var(--border);
        border-radius:14px;
        padding:22px 24px;
        box-shadow:0 1px 2px rgba(16,24,40,.04);
    }
    .iq-card-icon {
        width:36px; height:36px; border-radius:9px;
        background:var(--blue-soft); color:var(--primary);
        display:flex; align-items:center; justify-content:center;
        font-weight:700; font-size:15px; margin-bottom:14px;
    }
    .iq-card-title {
        font-size:14.5px; font-weight:600; color:var(--text);
        margin-bottom:8px;
    }
    .iq-card-text {
        font-size:13px; color:var(--text-2); line-height:1.6;
    }
    .iq-card-tag {
        display:inline-flex; align-items:center; gap:6px;
        font-size:11px; font-weight:600; color:var(--green);
        background:var(--green-soft); padding:4px 9px;
        border-radius:6px; margin-top:12px;
    }
    .iq-card-tag.err { color:var(--red); background:var(--red-soft); }

    .iq-feature-grid {
        display:grid;
        grid-template-columns:repeat(3,1fr);
        gap:16px;
        margin-top:8px;
    }
    @media (max-width:900px) { .iq-feature-grid { grid-template-columns:1fr; } }

    /* ================= BORROWER PROFILE ================= */
    .iq-borrow-grid {
        display:grid;
        grid-template-columns:repeat(2,minmax(0,1fr));
        gap:0 36px;
    }
    @media (max-width:700px) { .iq-borrow-grid { grid-template-columns:1fr; } }
    .iq-borrow-row {
        display:flex; justify-content:space-between; align-items:baseline;
        padding:10px 0; border-bottom:1px solid #F2F4F7; gap:16px;
    }
    .iq-borrow-row:last-child { border-bottom:none; }
    .iq-borrow-k { font-size:13px; color:var(--text-2); }
    .iq-borrow-v {
        font-size:13.5px; color:var(--text); font-weight:600;
        font-family:'SF Mono','Monaco',monospace; white-space:nowrap;
    }
    .iq-borrow-v.missing {
        color:#98A2B3; font-style:italic; font-weight:500;
    }

    /* ================= MISC ================= */
    .iq-kv {
        display:flex; justify-content:space-between;
        padding:9px 0; border-bottom:1px solid #F2F4F7;
        font-size:13px;
    }
    .iq-kv:last-child { border-bottom:none; }
    .iq-kv-k { color:var(--text-2); }
    .iq-kv-v { color:var(--text); font-weight:600; font-family:'SF Mono','Monaco',monospace; font-size:12.5px; }

    .iq-card ul { margin:6px 0 0 0; padding-left:18px; }
    .iq-card li { font-size:13px; color:#475467; line-height:1.7; margin-bottom:5px; }
    .iq-card p  { font-size:13px; color:#475467; line-height:1.65; margin:6px 0; }

    /* Hide chrome */
    #MainMenu { visibility:hidden; }
    footer { visibility:hidden; }
    header[data-testid="stHeader"] { background:transparent; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# 5. SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown(
        """
        <div class="iq-side-brand">
          <div class="iq-side-mark">◆</div>
          <div>
            <div class="iq-side-name">CreditIQ</div>
            <div class="iq-side-tag">Intelligent Credit Risk Platform</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        ["Dashboard", "Credit Assessment", "Model Insights", "About Project"],
        label_visibility="collapsed",
        key="nav",
    )

    if MODEL_LOADED:
        st.markdown(
            '<div class="iq-side-status">'
            '<span class="iq-status-dot"></span>'
            '<span>Model Loaded</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="iq-side-status">'
            '<span class="iq-status-dot err"></span>'
            '<span>Model unavailable</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="iq-side-footer">CreditIQ | Machine Learning Prototype<br/>'
        'Educational use only</div>',
        unsafe_allow_html=True,
    )

# =====================================================
# 6. DASHBOARD
# =====================================================
if page == "Dashboard":
    st.markdown(
        """
        <div class="iq-welcome">
          <div>
            <div class="iq-eyebrow">Welcome to CreditIQ</div>
            <h1>Credit risk assessment, made transparent.</h1>
            <p>Monitor credit risk, assess borrower profiles, and explore how the
            model arrives at each prediction.</p>
          </div>
          <div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2 = st.columns([1, 2])
    with cta1:
        st.button("+  New Credit Assessment", use_container_width=True,
                  on_click=goto, args=("Credit Assessment",))

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    if MODEL_LOADED:
        model_status_html = (
            '<div class="iq-card-tag">● Model Loaded</div>'
        )
        model_status_text = "Pipeline and classifier are loaded and ready."
    else:
        model_status_html = (
            '<div class="iq-card-tag err">● Model unavailable</div>'
        )
        model_status_text = f"Load error: {MODEL_ERROR}" if MODEL_ERROR else "Model could not be loaded."

    st.markdown(
        f"""
        <div class="iq-grid-3">
          <div class="iq-card">
            <div class="iq-card-icon">◈</div>
            <div class="iq-card-title">Model Status</div>
            <div class="iq-card-text">{model_status_text}</div>
            {model_status_html}
          </div>
          <div class="iq-card">
            <div class="iq-card-icon">◎</div>
            <div class="iq-card-title">Assessment Tool</div>
            <div class="iq-card-text">Submit a borrower's financial profile and
            repayment history to generate an estimated serious delinquency
            probability within two years.</div>
          </div>
          <div class="iq-card">
            <div class="iq-card-icon">◐</div>
            <div class="iq-card-title">Risk Analysis</div>
            <div class="iq-card-text">Every prediction is paired with SHAP feature
            attributions that explain which inputs pushed the score up or down.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="iq-eyebrow">Capabilities</div>'
        '<div class="iq-h1" style="font-size:22px;">Credit Risk Intelligence</div>'
        '<p class="iq-sub">Three capabilities working together.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="iq-feature-grid">
          <div class="iq-card">
            <div class="iq-card-icon">◇</div>
            <div class="iq-card-title">Borrower Risk Assessment</div>
            <div class="iq-card-text">Structured input form covering credit
            behaviour, repayment history, and financial obligations.</div>
          </div>
          <div class="iq-card">
            <div class="iq-card-icon">◈</div>
            <div class="iq-card-title">Predictive Analytics</div>
            <div class="iq-card-text">A gradient-boosted classifier estimates
            the probability of serious delinquency within two years.</div>
          </div>
          <div class="iq-card">
            <div class="iq-card-icon">◎</div>
            <div class="iq-card-title">Model Explainability</div>
            <div class="iq-card-text">Per-borrower SHAP values reveal which
            features contributed to each individual prediction.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# 7. CREDIT ASSESSMENT
# =====================================================
elif page == "Credit Assessment":
    st.markdown('<div class="iq-eyebrow">Borrower Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="iq-h1">Credit Assessment</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="iq-sub">Evaluate a borrower\'s likelihood of serious delinquency '
        'over the next two years.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="iq-notice">Educational ML prototype — not intended for lending, '
        'credit approval, or financial decisions.</div>',
        unsafe_allow_html=True,
    )

    with st.form("credit_form"):

        # ------- Section A: Borrower Profile -------
        with st.container(border=True):
            st.markdown(
                '<div class="iq-sec-head">Section A — Borrower Profile</div>'
                '<div class="iq-sec-desc">Basic demographic and income information.</div>',
                unsafe_allow_html=True,
            )
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30)
            with col2:
                monthly_income = st.number_input(
                    "Monthly income",
                    min_value=0.0, max_value=10000000.0, value=5000.0,
                )
            with col3:
                dependents = st.number_input(
                    "Number of dependents", min_value=0, value=0,
                )

        st.write("")

        # ------- Section B: Credit Behaviour -------
        with st.container(border=True):
            st.markdown(
                '<div class="iq-sec-head">Section B — Credit Behaviour</div>'
                '<div class="iq-sec-desc">Revolving credit and past-due history.</div>',
                unsafe_allow_html=True,
            )
            col1, col2 = st.columns(2)
            with col1:
                revolving_utilization = st.number_input(
                    "Revolving utilization of unsecured lines",
                    min_value=0.0, max_value=100000.0, value=0.0,
                    help="Ratio of revolving credit used to available credit. Values can exceed 1.",
                )
            with col2:
                late_30_59 = st.number_input("Times 30–59 days past due", min_value=0, value=0)

            st.write("")
            col1, col2 = st.columns(2)
            with col1:
                late_60_89 = st.number_input("Times 60–89 days past due", min_value=0, value=0)
            with col2:
                late_90 = st.number_input("Times 90+ days past due", min_value=0, value=0)

        st.write("")

        # ------- Section C: Financial Obligations -------
        with st.container(border=True):
            st.markdown(
                '<div class="iq-sec-head">Section C — Financial Obligations</div>'
                '<div class="iq-sec-desc">Debt and credit line information.</div>',
                unsafe_allow_html=True,
            )
            col1, col2, col3 = st.columns(3)
            with col1:
                debt_ratio = st.number_input(
                    "Debt ratio", min_value=0.0, max_value=1000000.0, value=0.0,
                )
            with col2:
                open_credit_lines = st.number_input(
                    "Open credit lines and loans", min_value=0, value=5,
                )
            with col3:
                real_estate_loans = st.number_input(
                    "Real estate loans or lines", min_value=0, value=0,
                )

        st.write("")

        # ------- Missing values -------
        with st.container(border=True):
            st.markdown(
                '<div class="iq-sec-head">Missing Information</div>'
                '<div class="iq-sec-desc">Flag inputs the borrower has not provided. '
                'Flagged fields are sent to the model as NaN and imputed by the '
                'pipeline. The checkbox does not add a separate missingness indicator '
                'to the model input.</div>',
                unsafe_allow_html=True,
            )
            col1, col2 = st.columns(2)
            with col1:
                income_missing = st.checkbox(
                    "Monthly income is unavailable",
                    help="Income is passed as NaN to the pipeline where it is imputed.",
                )
            with col2:
                dependents_missing = st.checkbox(
                    "Number of dependents is unavailable",
                    help="Dependents are passed as NaN to the pipeline where they are imputed.",
                )

        st.write("")
        submitted = st.form_submit_button("Run Credit Assessment", use_container_width=True)

    # -------------------------------------------------
    # PREDICTION PIPELINE  (unchanged)
    # -------------------------------------------------
    if submitted:
        # Missing-value handling (unchanged)
        monthly_income_value = np.nan if income_missing else monthly_income
        dependents_value = np.nan if dependents_missing else dependents

        # Engineered features (unchanged)
        total_delinquency = late_30_