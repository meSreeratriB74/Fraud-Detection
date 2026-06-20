import streamlit as st
import numpy as np
import joblib
import os
import math
from datetime import datetime

# =========================================================
# Paths
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "fraud_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")

# =========================================================
# Page config
# =========================================================
st.set_page_config(
    page_title="Fraud Watch | Transaction Risk Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# Resource loading (cached, fails gracefully)
# =========================================================
@st.cache_resource(show_spinner=False)
def load_resources():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

load_error = None
model, scaler = None, None
try:
    model, scaler = load_resources()
except Exception as e:
    load_error = str(e)

# =========================================================
# Theme — design tokens
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    :root{
        --bg-base:#0B1120;
        --bg-surface:#121A2B;
        --bg-surface-alt:#18223A;
        --border:#243150;
        --text-primary:#E8ECF7;
        --text-muted:#8C9AB8;
        --brand:#4C8DFF;
        --safe:#2ED192;
        --warn:#F2B84B;
        --danger:#FF5C72;
    }

    html, body, [class*="css"]{
        font-family:'Inter', sans-serif;
    }

    .stApp{
        background:
            radial-gradient(circle at 15% 0%, rgba(76,141,255,0.08), transparent 40%),
            radial-gradient(circle at 100% 100%, rgba(255,92,114,0.06), transparent 45%),
            var(--bg-base);
        color: var(--text-primary);
    }

    #MainMenu, footer, header{visibility:hidden;}

    /* ---- Header bar ---- */
    .fw-header{
        display:flex;
        align-items:center;
        justify-content:space-between;
        padding:18px 26px;
        background:var(--bg-surface);
        border:1px solid var(--border);
        border-radius:14px;
        margin-bottom:26px;
    }
    .fw-brand{
        display:flex;
        align-items:center;
        gap:12px;
    }
    .fw-brand-mark{
        width:38px;height:38px;
        border-radius:10px;
        background:linear-gradient(135deg, var(--brand), #6A5CFF);
        display:flex;align-items:center;justify-content:center;
        font-size:18px;
    }
    .fw-brand-text h1{
        font-family:'Space Grotesk', sans-serif;
        font-size:20px;
        font-weight:700;
        letter-spacing:0.3px;
        margin:0;
        color:var(--text-primary);
    }
    .fw-brand-text span{
        font-size:12px;
        color:var(--text-muted);
        letter-spacing:0.4px;
    }
    .fw-status{
        display:flex;align-items:center;gap:8px;
        font-family:'IBM Plex Mono', monospace;
        font-size:12px;
        color:var(--safe);
        background:rgba(46,209,146,0.08);
        border:1px solid rgba(46,209,146,0.3);
        padding:6px 12px;
        border-radius:20px;
    }
    .fw-status.offline{
        color:var(--danger);
        background:rgba(255,92,114,0.08);
        border-color:rgba(255,92,114,0.3);
    }
    .fw-dot{
        width:7px;height:7px;border-radius:50%;
        background:currentColor;
        box-shadow:0 0 6px currentColor;
    }

    /* ---- Card panels ---- */
    .fw-panel{
        background:var(--bg-surface);
        border:1px solid var(--border);
        border-radius:14px;
        padding:22px 24px;
        height:100%;
    }
    .fw-panel-title{
        font-family:'Space Grotesk', sans-serif;
        font-size:13px;
        font-weight:600;
        letter-spacing:1.4px;
        text-transform:uppercase;
        color:var(--text-muted);
        margin-bottom:4px;
    }
    .fw-panel-sub{
        font-size:12px;
        color:var(--text-muted);
        margin-bottom:18px;
    }

    /* ---- Ledger rows (number inputs) ---- */
    div[data-testid="stNumberInput"] label{
        font-family:'IBM Plex Mono', monospace !important;
        font-size:12.5px !important;
        color:var(--text-muted) !important;
        letter-spacing:0.5px;
    }
    div[data-testid="stNumberInput"] input{
        font-family:'IBM Plex Mono', monospace !important;
        background:var(--bg-surface-alt) !important;
        border:1px solid var(--border) !important;
        color:var(--text-primary) !important;
        border-radius:8px !important;
    }
    div[data-testid="stTextInput"] input{
        font-family:'IBM Plex Mono', monospace !important;
        background:var(--bg-surface-alt) !important;
        border:1px solid var(--border) !important;
        color:var(--text-primary) !important;
        border-radius:8px !important;
    }
    div[data-testid="stNumberInput"] button{
        background:var(--bg-surface-alt) !important;
        border-color:var(--border) !important;
        color:var(--text-muted) !important;
    }

    /* ---- Submit button ---- */
    .stButton > button, .stFormSubmitButton > button{
        width:100%;
        background:linear-gradient(135deg, var(--brand), #3E6FE0);
        color:white;
        border:none;
        border-radius:9px;
        padding:11px 0;
        font-family:'Space Grotesk', sans-serif;
        font-weight:600;
        font-size:14px;
        letter-spacing:0.4px;
        margin-top:6px;
        transition:transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow:0 6px 16px rgba(76,141,255,0.25);
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover{
        transform:translateY(-1px);
        box-shadow:0 8px 20px rgba(76,141,255,0.35);
    }

    /* ---- Verdict elements ---- */
    .fw-empty-state{
        display:flex;
        flex-direction:column;
        align-items:center;
        justify-content:center;
        text-align:center;
        padding:48px 12px;
        color:var(--text-muted);
    }
    .fw-empty-state .glyph{
        font-size:34px;
        margin-bottom:10px;
        opacity:0.6;
    }
    .fw-empty-state p{
        font-size:13px;
        max-width:240px;
        line-height:1.5;
    }

    .fw-stamp{
        font-family:'Space Grotesk', sans-serif;
        font-weight:700;
        font-size:22px;
        letter-spacing:2px;
        text-transform:uppercase;
        text-align:center;
        padding:10px 18px;
        border:3px solid currentColor;
        border-radius:8px;
        display:inline-block;
        transform:rotate(-4deg);
        opacity:0.92;
        position:relative;
    }
    .fw-stamp::after{
        content:"";
        position:absolute;
        inset:5px;
        border:1px solid currentColor;
        border-radius:5px;
        opacity:0.5;
    }
    .fw-stamp.safe{ color:var(--safe); }
    .fw-stamp.danger{ color:var(--danger); }

    .fw-metric-row{
        display:flex;
        justify-content:space-between;
        font-family:'IBM Plex Mono', monospace;
        font-size:12px;
        color:var(--text-muted);
        border-top:1px solid var(--border);
        padding-top:12px;
        margin-top:18px;
    }
    .fw-metric-row b{
        color:var(--text-primary);
        font-weight:600;
    }

    .fw-footer{
        text-align:center;
        color:var(--text-muted);
        font-size:12px;
        margin-top:28px;
        padding-top:16px;
        border-top:1px solid var(--border);
        font-family:'IBM Plex Mono', monospace;
    }

    section[data-testid="stSidebar"]{
        background:var(--bg-surface);
        border-right:1px solid var(--border);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Header
# =========================================================
status_class = "" if load_error is None else "offline"
status_text = "MODEL ONLINE" if load_error is None else "MODEL UNAVAILABLE"

st.markdown(
    f"""
    <div class="fw-header">
        <div class="fw-brand">
            <div class="fw-brand-mark">🛡️</div>
            <div class="fw-brand-text">
                <h1>Fraud Watch</h1>
                <span>Real-time transaction risk console</span>
            </div>
        </div>
        <div class="fw-status {status_class}">
            <span class="fw-dot"></span>{status_text}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if load_error is not None:
    st.error(
        "The model or scaler could not be loaded. Check that `fraud_model.pkl` and "
        "`scaler.pkl` exist under the `models/` directory.\n\nDetails: " + load_error
    )
    st.stop()

# =========================================================
# Sidebar
# =========================================================
with st.sidebar:
    st.markdown("#### About this console")
    st.write(
        "Fraud Watch screens a single transaction against a trained classifier "
        "and returns a risk score alongside a clear verdict."
    )
    st.markdown("---")
    st.markdown("#### Model details")
    st.markdown(
        f"""
        <div style="font-family:'IBM Plex Mono', monospace; font-size:12.5px; color:var(--text-muted); line-height:1.9;">
        Classifier &nbsp;&nbsp;<b style="color:var(--text-primary)">{type(model).__name__}</b><br>
        Scaler &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b style="color:var(--text-primary)">{type(scaler).__name__}</b><br>
        Features &nbsp;&nbsp;&nbsp;&nbsp;<b style="color:var(--text-primary)">30 (V1–V5 live, rest padded)</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption(
        "Only V1–V5 are wired up for this demo. Extend the input panel to "
        "feed the remaining V6–V28 and Amount fields when ready."
    )

# =========================================================
# Main layout
# =========================================================
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown(
        """
        <div class="fw-panel">
            <div class="fw-panel-title">Transaction Ledger</div>
            <div class="fw-panel-sub">Enter the anonymized feature values for this transaction.</div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("transaction_form"):
        ref_col, amt_col = st.columns(2)
        with ref_col:
            ref_id = st.text_input("Reference ID", value=f"TXN-{datetime.now().strftime('%H%M%S')}")
        with amt_col:
            amount = st.number_input("Amount ($, for reference only)", value=0.00, step=10.0, format="%.2f")

        v1 = st.number_input("V1", value=0.0, format="%.4f", help="Anonymized PCA feature 1")
        v2 = st.number_input("V2", value=0.0, format="%.4f", help="Anonymized PCA feature 2")
        v3 = st.number_input("V3", value=0.0, format="%.4f", help="Anonymized PCA feature 3")
        v4 = st.number_input("V4", value=0.0, format="%.4f", help="Anonymized PCA feature 4")
        v5 = st.number_input("V5", value=0.0, format="%.4f", help="Anonymized PCA feature 5")

        submitted = st.form_submit_button("Run Risk Analysis  ▸")

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown(
        """
        <div class="fw-panel">
            <div class="fw-panel-title">Risk Assessment</div>
            <div class="fw-panel-sub">Verdict and probability based on the submitted values.</div>
        """,
        unsafe_allow_html=True,
    )

    if not submitted:
        st.markdown(
            """
            <div class="fw-empty-state">
                <div class="glyph">🧾</div>
                <p>Submit a transaction on the left to generate a risk verdict and score.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        input_data = np.array([v1, v2, v3, v4, v5] + [0] * 25).reshape(1, -1)
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        is_fraud = prediction == 1
        risk_color = "var(--danger)" if probability >= 0.7 else ("var(--warn)" if probability >= 0.4 else "var(--safe)")

        # ---- Gauge geometry (semicircle dial) ----
        r = 80
        cx, cy = 100, 100
        circumference = math.pi * r
        dash_offset = circumference * (1 - probability)
        needle_angle = -90 + (probability * 180)

        gauge_svg = f"""
        <svg viewBox="0 0 200 120" width="100%" height="170">
            <path d="M20,100 A80,80 0 0 1 180,100" fill="none" stroke="#243150" stroke-width="14" stroke-linecap="round" />
            <path d="M20,100 A80,80 0 0 1 180,100" fill="none" stroke="{risk_color}" stroke-width="14"
                  stroke-linecap="round" stroke-dasharray="{circumference} {circumference}"
                  stroke-dashoffset="{dash_offset}" />
            <line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy-62}" stroke="#E8ECF7" stroke-width="3"
                  stroke-linecap="round" transform="rotate({needle_angle} {cx} {cy})" />
            <circle cx="{cx}" cy="{cy}" r="6" fill="#E8ECF7" />
            <text x="100" y="95" text-anchor="middle" font-family="IBM Plex Mono, monospace"
                  font-size="26" font-weight="600" fill="#E8ECF7">{probability:.0%}</text>
            <text x="100" y="112" text-anchor="middle" font-family="Inter, sans-serif"
                  font-size="11" fill="#8C9AB8" letter-spacing="1">FRAUD PROBABILITY</text>
        </svg>
        """

        st.markdown(f'<div style="text-align:center;">{gauge_svg}</div>', unsafe_allow_html=True)

        stamp_class = "danger" if is_fraud else "safe"
        stamp_text = "Fraud Detected" if is_fraud else "Legitimate"

        st.markdown(
            f"""
            <div style="text-align:center; margin:10px 0 6px 0;">
                <span class="fw-stamp {stamp_class}">{stamp_text}</span>
            </div>
            <div class="fw-metric-row">
                <span>Reference</span><b>{ref_id}</b>
            </div>
            <div class="fw-metric-row">
                <span>Amount</span><b>${amount:,.2f}</b>
            </div>
            <div class="fw-metric-row">
                <span>Evaluated</span><b>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# Footer
# =========================================================
st.markdown(
    """
    <div class="fw-footer">
        FRAUD WATCH · ML-POWERED TRANSACTION SCREENING · FOR DEMONSTRATION PURPOSES
    </div>
    """,
    unsafe_allow_html=True,
)