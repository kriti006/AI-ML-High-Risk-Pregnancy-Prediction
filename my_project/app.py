import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
import hashlib
import os
import datetime
import calendar
from catboost import CatBoostClassifier


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "voting_model_presplit_smote.pkl"))
feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names_presplit_smote.pkl"))

st.set_page_config(
    page_title="MaternaCare — Pregnancy Wellness",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="auto"
)

# =========================
# Theme state (must exist before we render any CSS)
# =========================
if "theme" not in st.session_state:
    st.session_state.theme = "light"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Playfair+Display:wght@500;600&display=swap');

html,
body,
[class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #F7F3F0;
}

.stApp {
    background: linear-gradient(
        160deg,
        #FDF6F2 0%,
        #F3EEF8 50%,
        #EEF4F2 100%
    );
}

#MainMenu,
footer {
    visibility: hidden;
}
/* Keep Streamlit's native sidebar toggle visible on desktop and phones. */
header, header[data-testid="stHeader"] {
    visibility: visible !important;
    display: block !important;
    background: transparent !important;
    height: 3.25rem !important;
}
header [data-testid="stToolbar"] {
    visibility: hidden !important;
}
header [data-testid="stSidebarCollapsedControl"],
header [data-testid="collapsedControl"],
header button[kind="header"],
section[data-testid="stSidebar"] button[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}


@keyframes floatSlow {
    0%   { transform: translateY(0px) translateX(0px) scale(1); }
    50%  { transform: translateY(-18px) translateX(10px) scale(1.05); }
    100% { transform: translateY(0px) translateX(0px) scale(1); }
}
@keyframes floatSlow2 {
    0%   { transform: translateY(0px) translateX(0px) scale(1); }
    50%  { transform: translateY(16px) translateX(-14px) scale(1.08); }
    100% { transform: translateY(0px) translateX(0px) scale(1); }
}
.blob {
    position: absolute;
    border-radius: 50%;
    filter: blur(2px);
    opacity: 0.55;
    z-index: 0;
    pointer-events: none;
}
.blob-1 {
    width: 140px; height: 140px;
    background: radial-gradient(circle at 30% 30%, #F3C9C9, #F9E8E8);
    top: 10px; left: 6%;
    animation: floatSlow 7s ease-in-out infinite;
}
.blob-2 {
    width: 90px; height: 90px;
    background: radial-gradient(circle at 30% 30%, #C9B9E8, #EDE8F7);
    top: 60px; right: 10%;
    animation: floatSlow2 8s ease-in-out infinite;
}
.blob-3 {
    width: 60px; height: 60px;
    background: radial-gradient(circle at 30% 30%, #A8D8BC, #E8F2EE);
    bottom: 0px; left: 18%;
    animation: floatSlow 6s ease-in-out infinite;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        135deg,
        #F9E8E8 0%,
        #EDE8F7 50%,
        #E8F2EE 100%
    );
    border-radius: 20px;
    padding: 40px 48px;
    margin-bottom: 32px;
    border: 1px solid rgba(200, 180, 220, 0.3);
}

.hero h1 {
    position: relative;
    z-index: 1;
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 600;
    color: #3D2C5E;
    margin: 0 0 8px 0;
}

.hero p {
    position: relative;
    z-index: 1;
    font-size: 1rem;
    color: #7A6E8A;
    margin: 0;
    font-weight: 300;
}

.hero-badge {
    position: relative;
    z-index: 1;
    display: inline-block;
    background: rgba(255,255,255,0.65);
    border: 1px solid rgba(200,180,220,0.5);
    border-radius: 30px;
    padding: 6px 18px;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.5px;
    color: #5A4080;
    margin-bottom: 18px;
}

.card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
    border: 1px solid #EDE8F0;
    box-shadow: 0 2px 16px rgba(100, 80, 140, 0.06);
}

.card-title {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #A89DC0;
    margin-bottom: 20px;
}

.section-label {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #B8A8C8;
    margin: 32px 0 16px 0;
    display: flex;
    align-items: center;
    gap: 12px;
}

.section-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: #EDE8F0;
}


.result-high {
    background: linear-gradient(135deg, #FDE8E8, #FAD5D5);
    border: 1px solid #F5B8B8;
    border-radius: 16px;
    padding: 28px 32px;
    margin: 16px 0;
}

.result-high h2 {
    color: #C0392B;
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    margin: 0 0 8px 0;
}

.result-high p {
    color: #8B3030;
    margin: 0;
    font-size: 0.95rem;
}

.result-safe {
    background: linear-gradient(135deg, #E8F5EE, #D5EDE0);
    border: 1px solid #A8D8BC;
    border-radius: 16px;
    padding: 28px 32px;
    margin: 16px 0;
}

.result-safe h2 {
    color: #1E7A48;
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    margin: 0 0 8px 0;
}

.result-safe p {
    color: #2D5E40;
    margin: 0;
    font-size: 0.95rem;
}



div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stTextInput"] label {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: #5A4E6A !important;
    letter-spacing: 0.3px !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    border-radius: 10px !important;
    border-color: #C9B8E0 !important;
    background: #EDE4F7 !important;
    color: #3D2C5E !important;
}

div[data-testid="stNumberInput"] input::placeholder,
div[data-testid="stTextInput"] input::placeholder {
    color: #8B7FA8 !important;
    opacity: 1 !important;
}


div[data-testid="stButton"] > button {
    background: linear-gradient(
        135deg,
        #7C5CBF,
        #5A8ABF
    ) !important;

    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 32px !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    box-shadow: 0 4px 16px rgba(124, 92, 191, 0.25) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(124, 92, 191, 0.35) !important;
}


.factor-tag {
    background: #FEF3E8;
    border-left: 3px solid #E8923A;
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin: 8px 0;
    font-size: 0.88rem;
    color: #7A4A1E;
}

.factor-tag strong {
    color: #C0622A;
}


.footer {
    text-align: center;
    font-size: 0.75rem;
    color: #B0A8B8;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid #EDE8F0;
}


.legend-box {
    display: inline-block;
    border-radius: 8px;
    padding: 8px 16px;
    margin: 4px;
    font-size: 0.82rem;
    font-weight: 500;
}

.debug-box {
    background: #F5F3FA;
    border: 1px dashed #C8BEDB;
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 14px;
    font-size: 0.82rem;
    color: #4A4360;
}

.param-icon-btn {
    background: #FFFFFF;
    border: 1px solid #EDE8F0;
    border-radius: 20px;
    padding: 48px 32px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(100, 80, 140, 0.08);
    cursor: pointer;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.param-icon-btn:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 30px rgba(100, 80, 140, 0.14);
}

.param-icon-btn .emoji {
    font-size: 3.4rem;
    display: block;
    margin-bottom: 16px;
}

.param-icon-btn h3 {
    font-family: 'Playfair Display', serif;
    color: #3D2C5E;
    margin: 0 0 6px 0;
}

.param-icon-btn p {
    color: #7A6E8A;
    font-size: 0.85rem;
    margin: 0;
}

.feature-strip {
    display: flex;
    gap: 16px;
    justify-content: center;
    flex-wrap: wrap;
    margin: 28px 0 8px 0;
}
.feature-pill {
    background: #FFFFFF;
    border: 1px solid #EDE8F0;
    border-radius: 14px;
    padding: 14px 20px;
    min-width: 150px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(100, 80, 140, 0.06);
}
.feature-pill .emoji {
    font-size: 1.6rem;
    display: block;
    margin-bottom: 6px;
}
.feature-pill .label {
    font-size: 0.78rem;
    font-weight: 500;
    color: #5A4E6A;
}

.stat-card {
    background: #FFFFFF;
    border: 1px solid #EDE8F0;
    border-radius: 14px;
    padding: 18px 20px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(100, 80, 140, 0.06);
}
.stat-card .num {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    color: #3D2C5E;
    font-weight: 600;
}
.stat-card .lbl {
    font-size: 0.72rem;
    color: #A89DC0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 2px;
}

div[data-testid="stSelectbox"] {
    max-width: 160px;
}

/* ── Dark-mode safety net ─────────────────────────────────────────────
   Streamlit's own theme can switch to dark based on the visitor's OS/
   browser setting even when [theme] base="light" is set in config.toml
   (some embeds/older clients ignore it). All custom cards above assume
   a light background with dark text, so anywhere Streamlit injects its
   own (light/white) text color on top of our white/light cards, that
   text becomes invisible. The rules below force explicit, readable
   colors on every element that showed this problem, regardless of the
   active Streamlit theme. */

.stApp, body, html {
    color: #3D2C5E !important;
}

/* Generic body/markdown text inside our own light cards & containers */
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stMarkdownContainer"] span,
div[data-testid="stMarkdownContainer"] strong,
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4 {
    color: #3D2C5E !important;
}

/* Number/text inputs and their containers */
div[data-testid="stNumberInput"],
div[data-testid="stTextInput"],
div[data-testid="stSelectbox"],
div[data-testid="stSlider"] {
    background: transparent !important;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    color: #3D2C5E !important;
    background: #EDE4F7 !important;
}
div[data-testid="stNumberInput"] input::placeholder,
div[data-testid="stTextInput"] input::placeholder {
    color: #8B7FA8 !important;
    opacity: 1 !important;
}

/* Number input +/- step buttons — give them the same attractive,
   lightly-tinted background as the input itself so they never blend
   into the page background on the deployed (dark-mode) site. Icon
   color is left as-is, only the background changes. */
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
    background: #EDE4F7 !important;
    border-color: #C9B8E0 !important;
}
button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"] {
    background: #E0D2F0 !important;
    border-left: 1px solid #C9B8E0 !important;
    opacity: 1 !important;
}
button[data-testid="stNumberInputStepUp"]:hover,
button[data-testid="stNumberInputStepDown"]:hover {
    background: #D4C0EC !important;
}
button[data-testid="stNumberInputStepUp"] svg,
button[data-testid="stNumberInputStepDown"] svg,
div[data-testid="stNumberInput"] button svg {
    fill: #2E2140 !important;
    color: #2E2140 !important;
    opacity: 1 !important;
}

/* Selectbox closed value + dropdown popover menu */
div[data-baseweb="select"] > div {
    background: #EDE4F7 !important;
    color: #3D2C5E !important;
    border-color: #C9B8E0 !important;
}
div[data-baseweb="popover"] li,
div[data-baseweb="menu"] li,
ul[role="listbox"] li {
    background: #FFFFFF !important;
    color: #3D2C5E !important;
}
div[data-baseweb="popover"] li:hover,
div[data-baseweb="menu"] li:hover,
ul[role="listbox"] li:hover {
    background: #F3EEF8 !important;
}

/* Tabs (e.g. Login / Sign Up) — force explicit backgrounds so the
   active and inactive tab never end up the same color in dark mode */
div[data-testid="stTabs"] {
    background: transparent !important;
}
div[data-baseweb="tab-list"] {
    background: #F3EEF8 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
}
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #7A6E8A !important;
    border-radius: 8px !important;
    opacity: 1 !important;
}
button[data-baseweb="tab"] p {
    color: inherit !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    color: #5A4080 !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(100, 80, 140, 0.12) !important;
}
button[data-baseweb="tab"][aria-selected="false"] {
    background: transparent !important;
    color: #7A6E8A !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #7C5CBF !important;
}
div[data-baseweb="tab-border"] {
    background-color: transparent !important;
}
div[data-testid="stTabs"] div[data-testid="stTabContent"] {
    background: transparent !important;
}

/* Expander */
div[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #EDE8F0 !important;
    border-radius: 12px !important;
}
div[data-testid="stExpander"] summary {
    color: #3D2C5E !important;
}
div[data-testid="stExpander"] p {
    color: #3D2C5E !important;
}

/* Alerts: info / warning / error / success */
div[data-testid="stAlert"] {
    background: #FFFFFF !important;
    border: 1px solid #EDE8F0 !important;
}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #3D2C5E !important;
}

/* Dataframe / table */
div[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
}
div[data-testid="stDataFrame"] * {
    color: #3D2C5E !important;
}

/* Slider value + track labels */
div[data-testid="stSlider"] label,
div[data-testid="stSlider"] div[data-testid="stTickBar"] {
    color: #5A4E6A !important;
}

/* Plotly chart backgrounds should stay transparent so our card shows through */
div[data-testid="stPlotlyChart"] {
    background: transparent !important;
}

/* Real bordered containers (st.container(border=True)) used for chart
   cards — these actually nest their contents (unlike raw markdown divs),
   so this is what makes the chart cards behind the vitals graphs opaque,
   white, and readable instead of see-through against the page gradient. */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border-radius: 16px !important;
    border: 1px solid #EDE8F0 !important;
    box-shadow: 0 2px 16px rgba(100, 80, 140, 0.06) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: transparent !important;
}

/* Streamlit fades each element in from low opacity while it (re)renders,
   which is what makes newly-drawn content — especially the Plotly chart
   cards — look washed-out/half-visible right after a rerun. Force every
   element straight to full opacity with no transition delay. */
[data-testid="stAppViewContainer"] * {
    transition: none !important;
}
[data-stale="true"], [data-stale="true"] * {
    opacity: 1 !important;
}
div[data-testid="stPlotlyChart"],
div[data-testid="stPlotlyChart"] * {
    opacity: 1 !important;
}

/* ── Theme toggle button ──────────────────────────────────────────────
   Rendered inside a keyed container (`theme_toggle_wrap`) so it gets its
   own scoping class (`st-key-theme_toggle_wrap`) and can be styled as a
   small round icon button instead of inheriting the full-width purple
   gradient button style used everywhere else in the app. */
div[class*="st-key-theme_toggle_wrap"] {
    max-width: 58px;
}
div[class*="st-key-theme_toggle_wrap"] div[data-testid="stButton"] > button {
    width: 46px !important;
    height: 46px !important;
    min-height: 46px !important;
    border-radius: 50% !important;
    padding: 0 !important;
    font-size: 1.25rem !important;
    line-height: 1 !important;
    background: #FFFFFF !important;
    color: #3D2C5E !important;
    border: 1px solid #EDE8F0 !important;
    box-shadow: 0 2px 10px rgba(100, 80, 140, 0.14) !important;
}
div[class*="st-key-theme_toggle_wrap"] div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(100, 80, 140, 0.22) !important;
}

/* Refined MaternaCare dashboard */
.block-container{max-width:1440px;padding-top:1.8rem;padding-bottom:3rem}
.hero{box-shadow:0 14px 38px rgba(75,52,110,.10)}
.card,.stat-card,.feature-pill,.param-icon-btn{box-shadow:0 8px 26px rgba(75,52,110,.07)}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:19px!important;overflow:hidden;box-shadow:0 9px 28px rgba(65,45,95,.07)!important}
.trend-intro{margin:8px 0 22px}.trend-kicker{font-size:.65rem;font-weight:700;letter-spacing:2px;color:#A18DBB;margin-bottom:6px}
.trend-title,.trend-section-title{font-family:'Playfair Display',serif;color:#3D2C5E;font-size:1.55rem;font-weight:600}
.trend-sub,.trend-count{color:#887B9B;font-size:.86rem}.trend-count{text-align:right;padding-top:27px}
.trend-metric{background:linear-gradient(145deg,#fff,#F8F4FC);border:1px solid #EEE7F4;border-top:3px solid var(--accent);border-radius:17px;padding:16px;min-height:110px;box-shadow:0 7px 22px rgba(75,52,110,.055);margin-bottom:12px}
.trend-metric-label{font-size:.75rem;color:#887B9B;font-weight:600}.trend-metric-value{font:600 1.8rem 'Playfair Display',serif;color:#3D2C5E;margin-top:8px}
.trend-metric-value small{font:500 .68rem 'DM Sans',sans-serif;color:#9B8EAA;margin-left:5px}.trend-slash{color:#B5A7C5;padding:0 4px}
.trend-metric-date{font-size:.67rem;color:#A99BB8}.trend-section-title{font-size:1.3rem;margin:22px 0 2px}
.trend-chart-title{font:600 1.08rem 'Playfair Display',serif;color:#3D2C5E;margin-bottom:3px}
.trend-note{font-size:.68rem;color:#9588A5;border-top:1px solid #F0EAF5;padding:8px 4px 2px}
div[data-testid="stSelectbox"]{max-width:230px}
@media(max-width:700px){.block-container{padding-left:1rem;padding-right:1rem}.trend-title{font-size:1.3rem}.trend-metric{padding:12px;min-height:98px}.trend-metric-value{font-size:1.4rem}.trend-count{text-align:left;padding-top:0}}


.login-quote {
    min-height: 520px; padding: 48px 42px; border-radius: 24px;
    background: linear-gradient(145deg,#F8E5E9 0%,#EEE8F8 58%,#E5F1EA 100%);
    border: 1px solid #E7DDEB; display:flex; flex-direction:column; justify-content:center;
}
.login-quote .quote-mark {font-family:'Playfair Display',serif;font-size:5rem;line-height:.7;color:#B58CBF;}
.login-quote .quote {font-family:'Playfair Display',serif;font-size:2.05rem;line-height:1.38;color:#49365E;margin:22px 0;}
.login-quote .quote-sub {color:#786A86;font-size:.98rem;line-height:1.75;}
.login-panel {background:rgba(255,255,255,.82);border:1px solid #EAE2F0;border-radius:22px;padding:28px 30px;box-shadow:0 8px 30px rgba(83,61,110,.07);}
.wellness-card {background:#FFFFFF;border:1px solid #EAE2F0;border-radius:16px;padding:18px 20px;min-height:150px;box-shadow:0 3px 16px rgba(83,61,110,.05);}
.wellness-icon {font-size:1.8rem;}

/* ===== MaternaCare refresh: sage, ivory & rose ===== */
:root { color-scheme: light; }
html, body, .stApp { color-scheme: light !important; }
.stApp { background: linear-gradient(145deg,#F7F8F3 0%,#F2F5EF 52%,#F8F1EF 100%) !important; }
.block-container { max-width: 1500px !important; padding: 1.35rem 2.2rem 3rem !important; }
.hero {
  background: linear-gradient(120deg,#E5EFE7 0%,#F3EEE7 54%,#F4E7E5 100%) !important;
  border:1px solid #DCE7DC !important; border-radius:24px !important;
  box-shadow:0 12px 32px rgba(48,83,67,.08) !important;
}
.hero h1,.trend-title,.trend-section-title,.trend-chart-title { color:#24483D !important; }
.hero p { color:#60776B !important; }
.hero-badge { color:#45695A !important; background:#FFFFFFC9 !important; border-color:#D7E4D8 !important; }
.card,.stat-card,.feature-pill,.wellness-card,.login-panel,.param-icon-btn,
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:#FFFFFF !important; border:1px solid #E4EBE3 !important;
  border-radius:18px !important; box-shadow:0 8px 24px rgba(40,72,57,.055) !important;
}
div[data-testid="stButton"] > button,
div[data-testid="stFormSubmitButton"] > button {
  background:linear-gradient(110deg,#527D69,#73977E) !important;
  color:#FFFFFF !important; border:0 !important; border-radius:12px !important;
  font-weight:600 !important; min-height:2.7rem !important;
  box-shadow:0 5px 14px rgba(68,111,87,.18) !important;
}
div[data-testid="stButton"] > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
  background:linear-gradient(110deg,#416B58,#62866D) !important;
  transform:translateY(-1px) !important;
}
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stDateInput"] input,
div[data-testid="stTimeInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-baseweb="select"] > div {
  background:#F7FAF6 !important; color:#29483D !important;
  border:1px solid #D5E2D6 !important; border-radius:10px !important;
  color-scheme:light !important;
}
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stDateInput"] label,
div[data-testid="stTimeInput"] label,
div[data-testid="stTextArea"] label,
div[data-testid="stSelectbox"] label {
  color:#496557 !important; font-weight:600 !important;
}
section[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#213C34 0%,#29483D 100%) !important;
  min-width:285px !important; max-width:285px !important;
}
section[data-testid="stSidebar"] > div { width:285px !important; }
[data-testid="stSidebar"] * { color:#F2F6F0 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#DCE9DF !important; }
[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  background:rgba(255,255,255,.085) !important; color:#F5F8F3 !important;
  border:1px solid rgba(255,255,255,.09) !important; border-radius:11px !important;
  box-shadow:none !important; text-align:left !important; padding:11px 14px !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
  background:rgba(255,255,255,.18) !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
  background:#DCEADF !important; color:#24483D !important;
}
.login-quote {
  background:linear-gradient(145deg,#E3EEE5,#F0EDE4 58%,#F3E4E2) !important;
  border-color:#DCE7DC !important;
}
.login-quote .quote { color:#294B3F !important; }
.login-quote .quote-sub { color:#61786C !important; }
.login-panel { padding:32px !important; }
.small-muted { color:#7A8C80 !important; }
.footer { color:#819187 !important; border-color:#E2EAE1 !important; }
div[data-testid="stExpander"] { background:#FFFFFF !important; border:1px solid #E3EBE2 !important; border-radius:14px !important; }
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] p { color:#29483D !important; }
div[data-testid="stAlert"] { border-radius:13px !important; }
div[data-testid="stMetric"] { background:#F7FAF6; border:1px solid #E1EAE0; border-radius:14px; padding:14px; }
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#29483D !important; }
.back-row { margin:0 0 14px 0; }
.section-kicker { color:#789080; font-size:.72rem; font-weight:700; letter-spacing:1.6px; text-transform:uppercase; }
.event-card { background:#FFFFFF; border:1px solid #E3EBE2; border-left:4px solid #73977E; border-radius:14px; padding:14px 18px; margin:8px 0; }
.event-date { color:#668171; font-size:.82rem; font-weight:600; }
.calendar-wrap { background:#FFFFFF; border:1px solid #E3EBE2; border-radius:18px; padding:18px; box-shadow:0 8px 24px rgba(40,72,57,.045); }
.calendar-grid { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:7px; }
.calendar-day { text-align:center; padding:10px 3px; border-radius:10px; background:#F7FAF6; color:#355647; min-height:54px; font-size:.88rem; }
.calendar-day.today { background:#E1EEE3; outline:2px solid #73977E; font-weight:700; }
.calendar-day.has-event { background:#F7E9E6; color:#8B554B; font-weight:700; }
.calendar-head { text-align:center; color:#829487; font-size:.7rem; font-weight:700; padding:6px 0; }
@media(max-width:800px) {
 .block-container { padding-left:1rem !important; padding-right:1rem !important; }
 [data-testid="stSidebar"] { width:85vw !important; min-width:0 !important; max-width:320px !important; }
 .login-quote { min-height:300px; padding:28px; }
 .login-quote .quote { font-size:1.5rem; }
}


/* FINAL SIDEBAR READABILITY FIX
   Use a light sage sidebar with dark typography so headings, welcome text,
   and helper text remain readable across Streamlit DOM versions. */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
[data-testid="stSidebarContent"] {
    background: #F1F6F0 !important;
    color: #24483D !important;
}
section[data-testid="stSidebar"] {
    border-right: 1px solid #D5E3D7 !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong {
    color: #294B3F !important;
    -webkit-text-fill-color: #294B3F !important;
    opacity: 1 !important;
}
/* Sidebar brand */
section[data-testid="stSidebar"] h1 {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    letter-spacing: -.4px !important;
}
/* Welcome and small supporting line */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #587465 !important;
    -webkit-text-fill-color: #587465 !important;
    font-size: .82rem !important;
    font-weight: 600 !important;
}
/* Group labels such as HOME / HEALTH MANAGEMENT */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #648171 !important;
    -webkit-text-fill-color: #648171 !important;
    font-size: .70rem !important;
    font-weight: 800 !important;
    letter-spacing: 1.25px !important;
    text-transform: uppercase !important;
}
/* Navigation buttons */
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
    background: #365B4A !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid #527763 !important;
    border-radius: 12px !important;
    min-height: 44px !important;
    opacity: 1 !important;
    box-shadow: 0 3px 10px rgba(35,72,55,.12) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button p,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button span,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button div {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    font-weight: 650 !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
    background: #47745D !important;
    border-color: #A9C5AE !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
    background: #DCEADF !important;
    color: #213C34 !important;
    -webkit-text-fill-color: #213C34 !important;
    border: 1px solid #C6DCCB !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] p,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] span,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] div {
    color: #213C34 !important;
    -webkit-text-fill-color: #213C34 !important;
}
/* Native Streamlit sidebar menu button: visible and easy to tap. */
header [data-testid="stSidebarCollapsedControl"],
header [data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 1000001 !important;
}
header [data-testid="stSidebarCollapsedControl"] button,
header [data-testid="collapsedControl"] button,
header button[kind="header"] {
    background: #213C34 !important;
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    border: 1px solid #527763 !important;
    border-radius: 12px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    opacity: 1 !important;
    box-shadow: 0 3px 12px rgba(20,45,35,.22) !important;
}
section[data-testid="stSidebar"] button[data-testid="stSidebarCollapseButton"] {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    opacity: 1 !important;
}
@media(max-width: 800px) {
    header, header[data-testid="stHeader"] {
        visibility: visible !important;
        display: block !important;
        height: 3.5rem !important;
        background: transparent !important;
    }
    header [data-testid="stSidebarCollapsedControl"],
    header [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    section[data-testid="stSidebar"] {
        width: 85vw !important;
        min-width: 0 !important;
        max-width: 320px !important;
        z-index: 999999 !important;
    }
    section[data-testid="stSidebar"] > div {
        width: 100% !important;
    }
    .block-container {
        padding: 4rem 1rem 2rem !important;
        max-width: 100% !important;
    }
    .hero {
        padding: 26px 20px !important;
        border-radius: 18px !important;
    }
    .hero h1 {
        font-size: 1.7rem !important;
    }
    .card {
        padding: 20px !important;
    }
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
}

/* Divider and scrollbar */
section[data-testid="stSidebar"] hr { border-color: #D5E3D7 !important; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem !important; }

/* ===== LIGHT THEME: readable wellness controls ===== */

/* Stage selector and all Streamlit selectboxes */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background: #E8F1E9 !important;
    color: #294B3F !important;
    border: 1px solid #BFD2C2 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}
div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] * {
    color: #294B3F !important;
    -webkit-text-fill-color: #294B3F !important;
}
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[role="listbox"] {
    background: #F8FBF7 !important;
    border: 1px solid #D5E3D7 !important;
}
div[data-baseweb="popover"] [role="option"],
div[data-baseweb="menu"] [role="option"],
ul[role="listbox"] [role="option"] {
    background: #F8FBF7 !important;
    color: #294B3F !important;
    -webkit-text-fill-color: #294B3F !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [role="option"][aria-selected="true"],
div[data-baseweb="menu"] [role="option"]:hover,
ul[role="listbox"] [role="option"]:hover {
    background: #E2EEE4 !important;
    color: #213C34 !important;
}

/* Yoga / wellness expanders */
div[data-testid="stExpander"] {
    background: #F8FBF7 !important;
    border: 1px solid #D5E3D7 !important;
    border-radius: 13px !important;
    overflow: hidden !important;
}
div[data-testid="stExpander"] summary {
    background: #EAF2EA !important;
    color: #294B3F !important;
}
div[data-testid="stExpander"] summary:hover {
    background: #DDEBDF !important;
}
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] span {
    color: #294B3F !important;
    -webkit-text-fill-color: #294B3F !important;
}
div[data-testid="stExpander"] details > div {
    background: #F8FBF7 !important;
}

/* Warning message: soft amber, not dark brown */
div[data-testid="stAlert"] {
    background: #FFF5DF !important;
    border: 1px solid #E8D29A !important;
    border-radius: 13px !important;
}
div[data-testid="stAlert"] * {
    color: #604B20 !important;
    -webkit-text-fill-color: #604B20 !important;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Dark theme overlay
# =========================
# This block is only injected when the user has toggled dark mode on. It
# re-declares the same selectors as the base stylesheet above with a dark
# palette, using !important so it safely wins regardless of injection
# order. Keeping it separate (rather than rewriting the base CSS) means
# light mode is completely untouched when the toggle is off.
DARK_CSS = """
<style>
.stApp {
    background: linear-gradient(160deg, #1B1625 0%, #1E1A2A 50%, #16211C 100%) !important;
}
.stApp, body, html {
    color: #EDE7F5 !important;
}
.blob {
    opacity: 0.20 !important;
    filter: blur(4px) brightness(0.7) !important;
}
.hero {
    background: linear-gradient(135deg, #2E1F2A 0%, #241F35 50%, #1A2A22 100%) !important;
    border-color: rgba(160, 140, 190, 0.18) !important;
}
.hero h1 { color: #F0E6FA !important; }
.hero p { color: #B8ACC8 !important; }
.hero-badge {
    background: rgba(255, 255, 255, 0.06) !important;
    border-color: rgba(200, 180, 220, 0.2) !important;
    color: #D8C8F0 !important;
}
.card, .feature-pill, .stat-card, .param-icon-btn, .debug-box {
    background: #241E30 !important;
    border-color: #352C45 !important;
}
.card-title, .section-label { color: #9A8DC0 !important; }
.section-label::after { background: #352C45 !important; }
.param-icon-btn h3 { color: #EDE7F5 !important; }
.param-icon-btn p { color: #B8ACC8 !important; }
.feature-pill .label { color: #C8BEDA !important; }
.stat-card .num { color: #F0E6FA !important; }
.stat-card .lbl { color: #9A8DC0 !important; }

.result-high {
    background: linear-gradient(135deg, #3A2020, #2E1A1A) !important;
    border-color: #5A3030 !important;
}
.result-high h2 { color: #FF9080 !important; }
.result-high p { color: #E0A898 !important; }
.result-safe {
    background: linear-gradient(135deg, #1E3A28, #16301E) !important;
    border-color: #2E5A3E !important;
}
.result-safe h2 { color: #6FE0A0 !important; }
.result-safe p { color: #A8D8BC !important; }

/* Elevated (orange, no inline override) factor tags */
.factor-tag {
    background: #3A2A1A !important;
    color: #F0C8A0 !important;
}
.factor-tag strong { color: #F0A868 !important; }
/* Low (blue) and normal (green) variants are given inline styles in
   Python, matched here by a fragment of their inline color so each
   keeps its own hue in dark mode instead of turning orange. */
.factor-tag[style*="#EEF3FE"] {
    background: #1A2A3A !important;
    color: #A8C8E8 !important;
}
.factor-tag[style*="#EEF7F2"] {
    background: #1A3025 !important;
    color: #A8E0C0 !important;
}

.footer { color: #8A7FA0 !important; border-top-color: #352C45 !important; }

div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stMarkdownContainer"] span,
div[data-testid="stMarkdownContainer"] strong,
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4 {
    color: #EDE7F5 !important;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stTextInput"] label {
    color: #C8BEDA !important;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    color: #EDE7F5 !important;
    background: #2E2640 !important;
    border-color: #4A3D63 !important;
}
div[data-testid="stNumberInput"] input::placeholder,
div[data-testid="stTextInput"] input::placeholder {
    color: #8A7FA0 !important;
}
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
    background: #2E2640 !important;
    border-color: #4A3D63 !important;
}
button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"] {
    background: #3A3050 !important;
    border-left-color: #4A3D63 !important;
}
button[data-testid="stNumberInputStepUp"]:hover,
button[data-testid="stNumberInputStepDown"]:hover {
    background: #453A5E !important;
}
button[data-testid="stNumberInputStepUp"] svg,
button[data-testid="stNumberInputStepDown"] svg,
div[data-testid="stNumberInput"] button svg {
    fill: #EDE7F5 !important;
    color: #EDE7F5 !important;
}

div[data-baseweb="select"] > div {
    background: #2E2640 !important;
    color: #EDE7F5 !important;
    border-color: #4A3D63 !important;
}
div[data-baseweb="popover"] li,
div[data-baseweb="menu"] li,
ul[role="listbox"] li {
    background: #241E30 !important;
    color: #EDE7F5 !important;
}
div[data-baseweb="popover"] li:hover,
div[data-baseweb="menu"] li:hover,
ul[role="listbox"] li:hover {
    background: #352C45 !important;
}

div[data-baseweb="tab-list"] { background: #241E30 !important; }
button[data-baseweb="tab"] { color: #9A8DC0 !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    background: #352C45 !important;
    color: #E8D8FA !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
}
button[data-baseweb="tab"][aria-selected="false"] {
    background: transparent !important;
    color: #9A8DC0 !important;
}
div[data-baseweb="tab-highlight"] { background-color: #9A78D8 !important; }

div[data-testid="stExpander"] {
    background: #241E30 !important;
    border-color: #352C45 !important;
}
div[data-testid="stExpander"] summary { color: #EDE7F5 !important; }
div[data-testid="stExpander"] p { color: #EDE7F5 !important; }

div[data-testid="stAlert"] {
    background: #241E30 !important;
    border-color: #352C45 !important;
}
div[data-testid="stAlert"] p, div[data-testid="stAlert"] span { color: #EDE7F5 !important; }

div[data-testid="stDataFrame"] { background: #241E30 !important; }
div[data-testid="stDataFrame"] * { color: #EDE7F5 !important; }

div[data-testid="stSlider"] label,
div[data-testid="stSlider"] div[data-testid="stTickBar"] { color: #B8ACC8 !important; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #241E30 !important;
    border-color: #352C45 !important;
}

div[class*="st-key-theme_toggle_wrap"] div[data-testid="stButton"] > button {
    background: #241E30 !important;
    color: #F0D890 !important;
    border-color: #352C45 !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.4) !important;
}

.trend-title,.trend-section-title,.trend-chart-title{color:#F0EAF8!important}
.trend-sub,.trend-count{color:#B8ACC8!important}
.trend-metric{background:linear-gradient(145deg,#292236,#241E30)!important;border-color:#3A304B!important}
.trend-metric-label,.trend-metric-value small,.trend-metric-date{color:#B8ACC8!important}
.trend-metric-value{color:#F0EAF8!important}.trend-note{border-color:#3A304B!important;color:#B8ACC8!important}


/* Dark-mode equivalents for the selectbox, expanders and warning panel */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background: #2B3A32 !important;
    color: #E8F1E9 !important;
    border-color: #526B5A !important;
}
div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] * {
    color: #E8F1E9 !important;
    -webkit-text-fill-color: #E8F1E9 !important;
}
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"],
div[data-baseweb="popover"] [role="option"],
div[data-baseweb="menu"] [role="option"],
ul[role="listbox"] [role="option"] {
    background: #26352D !important;
    color: #E8F1E9 !important;
    -webkit-text-fill-color: #E8F1E9 !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [role="option"][aria-selected="true"],
div[data-baseweb="menu"] [role="option"]:hover,
ul[role="listbox"] [role="option"]:hover {
    background: #3A5143 !important;
}
div[data-testid="stExpander"] {
    background: #26352D !important;
    border-color: #405748 !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] details > div {
    background: #2D4035 !important;
    color: #E8F1E9 !important;
}
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] span {
    color: #E8F1E9 !important;
    -webkit-text-fill-color: #E8F1E9 !important;
}
div[data-testid="stAlert"] {
    background: #40351F !important;
    border-color: #806A37 !important;
}
div[data-testid="stAlert"] * {
    color: #F4DDA6 !important;
    -webkit-text-fill-color: #F4DDA6 !important;
}

</style>
"""

if st.session_state.theme == "dark":
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def render_theme_toggle():
    """Small round light/dark toggle, anchored to the far left of the page."""
    tcol_icon, _tcol_spacer = st.columns([0.07, 0.93])
    with tcol_icon:
        with st.container(key="theme_toggle_wrap"):
            icon = "☀️" if st.session_state.theme == "dark" else "🌙"
            if st.button(icon, key="theme_toggle_btn", help="Switch to light mode" if st.session_state.theme == "dark" else "Switch to dark mode"):
                st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
                st.rerun()


# =========================
# Database Setup
# =========================
DB_PATH = os.path.join(BASE_DIR, "maternacare.db")

ADMIN_USERNAMES = {"admin", "kriti_001"}

RAW_INPUT_COLUMNS = [
    'age_years', 'gravida_G', 'para_P', 'live_child_L', 'abortion_A', 'death_D',
    'gestational_age_weeks', 'systolic_bp_mmHg', 'diastolic_bp_mmHg',
    'random_blood_sugar_mg_dL', 'body_temperature_F', 'heart_rate_bpm',
    'hemoglobin_g_dL', 'hba1c_percent', 'respiratory_rate_bpm', 'bmi',
    'spo2_percent', 'edema_severity', 'symptoms_score_0_10'
]


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        full_name TEXT,
        salt TEXT,
        password_hash TEXT,
        created_at TEXT
    )""")
    cols_sql = ", ".join([f'"{col}" REAL' for col in RAW_INPUT_COLUMNS])
    c.execute(f"""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        created_at TEXT,
        {cols_sql},
        risk_level TEXT,
        probability REAL
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS pregnancy_profiles (
        username TEXT PRIMARY KEY, pregnancy_week INTEGER, due_date TEXT,
        language TEXT DEFAULT 'English'
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS appointments (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, title TEXT,
        appointment_date TEXT, appointment_time TEXT, notes TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS reminders (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, title TEXT,
        reminder_date TEXT, reminder_time TEXT, notes TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS wellness_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, activity TEXT,
        activity_date TEXT
    )""")
    conn.commit()
    conn.close()


def hash_password(password, salt_hex=None):
    if salt_hex is None:
        salt_hex = os.urandom(16).hex()
    pwd_hash = hashlib.pbkdf2_hmac(
        'sha256', password.encode('utf-8'), bytes.fromhex(salt_hex), 100_000
    ).hex()
    return salt_hex, pwd_hash


def verify_password(password, salt_hex, pwd_hash):
    _, check_hash = hash_password(password, salt_hex)
    return check_hash == pwd_hash


def username_exists(username):
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT 1 FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    return row is not None


def create_user(username, full_name, password):
    salt_hex, pwd_hash = hash_password(password)
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO users (username, full_name, salt, password_hash, created_at) VALUES (?,?,?,?,?)",
        (username, full_name, salt_hex, pwd_hash, datetime.datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def authenticate(username, password):
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT full_name, salt, password_hash FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    if row is None:
        return None
    full_name, salt_hex, pwd_hash = row
    if verify_password(password, salt_hex, pwd_hash):
        return full_name
    return None


def save_prediction(username, raw_input, risk_level, probability):
    conn = get_conn()
    c = conn.cursor()
    cols = ["username", "created_at"] + RAW_INPUT_COLUMNS + ["risk_level", "probability"]
    placeholders = ",".join(["?"] * len(cols))
    colnames = ",".join([f'"{col}"' for col in cols])
    values = [username, datetime.datetime.now().isoformat()]
    values += [raw_input[col] for col in RAW_INPUT_COLUMNS]
    values += [risk_level, probability]
    c.execute(f"INSERT INTO predictions ({colnames}) VALUES ({placeholders})", values)
    conn.commit()
    conn.close()


def get_history(username, limit=15):
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT * FROM predictions WHERE username=? ORDER BY created_at DESC LIMIT ?",
        conn, params=(username, limit)
    )
    conn.close()
    if not df.empty:
        df = df.iloc[::-1].reset_index(drop=True)
    return df


init_db()

# =========================
# Static Text (English)
# =========================
APP_TITLE = "🌸 MaternaCare"
TAGLINE = "Enter your pregnancy vitals and get an instant, easy-to-understand risk check — right from home, in just a couple of minutes."
BADGE = "✨ AI-Powered • Doctor-reviewed ranges • 100% Private"
FEAT_INSTANT = "Instant Results"
FEAT_DOCTOR = "Doctor-grade Ranges"
FEAT_PRIVATE = "Private & Secure"
FEAT_EXPLAIN = "Explainable AI"
LOGIN_TAB = "Login"
SIGNUP_TAB = "Sign Up"
USERNAME_LABEL = "Username"
PASSWORD_LABEL = "Password"
FULL_NAME_LABEL = "Your Full Name"
LOGIN_BTN = "Login →"
SIGNUP_BTN = "Create Account →"
LOGIN_TITLE = "🔐 Login to Continue"
SIGNUP_TITLE = "📝 Create a New Account"
LOGIN_ERROR = "Invalid username or password."
SIGNUP_USERNAME_TAKEN = "This username is already taken. Please choose another."
SIGNUP_MISSING = "Please fill in all fields."
SIGNUP_SUCCESS = "Account created! Please log in from the Login tab."
WELCOME_SUB = "Click below to enter your vitals and get an instant, easy-to-read check on your pregnancy risk level."
PERSONALIZED = "🌷 Personalized just for you"
STAT_TIME = "2 min"
STAT_TIME_LBL = "To Complete"
STAT_SIGNALS = "19"
STAT_SIGNALS_LBL = "Health Signals Checked"
START_BTN = "Start My Check-up →"
HISTORY_BTN = "📊 View My History"
ADMIN_BTN = "🛡️ Admin Dashboard"
START_CARD_TITLE = "Enter Your Health Details"
START_CARD_SUB = "Your vitals, lab reports & pregnancy history"
LOGOUT = "Logout"
BACK = "← Back"
FOOTER = "MaternaCare gives a helpful early indication, not a medical diagnosis. Please always share these results with your doctor."
SECTION_YOUR_INFO = "Your Information"
CARD_HISTORY = "Your Pregnancy History"
CARD_VITALS = "Your Vital Signs"
CARD_LABS = "Your Lab Reports"
CHECK_RISK_BTN = "Check My Risk →"
SECTION_RESULT = "Assessment Result"
RESULT_HIGH_TITLE = "⚠ High Risk"
RESULT_HIGH_MSG = "Please contact your doctor as soon as possible."
RESULT_LOW_TITLE = "✓ Low Risk"
RESULT_LOW_MSG = "Your vitals look within the normal range. Keep up your routine check-ups!"
SAVED_NOTE = "✓ Saved to your history"
WHY_RESULT = "🧠 Why This Result? (In Simple Terms)"
ELEVATED_PARAMS = "⬆ ELEVATED PARAMETERS"
LOW_PARAMS = "⬇ LOW PARAMETERS"
NORMAL_PARAMS = "✓ NORMAL PARAMETERS"
HISTORY_TITLE = "📊 Your Vital Progress"
HISTORY_SUB = "Track how your key health indicators have changed across your recent check-ups."
NO_HISTORY = "You don't have any saved check-ups yet. Complete a risk check to start building your history."
HISTORY_TABLE_TITLE = "📋 Your Recent Check-ups"
HISTORY_CHARTS_TITLE = "📈 Your Vitals Over Time"
HISTORY_CHARTS_SUB = "Each chart shows how a health signal has moved across your last check-ups."
BACK_TO_HOME = "← Back to Home"
ABOVE_NORMAL = "above normal"
BELOW_NORMAL = "below normal"
WITHIN_NORMAL = "within normal range ✓"
SEVERE = "severe"
YRS = "yrs"
COL_DATE = "Date"
COL_RISK = "Risk Level"

ADMIN_TITLE = "🛡️ Admin Dashboard"
ADMIN_SUB = "Every registered user and every saved check-up, all in one place."
ADMIN_USERS_TITLE = "👥 Registered Users"
ADMIN_ALL_CHECKUPS_TITLE = "📋 All Check-ups (Every User)"
ADMIN_SELECT_USER = "View check-ups for a specific user"
ADMIN_ALL_OPTION = "— All users —"
ADMIN_NO_USERS = "No users have registered yet."
ADMIN_NO_CHECKUPS = "No check-ups have been recorded yet."
COL_USERNAME = "Username"
COL_FULL_NAME = "Full Name"
COL_JOINED = "Joined"
COL_CHECKUPS = "Check-ups Done"


def welcome_msg(name):
    return f"Welcome, {name}"


FIELD_LABELS = {
    "age": "Age (years)",
    "gravida": "Gravida (G)",
    "para": "Para (P)",
    "live_child": "Live Children (L)",
    "abortion": "Abortions (A)",
    "death": "Deaths (D)",
    "gestational_age": "Gestational Age (weeks)",
    "systolic_bp": "Systolic BP (mmHg)",
    "diastolic_bp": "Diastolic BP (mmHg)",
    "heart_rate": "Heart Rate (bpm)",
    "body_temp": "Body Temperature (°F)",
    "respiratory_rate": "Respiratory Rate (bpm)",
    "spo2": "SpO2 (%)",
    "random_blood_sugar": "Blood Sugar (mg/dL)",
    "hemoglobin": "Hemoglobin (g/dL)",
    "hba1c": "HbA1c (%)",
    "bmi": "BMI",
    "edema_severity": "Edema Severity",
    "symptoms_score": "Symptoms Score (0–10)",
}


def fl(key):
    return FIELD_LABELS[key]


SHORT_FIELD_LABELS = {
    "systolic_bp": "Systolic BP",
    "diastolic_bp": "Diastolic BP",
    "random_blood_sugar": "Blood Sugar",
    "hba1c": "HbA1c",
    "hemoglobin": "Hemoglobin",
    "bmi": "BMI",
    "spo2": "SpO2",
    "body_temp": "Body Temperature",
    "heart_rate": "Heart Rate",
    "respiratory_rate": "Respiratory Rate",
    "symptoms_score": "Symptoms Score",
    "age": "Age",
    "edema_severity": "Edema Severity",
}


def sfl(key):
    return SHORT_FIELD_LABELS[key]


HIST_TABLE_COLS = ["created_at"] + RAW_INPUT_COLUMNS + ["risk_level", "probability"]

RAW_COL_TO_FL_KEY = {
    "age_years": "age",
    "gravida_G": "gravida",
    "para_P": "para",
    "live_child_L": "live_child",
    "abortion_A": "abortion",
    "death_D": "death",
    "gestational_age_weeks": "gestational_age",
    "systolic_bp_mmHg": "systolic_bp",
    "diastolic_bp_mmHg": "diastolic_bp",
    "random_blood_sugar_mg_dL": "random_blood_sugar",
    "body_temperature_F": "body_temp",
    "heart_rate_bpm": "heart_rate",
    "hemoglobin_g_dL": "hemoglobin",
    "hba1c_percent": "hba1c",
    "respiratory_rate_bpm": "respiratory_rate",
    "bmi": "bmi",
    "spo2_percent": "spo2",
    "edema_severity": "edema_severity",
    "symptoms_score_0_10": "symptoms_score",
}

# Groups of vitals plotted together on one chart (shared unit / scale)
HISTORY_CHART_GROUPS = [
    ("Blood Pressure", ["systolic_bp_mmHg", "diastolic_bp_mmHg"], "mmHg"),
    ("Blood Sugar", ["random_blood_sugar_mg_dL"], "mg/dL"),
    ("HbA1c", ["hba1c_percent"], "%"),
    ("Hemoglobin", ["hemoglobin_g_dL"], "g/dL"),
    ("BMI", ["bmi"], ""),
    ("SpO2", ["spo2_percent"], "%"),
    ("Heart Rate", ["heart_rate_bpm"], "bpm"),
    ("Body Temperature", ["body_temperature_F"], "°F"),
    ("Respiratory Rate", ["respiratory_rate_bpm"], "bpm"),
    ("Symptoms Score", ["symptoms_score_0_10"], "/10"),
    ("Edema Severity", ["edema_severity"], ""),
]

CHART_LINE_COLORS = ["#7C5CBF", "#5A8ABF", "#E8923A", "#1E7A48"]
CHART_LINE_COLORS_DARK = ["#B79CE8", "#8AB6E8", "#F0B270", "#5FCB90"]




def render_vitals_charts(hist_df, theme="light"):
    """Interactive health-history dashboard using only saved check-up data."""
    import plotly.graph_objects as go

    dark = theme == "dark"
    colors = {
        "text": "#F0EAF8" if dark else "#3D2C5E",
        "muted": "#B8ACC8" if dark else "#887B9B",
        "grid": "rgba(190,170,220,.16)" if dark else "rgba(110,85,145,.13)",
        "card": "#241E30" if dark else "#FFFFFF",
        "purple": "#B99AF2" if dark else "#8060C5",
        "blue": "#7CC8E8" if dark else "#4C9DBD",
        "pink": "#F19BB8" if dark else "#D86E98",
        "teal": "#72D4BD" if dark else "#319D8A",
        "orange": "#F2B36F" if dark else "#D68B3F",
        "green": "#7AD5A0" if dark else "#3B9B70",
    }
    df = hist_df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["created_at"]).sort_values("created_at")
    if df.empty:
        st.info("No dated check-ups available.")
        return

    st.markdown(f'<div class="trend-intro"><div class="trend-kicker">YOUR HEALTH JOURNEY</div>'
                f'<div class="trend-title">{HISTORY_CHARTS_TITLE}</div>'
                f'<div class="trend-sub">{HISTORY_CHARTS_SUB}</div></div>', unsafe_allow_html=True)
    a, b = st.columns([1, 3])
    with a:
        period = st.selectbox("Time range", ["All check-ups", "30 days", "90 days", "6 months"], key="vitals_period")
    if period != "All check-ups":
        days = {"30 days": 30, "90 days": 90, "6 months": 180}[period]
        df = df[df["created_at"] >= pd.Timestamp.now() - pd.Timedelta(days=days)]
    with b:
        st.markdown(f'<div class="trend-count">{len(df)} recorded check-up(s)</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("No readings in this range. Select a longer time range.")
        return

    # Latest snapshot uses the most recent actual database row.
    overview = [
        ("Blood Pressure", ["systolic_bp_mmHg", "diastolic_bp_mmHg"], "mmHg", colors["purple"]),
        ("Blood Sugar", ["random_blood_sugar_mg_dL"], "mg/dL", colors["orange"]),
        ("Hemoglobin", ["hemoglobin_g_dL"], "g/dL", colors["pink"]),
        ("SpO₂", ["spo2_percent"], "%", colors["teal"]),
    ]
    latest = df.iloc[-1]
    st.markdown('<div class="trend-kicker">LATEST CHECK-UP</div>', unsafe_allow_html=True)
    metric_cols = st.columns(4)
    for box, (label, fields, unit, accent) in zip(metric_cols, overview):
        vals = [latest.get(f) for f in fields if f in df.columns and pd.notna(latest.get(f))]
        val = (f"{float(vals[0]):.0f}<span class='trend-slash'>/</span>{float(vals[1]):.0f}"
               if len(vals) == 2 else f"{float(vals[0]):g}" if vals else "—")
        box.markdown(f'<div class="trend-metric" style="--accent:{accent}"><div class="trend-metric-label">{label}</div>'
                     f'<div class="trend-metric-value">{val}<small>{unit}</small></div>'
                     f'<div class="trend-metric-date">{latest["created_at"].strftime("%d %b %Y")}</div></div>',
                     unsafe_allow_html=True)

    st.markdown('<div class="trend-section-title">Explore your vital trends</div>', unsafe_allow_html=True)
    st.caption("Hover over a point to inspect its exact value and check-up date.")
    specs = [
        ("Blood Pressure", ["systolic_bp_mmHg", "diastolic_bp_mmHg"], "mmHg",
         [("Systolic BP", colors["purple"]), ("Diastolic BP", colors["blue"])]),
        ("Blood Sugar", ["random_blood_sugar_mg_dL"], "mg/dL", [("Blood Sugar", colors["orange"])]),
        ("HbA1c", ["hba1c_percent"], "%", [("HbA1c", colors["pink"])]),
        ("Hemoglobin", ["hemoglobin_g_dL"], "g/dL", [("Hemoglobin", colors["teal"])]),
        ("BMI", ["bmi"], "", [("BMI", colors["purple"])]),
        ("SpO₂", ["spo2_percent"], "%", [("SpO₂", colors["blue"])]),
        ("Heart Rate", ["heart_rate_bpm"], "bpm", [("Heart Rate", colors["pink"])]),
        ("Body Temperature", ["body_temperature_F"], "°F", [("Temperature", colors["orange"])]),
        ("Respiratory Rate", ["respiratory_rate_bpm"], "breaths/min", [("Respiratory Rate", colors["green"])]),
        ("Symptoms Score", ["symptoms_score_0_10"], "/10", [("Symptoms Score", colors["pink"])]),
        ("Edema Severity", ["edema_severity"], "", [("Edema Severity", colors["orange"])]),
    ]
    left, right = st.columns(2)
    for i, (title, fields, unit, series) in enumerate(specs):
        fields = [f for f in fields if f in df.columns]
        if not fields:
            continue
        fig = go.Figure()
        n_points = 0
        for field, (label, color) in zip(fields, series):
            d = df[["created_at", field]].copy()
            d[field] = pd.to_numeric(d[field], errors="coerce")
            d = d.dropna(subset=[field])
            if d.empty:
                continue
            n_points = max(n_points, len(d))
            fig.add_trace(go.Scatter(
                x=d["created_at"], y=d[field], name=label,
                mode="lines+markers" if len(d) > 1 else "markers",
                line=dict(color=color, width=3, shape="spline", smoothing=.7),
                marker=dict(size=10 if len(d) == 1 else 7, color=color,
                            line=dict(width=2, color=colors["card"])),
                fill="tozeroy" if len(fields) == 1 and len(d) > 1 else None,
                fillcolor="rgba(128,96,197,.10)" if len(fields) == 1 and len(d) > 1 else None,
                hovertemplate=f"<b>{label}</b><br>%{{x|%d %b %Y}}<br>%{{y:.2f}} {unit}<extra></extra>"
            ))
        if not fig.data:
            continue
        fig.update_layout(
            height=280, margin=dict(l=8, r=10, t=12, b=32),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans, sans-serif", color=colors["muted"], size=11),
            showlegend=len(fields) > 1, hovermode="x unified",
            legend=dict(orientation="h", y=1.08, x=0, font=dict(size=10, color=colors["muted"])),
            hoverlabel=dict(bgcolor=colors["card"], bordercolor=colors["grid"],
                            font=dict(color=colors["text"]))
        )
        fig.update_xaxes(showgrid=False, color=colors["muted"], tickformat="%d %b",
                         linecolor=colors["grid"], zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor=colors["grid"], color=colors["muted"],
                         title_text=unit or None, zeroline=False)
        with (left if i % 2 == 0 else right):
            with st.container(border=True):
                st.markdown(f'<div class="trend-kicker">HEALTH INDICATOR</div>'
                            f'<div class="trend-chart-title">{title}</div>', unsafe_allow_html=True)
                st.plotly_chart(fig, use_container_width=True,
                                config={"displayModeBar": False, "responsive": True},
                                key=f"vital_chart_{i}")
                note = ("One saved reading. Add another check-up to reveal a trend."
                        if n_points == 1 else f"{n_points} recorded observations · actual saved data")
                st.markdown(f'<div class="trend-note">{note}</div>', unsafe_allow_html=True)


def do_logout():
    st.session_state.logged_in = False
    st.session_state.started = False
    st.session_state.username = ""
    st.session_state.user_name = ""
    st.session_state.view = "welcome"


def is_admin(username):
    return username in ADMIN_USERNAMES


def get_all_users():
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT username, full_name, created_at FROM users ORDER BY created_at DESC",
        conn
    )
    conn.close()
    return df


def get_all_predictions(limit=500):
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?",
        conn, params=(limit,)
    )
    conn.close()
    return df


def get_checkup_counts():
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT username, COUNT(*) as checkup_count FROM predictions GROUP BY username",
        conn
    )
    conn.close()
    return dict(zip(df["username"], df["checkup_count"])) if not df.empty else {}


def format_predictions_table(df):
    table_df = df[["username"] + HIST_TABLE_COLS].copy()
    table_df["created_at"] = pd.to_datetime(table_df["created_at"]).dt.strftime('%d %b %Y, %I:%M %p')
    table_df = table_df.drop(columns=["probability"])

    col_rename = {
        "username": COL_USERNAME,
        "created_at": COL_DATE,
        "risk_level": COL_RISK,
    }
    for raw_col, fl_key in RAW_COL_TO_FL_KEY.items():
        col_rename[raw_col] = fl(fl_key)

    table_df = table_df.rename(columns=col_rename)
    return table_df


# =========================
# Session State Defaults
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "started" not in st.session_state:
    st.session_state.started = False
if "view" not in st.session_state:
    st.session_state.view = "welcome"

# The toggle is rendered once, before any page branches below, so it
# consistently appears pinned to the top-left corner on every screen —
# login/signup, welcome, the vitals form, history, and admin.
render_theme_toggle()

# =========================
# LOGIN + MAIN NAVIGATION
# =========================
if not st.session_state.logged_in:
    st.markdown("<div style='height:2vh'></div>", unsafe_allow_html=True)
    quote_col, login_col = st.columns([1.08, 0.92], gap="large")
    with quote_col:
        st.markdown("""
        <div class="login-quote">
          <span class="hero-badge">🌸 MATERNACARE · CARE THROUGH EVERY MILESTONE</span>
          <div class="quote-mark">“</div>
          <div class="quote">A beautiful journey begins with care, confidence, and a little love every day.</div>
          <div class="quote-sub">Pregnancy is a journey of many little moments. MaternaCare brings your health check-ups, wellness routines and helpful guidance together in one thoughtful space.</div>
          <div style="margin-top:32px"><span class="hero-badge">♡ Monitor · Nurture · Celebrate</span></div>
        </div>
        """, unsafe_allow_html=True)
    with login_col:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="hero" style="padding:25px 28px;margin-bottom:18px">
          <div class="hero-badge">YOUR PREGNANCY COMPANION</div>
          <h1>MaternaCare 🌷</h1>
          <p>A little care for you and your growing family.</p>
        </div>
        """, unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs([LOGIN_TAB, SIGNUP_TAB])
        with tab_login:
            st.markdown('<div class="login-panel">', unsafe_allow_html=True)
            st.markdown("### Welcome back")
            login_username = st.text_input(USERNAME_LABEL, key="login_username")
            login_password = st.text_input(PASSWORD_LABEL, type="password", key="login_password")
            if st.button(LOGIN_BTN, key="login_button", use_container_width=True):
                if not login_username.strip() or not login_password:
                    st.warning(SIGNUP_MISSING)
                else:
                    full_name = authenticate(login_username.strip(), login_password)
                    if full_name:
                        st.session_state.logged_in = True
                        st.session_state.username = login_username.strip()
                        st.session_state.user_name = full_name
                        st.session_state.view = "Dashboard"
                        st.session_state.started = False
                        st.rerun()
                    else:
                        st.error(LOGIN_ERROR)
            st.markdown('</div>', unsafe_allow_html=True)
        with tab_signup:
            st.markdown('<div class="login-panel">', unsafe_allow_html=True)
            st.markdown("### Create your MaternaCare account")
            signup_name = st.text_input(FULL_NAME_LABEL, key="signup_name")
            signup_username = st.text_input(USERNAME_LABEL, key="signup_username")
            signup_password = st.text_input(PASSWORD_LABEL, type="password", key="signup_password")
            confirm_password = st.text_input("Confirm password", type="password", key="signup_confirm")
            if st.button(SIGNUP_BTN, key="signup_button", use_container_width=True):
                if not signup_name.strip() or not signup_username.strip() or not signup_password:
                    st.warning(SIGNUP_MISSING)
                elif len(signup_password) < 8:
                    st.warning("Please use a password with at least 8 characters.")
                elif signup_password != confirm_password:
                    st.error("Passwords do not match.")
                elif username_exists(signup_username.strip()):
                    st.error(SIGNUP_USERNAME_TAKEN)
                else:
                    create_user(signup_username.strip(), signup_name.strip(), signup_password)
                    st.success(SIGNUP_SUCCESS)
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("<p class='small-muted' style='text-align:center'>Your account and saved check-ups stay in your MaternaCare database.</p>", unsafe_allow_html=True)
    st.markdown(f'<div class="footer">{FOOTER}</div>', unsafe_allow_html=True)
    st.stop()

# Sidebar is available on every page after login.
username = st.session_state.username
user_name = st.session_state.user_name
if st.session_state.get("view") in (None, "welcome", "history", "admin"):
    st.session_state.view = "Dashboard"

NAV_ITEMS = [
    "Dashboard", "Health Check-up", "Health History", "Yoga & Exercise",
    "Nutrition & Diet", "Breathing & Relaxation", "Pregnancy Journey",
    "Appointment Calendar", "Reminders", "Pregnancy Education", "Safety Guide", "My Profile"
]
with st.sidebar:
    st.markdown("# 🌸 MaternaCare")
    st.caption("Your pregnancy wellness space")
    st.markdown(f"**Welcome, {user_name.split()[0]}!**")
    st.markdown("---")
    nav_groups = [
        ("HOME", ["Dashboard"]),
        ("HEALTH MANAGEMENT", ["Health Check-up", "Health History"]),
        ("PREGNANCY WELLNESS", ["Yoga & Exercise", "Nutrition & Diet", "Breathing & Relaxation"]),
        ("MY PREGNANCY", ["Pregnancy Journey", "Appointment Calendar", "Reminders"]),
        ("LEARN & SUPPORT", ["Pregnancy Education", "Safety Guide"]),
        ("ACCOUNT", ["My Profile"])
    ]
    if is_admin(username):
        nav_groups.append(("ADMINISTRATION", ["Admin Dashboard"]))
    for group, items in nav_groups:
        st.caption(group)
        for item in items:
            label = ("●  " if st.session_state.view == item else "　") + item
            if st.button(label, key="nav_" + item, use_container_width=True, type="primary" if st.session_state.view == item else "secondary"):
                st.session_state.view = item
                st.session_state.started = (item == "Health Check-up")
                st.rerun()
    st.markdown("---")
    if st.button("☼  Switch light / dark mode", use_container_width=True):
        st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
        st.rerun()
    if st.button("Log out", use_container_width=True):
        do_logout()
        st.rerun()

view = st.session_state.view

# Consistent navigation: every secondary section has a clear route home.
if view not in ("Dashboard", "Health Check-up"):
    back_col, title_col = st.columns([1.15, 5])
    with back_col:
        if st.button("← Back to dashboard", key="back_to_dashboard", use_container_width=True):
            st.session_state.view = "Dashboard"
            st.rerun()
    with title_col:
        st.markdown("<div class='back-row'><span class='section-kicker'>MATERNACARE · YOUR WELLNESS SPACE</span></div>", unsafe_allow_html=True)

# Small local database helpers for the new modules.
def get_profile_row():
    conn = get_conn()
    row = conn.execute("SELECT pregnancy_week,due_date,language FROM pregnancy_profiles WHERE username=?", (username,)).fetchone()
    conn.close()
    return row or (None, None, "English")

def save_profile_row(week, due_date, language):
    conn = get_conn()
    conn.execute("""INSERT INTO pregnancy_profiles(username,pregnancy_week,due_date,language)
        VALUES(?,?,?,?) ON CONFLICT(username) DO UPDATE SET pregnancy_week=excluded.pregnancy_week,
        due_date=excluded.due_date,language=excluded.language""", (username, week, str(due_date) if due_date else None, language))
    conn.commit(); conn.close()

def list_events(table, date_column):
    conn = get_conn()
    df = pd.read_sql_query(f"SELECT * FROM {table} WHERE username=? ORDER BY {date_column}", conn, params=(username,))
    conn.close(); return df

def save_event(table, values):
    conn = get_conn()
    if table == "appointments":
        conn.execute("INSERT INTO appointments(username,title,appointment_date,appointment_time,notes) VALUES(?,?,?,?,?)", (username, *values))
    else:
        conn.execute("INSERT INTO reminders(username,title,reminder_date,reminder_time,notes) VALUES(?,?,?,?,?)", (username, *values))
    conn.commit(); conn.close()

def log_wellness(activity):
    conn = get_conn()
    conn.execute("INSERT INTO wellness_logs(username,activity,activity_date) VALUES(?,?,?)", (username, activity, str(datetime.date.today())))
    conn.commit(); conn.close()


def delete_event(table, event_id):
    if table not in ("appointments", "reminders"):
        return
    conn = get_conn()
    conn.execute(f"DELETE FROM {table} WHERE id=? AND username=?", (int(event_id), username))
    conn.commit()
    conn.close()


def render_month_calendar(events_df, date_column, selected_month):
    """Render a compact month view with clear markers on days containing events."""
    year, month = selected_month.year, selected_month.month
    event_days = set()
    if not events_df.empty:
        for value in events_df[date_column].dropna():
            try:
                d = datetime.date.fromisoformat(str(value)[:10])
                if d.year == year and d.month == month:
                    event_days.add(d.day)
            except ValueError:
                pass
    cells = []
    for day_name in ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]:
        cells.append(f"<div class='calendar-head'>{day_name}</div>")
    for week_days in calendar.monthcalendar(year, month):
        for day in week_days:
            if not day:
                cells.append("<div class='calendar-day' style='background:transparent'></div>")
                continue
            classes = ["calendar-day"]
            today = datetime.date.today()
            if day == today.day and month == today.month and year == today.year:
                classes.append("today")
            if day in event_days:
                classes.append("has-event")
            marker = " •" if day in event_days else ""
            cells.append(f"<div class='{' '.join(classes)}'>{day}{marker}</div>")
    html = ("<div class='calendar-wrap'><div class='calendar-grid'>" + "".join(cells) +
            "</div><p style='color:#829487;font-size:.76rem;margin:12px 0 0'>Rose dot = a scheduled appointment · Green outline = today</p></div>")
    st.markdown(html, unsafe_allow_html=True)

# ---------------------------- Dashboard ----------------------------
if view == "Dashboard":
    hist = get_history(username, limit=100)
    appts = list_events("appointments", "appointment_date")
    future_appts = appts[appts["appointment_date"] >= str(datetime.date.today())] if not appts.empty else appts
    profile_week, profile_due, profile_language = get_profile_row()
    st.markdown(f"""<div class="hero"><div class="hero-badge">YOUR PREGNANCY · YOUR WELLNESS</div>
    <h1>Welcome, {user_name.split()[0]} 🌷</h1><p>A calm space to check in with your health, build gentle routines and stay organised.</p></div>""", unsafe_allow_html=True)
    m1,m2,m3,m4 = st.columns(4)
    for col, value, label in [(m1, str(profile_week) if profile_week else "Add week", "Pregnancy week"), (m2, str(len(hist)), "Saved check-ups"), (m3, str(len(future_appts)), "Upcoming appointments"), (m4, str(len(list_events("reminders", "reminder_date"))), "Saved reminders")]:
        with col:
            st.markdown(f'<div class="stat-card"><div class="num">{value}</div><div class="lbl">{label}</div></div>', unsafe_allow_html=True)
    st.markdown("### Your care at a glance")
    cards = [
        ("🩺", "Health Check-up", "Enter your vitals and view your screening result."),
        ("🧘", "Yoga & Exercise", "Explore gentle movement and relaxation ideas."),
        ("🥗", "Nutrition & Diet", "Learn about balanced food groups and food safety."),
        ("🗓️", "Appointment Calendar", "Keep antenatal visits and questions organised."),
        ("📚", "Pregnancy Education", "Explore pregnancy learning guides and milestones."),
        ("🔔", "Reminders", "Create personal reminders for important tasks.")
    ]
    for i in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (icon, title, desc) in zip(cols, cards[i:i+3]):
            with col:
                st.markdown(f'<div class="wellness-card"><div class="wellness-icon">{icon}</div><h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)
                if st.button("Explore →", key="dash_"+title, use_container_width=True):
                    st.session_state.view = title; st.session_state.started = (title == "Health Check-up"); st.rerun()
    st.info("Small, consistent steps matter. Follow the care plan agreed with your own healthcare professional.")
    if not future_appts.empty:
        next_appt = future_appts.iloc[0]
        st.markdown(f"**Next appointment:** {next_appt['title']} · {next_appt['appointment_date']} at {next_appt['appointment_time']}")

# ---------------------------- Health history ----------------------------
elif view == "Health History":
    st.markdown(f'<div class="hero"><h1>{HISTORY_TITLE}</h1><p>{HISTORY_SUB}</p></div>', unsafe_allow_html=True)
    hist_df = get_history(username, limit=100)
    if hist_df.empty:
        st.info(NO_HISTORY)
    else:
        render_vitals_charts(hist_df, st.session_state.theme)
        table_df = hist_df[HIST_TABLE_COLS].copy()
        table_df["created_at"] = pd.to_datetime(table_df["created_at"]).dt.strftime('%d %b %Y, %I:%M %p')
        table_df = table_df.drop(columns=["probability"])
        col_rename = {"created_at": COL_DATE, "risk_level": COL_RISK}
        for raw_col, fl_key in RAW_COL_TO_FL_KEY.items(): col_rename[raw_col] = fl(fl_key)
        st.dataframe(table_df.rename(columns=col_rename).iloc[::-1].reset_index(drop=True), use_container_width=True, hide_index=True)
        st.download_button("Download health history CSV", hist_df.to_csv(index=False).encode("utf-8"), "maternacare_history.csv", "text/csv")

# ---------------------------- Yoga ----------------------------
elif view == "Yoga & Exercise":
    st.markdown("<div class='hero'><div class='hero-badge'>PREGNANCY WELLNESS</div><h1>Yoga & Gentle Movement 🧘</h1><p>Explore gentle movement ideas and discuss an appropriate activity plan with your antenatal care provider.</p></div>", unsafe_allow_html=True)
    st.warning("Only try pregnancy exercise after your clinician confirms it is suitable for you. Stop and seek medical advice if you experience pain, dizziness, bleeding, fluid leakage, chest pain, unusual breathlessness or contractions.")
    st.selectbox("Explore by stage", ["All stages", "First trimester", "Second trimester", "Third trimester"], key="yoga_trimester")
    yoga = [
        ("Butterfly sitting", "🦋", "Gentle seated hip movement", "Sit comfortably with the soles of your feet together only if comfortable. Keep your back supported; do not force the knees down."),
        ("Cat–Cow mobility", "🐈", "Gentle spine movement", "On hands and knees with support, slowly move between a comfortable neutral back and a gentle rounded position. Keep the movement small."),
        ("Seated side stretch", "🌿", "Gentle side-body mobility", "Sit tall on a stable chair. Raise one arm only as comfortable and lean slightly to the opposite side. Do not stretch deeply."),
        ("Neck and shoulder rolls", "🧘", "Upper-body relaxation", "Sit upright and slowly roll shoulders. Gently turn the head side to side without forcing the range."),
        ("Ankle circles", "🦶", "Gentle ankle movement", "Sit with feet supported and make slow circles with each ankle."),
        ("Supported standing posture", "🌸", "Posture awareness", "Stand near a stable chair or wall, feet comfortably apart. Avoid balance challenges."),
        ("Relaxed side-lying rest", "☁️", "Comfortable rest position", "Lie on your side with pillows supporting your head, belly and knees as needed.")
    ]
    for title, icon, purpose, steps in yoga:
        with st.expander(f"{icon}  {title} — {purpose}"):
            st.write(steps)
            st.caption("Keep the movement comfortable and gentle. Avoid pain, strain, breath-holding and positions your clinician has advised against.")
            if st.button("Mark as explored", key="yoga_done_"+title):
                log_wellness(title); st.success("Added to your wellness activity history.")
    conn = get_conn(); logs = pd.read_sql_query("SELECT activity,activity_date FROM wellness_logs WHERE username=? ORDER BY id DESC LIMIT 15", conn, params=(username,)); conn.close()
    if not logs.empty: st.dataframe(logs, hide_index=True, use_container_width=True)

# ---------------------------- Nutrition ----------------------------
elif view == "Nutrition & Diet":
    st.markdown("<div class='hero'><div class='hero-badge'>PREGNANCY WELLNESS</div><h1>Nutrition & Food Guide 🥗</h1><p>Explore balanced food groups, hydration and food-safety basics for pregnancy.</p></div>", unsafe_allow_html=True)
    st.info("General education only, not an individualized diet plan. Follow your clinician's advice, especially if you have diabetes, anaemia, allergies or other dietary needs.")
    foods = [
        ("🥬 Iron sources", "Lentils, beans, chickpeas, leafy greens and well-cooked meat if included in your diet.", "Pair plant-based iron sources with vitamin-C-rich foods such as citrus, guava or tomatoes."),
        ("🥛 Calcium sources", "Pasteurized milk, curd, paneer, fortified alternatives and calcium-set tofu.", "Choose pasteurized dairy and discuss supplement needs with your clinician."),
        ("🥚 Protein sources", "Well-cooked eggs, lentils, beans, peas, nuts, seeds and thoroughly cooked fish or meat.", "Include varied protein sources as part of balanced meals."),
        ("🍊 Fruits & vegetables", "A variety of seasonal fruits and vegetables, washed thoroughly under safe running water.", "Wash produce well and avoid unpasteurized juices."),
        ("🌾 Whole grains", "Oats, whole-wheat roti, brown rice, millets and other whole grains.", "Choose a variety of fibre-rich grains as tolerated.")
    ]
    for title, desc, tip in foods:
        with st.expander(title): st.write(desc); st.caption("Helpful note: "+tip)
    safe, avoid = st.columns(2)
    with safe:
        st.markdown("### Prefer")
        st.write("• Clean, freshly prepared food\n• Thoroughly cooked eggs, meat and seafood\n• Pasteurized milk and dairy\n• Washed fruits and vegetables\n• Safe drinking water")
    with avoid:
        st.markdown("### Food safety")
        st.write("• Avoid raw or undercooked meat, fish and eggs\n• Avoid unpasteurized milk and dairy\n• Be aware of high-mercury fish\n• Wash produce thoroughly\n• Avoid alcohol during pregnancy")
    glasses = st.number_input("Glasses of water you have had today", 0, 30, 0)
    st.caption(f"You have logged {glasses} glass(es). Hydration needs vary; follow your clinician's guidance rather than treating this as a prescribed target.")

# ---------------------------- Breathing ----------------------------
elif view == "Breathing & Relaxation":
    st.markdown("<div class='hero'><div class='hero-badge'>PREGNANCY WELLNESS</div><h1>Breathing & Relaxation 🌿</h1><p>Short, gentle pauses can help create a calmer moment in your day.</p></div>", unsafe_allow_html=True)
    st.warning("Breathe normally and comfortably. Do not hold your breath, force deep breathing or continue if you feel dizzy or breathless.")
    session = st.radio("Choose a quiet pause", ["2-minute reset", "5-minute relaxation", "Gentle mindfulness"], horizontal=True)
    if session == "2-minute reset": st.write("Sit comfortably with your back supported. Let your shoulders soften. Breathe naturally without counting or forcing. Notice your feet resting on the floor.")
    elif session == "5-minute relaxation": st.write("Set a five-minute timer. Sit or lie comfortably, relax your jaw and shoulders, and notice your natural breathing. Return attention gently when your mind wanders.")
    else: st.write("Notice five things you can see, four things you can feel, three things you can hear, two things you can smell and one thing you appreciate.")
    if st.button("Mark session completed"): log_wellness(session); st.success("Session added to your activity history.")

# ---------------------------- Pregnancy journey ----------------------------
elif view == "Pregnancy Journey":
    st.markdown("<div class='hero'><div class='hero-badge'>MY PREGNANCY</div><h1>Your Pregnancy Journey 🌷</h1><p>Explore general milestones and keep your pregnancy week up to date.</p></div>", unsafe_allow_html=True)
    week_saved, due_saved, lang_saved = get_profile_row()
    if not week_saved: st.info("Add your pregnancy week in My Profile to personalise this timeline.")
    week = int(week_saved or 20)
    trimester = "First trimester" if week <= 12 else "Second trimester" if week <= 27 else "Third trimester"
    c1,c2 = st.columns(2)
    with c1: st.metric("Pregnancy week", f"Week {week}")
    with c2: st.metric("Trimester", trimester)
    if week <= 12: st.write("**First trimester · Weeks 1–12** — Early pregnancy development and the start of antenatal care. Discuss supplements, medicines, symptoms and recommended screening with your clinician.")
    elif week <= 27: st.write("**Second trimester · Weeks 13–27** — Ongoing fetal growth and changing maternal needs. Keep recommended appointments and ask about screening and movement expectations.")
    else: st.write("**Third trimester · Week 28 onward** — Preparation for birth and continued monitoring. Discuss birth preferences, warning signs, fetal movement guidance and newborn care with your care team.")
    st.progress(min(week,40)/40, text="Illustrative progress through a 40-week pregnancy; due dates can vary.")

# ---------------------------- Appointments ----------------------------
elif view == "Appointment Calendar":
    st.markdown("<div class='hero'><div class='hero-badge'>MY PREGNANCY · STAY ORGANISED</div><h1>Appointments & Calendar 🗓️</h1><p>Plan antenatal visits, scans and important conversations — all in one place.</p></div>", unsafe_allow_html=True)
    appts = list_events("appointments", "appointment_date")

    left, right = st.columns([1.05, 1.35], gap="large")
    with left:
        st.markdown("### ✨ Add a new appointment")
        st.caption("Fill in the details below and select Add appointment to save it.")
        with st.form("appointment_form", clear_on_submit=True):
            title = st.text_input("Appointment name", placeholder="e.g. Routine antenatal check-up")
            c1, c2 = st.columns(2)
            with c1:
                date_value = st.date_input("Date", min_value=datetime.date.today(), value=datetime.date.today())
            with c2:
                time_value = st.time_input("Time", value=datetime.time(10, 0), step=datetime.timedelta(minutes=15))
            notes = st.text_area("Notes / questions for your doctor", placeholder="e.g. Ask about scan results, supplements or symptoms…", height=105)
            add = st.form_submit_button("＋  Add appointment", use_container_width=True)
        if add:
            if title.strip():
                save_event("appointments", (title.strip(), str(date_value), str(time_value), notes.strip()))
                st.success("Your appointment has been added to the calendar.")
                st.rerun()
            else:
                st.error("Please enter an appointment name before saving.")

        st.markdown("#### A little preparation goes a long way")
        st.info("Keep your reports, current medicines list and questions ready before your visit.")

    with right:
        st.markdown("### 📅 Your month at a glance")
        month_choice = st.date_input("Choose a month", value=datetime.date.today().replace(day=1), key="appointment_month")
        month_choice = month_choice.replace(day=1)
        st.markdown(f"**{month_choice.strftime('%B %Y')}**")
        render_month_calendar(appts, "appointment_date", month_choice)

    st.markdown("---")
    st.markdown("### Your appointment list")
    if appts.empty:
        st.markdown("<div class='event-card'><b>No appointments yet</b><br><span style='color:#829487'>Your saved visits will appear here after you add one.</span></div>", unsafe_allow_html=True)
    else:
        appts = appts.copy()
        appts["_sort"] = pd.to_datetime(appts["appointment_date"], errors="coerce")
        appts = appts.sort_values(["_sort", "appointment_time"])
        upcoming = appts[appts["_sort"].dt.date >= datetime.date.today()]
        past = appts[appts["_sort"].dt.date < datetime.date.today()]
        tab_upcoming, tab_past = st.tabs([f"Upcoming ({len(upcoming)})", f"Past ({len(past)})"])
        for tab, frame in [(tab_upcoming, upcoming), (tab_past, past)]:
            with tab:
                if frame.empty:
                    st.caption("Nothing to show here yet.")
                for _, event in frame.iterrows():
                    with st.container(border=True):
                        ec, dc = st.columns([5, 1])
                        with ec:
                            st.markdown(f"**{event['title']}**")
                            st.markdown(f"<span class='event-date'>📅 {event['appointment_date']} &nbsp; · &nbsp; 🕒 {event['appointment_time']}</span>", unsafe_allow_html=True)
                            if event["notes"]:
                                st.caption(event["notes"])
                        with dc:
                            if st.button("Remove", key=f"delete_appt_{event['id']}"):
                                delete_event("appointments", event["id"])
                                st.success("Appointment removed.")
                                st.rerun()

# ---------------------------- Reminders ----------------------------
elif view == "Reminders":
    st.markdown("<div class='hero'><div class='hero-badge'>MY PREGNANCY · LITTLE THINGS MATTER</div><h1>Your Personal Reminders 🔔</h1><p>Save the little tasks that help you feel prepared, supported and organised.</p></div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("### Create a reminder")
        with st.form("reminder_form", clear_on_submit=True):
            title = st.text_input("What would you like to remember?", placeholder="e.g. Take prescribed supplement")
            c1, c2 = st.columns(2)
            with c1:
                date_value = st.date_input("Date", min_value=datetime.date.today(), key="reminder_date")
            with c2:
                time_value = st.time_input("Time", value=datetime.time(9, 0), key="reminder_time", step=datetime.timedelta(minutes=15))
            notes = st.text_area("Extra details (optional)", placeholder="Add a note…", height=100, key="reminder_notes")
            add = st.form_submit_button("＋  Save reminder", use_container_width=True)
        if add:
            if title.strip():
                save_event("reminders", (title.strip(), str(date_value), str(time_value), notes.strip()))
                st.success("Reminder saved.")
                st.rerun()
            else:
                st.error("Please enter what you want to remember.")
    with right:
        st.markdown("### Your reminders")
        reminders = list_events("reminders", "reminder_date")
        if reminders.empty:
            st.markdown("<div class='event-card'><b>Your reminder space is clear 🌿</b><br><span style='color:#829487'>Add a reminder and it will appear here.</span></div>", unsafe_allow_html=True)
        else:
            reminders = reminders.copy()
            reminders["_sort"] = pd.to_datetime(reminders["reminder_date"], errors="coerce")
            reminders = reminders.sort_values(["_sort", "reminder_time"])
            for _, event in reminders.iterrows():
                with st.container(border=True):
                    ec, dc = st.columns([5, 1])
                    with ec:
                        st.markdown(f"**🔔 {event['title']}**")
                        st.markdown(f"<span class='event-date'>{event['reminder_date']} &nbsp; · &nbsp; {event['reminder_time']}</span>", unsafe_allow_html=True)
                        if event["notes"]:
                            st.caption(event["notes"])
                    with dc:
                        if st.button("Remove", key=f"delete_rem_{event['id']}"):
                            delete_event("reminders", event["id"])
                            st.success("Reminder removed.")
                            st.rerun()
    st.caption("Reminders are stored in your MaternaCare account. Automatic phone notifications, SMS and email alerts are not enabled in this version.")

# ---------------------------- Pregnancy education ----------------------------
elif view == "Pregnancy Education":
    st.markdown("<div class='hero'><div class='hero-badge'>LEARN & SUPPORT</div><h1>Pregnancy Education Centre 📚</h1><p>Simple learning resources for each stage of pregnancy.</p></div>", unsafe_allow_html=True)
    topics = {
        "Understanding the trimesters":"Pregnancy is commonly described in three trimesters. Each stage brings different developmental milestones and changes. Your clinician can explain which checks are recommended for your stage.",
        "Common pregnancy changes":"Nausea, tiredness, breast changes and frequent urination can occur. New, severe or worrying symptoms should be discussed with a healthcare professional.",
        "Antenatal appointments":"Regular antenatal visits help monitor your health and the baby's development. Keep a record of questions, medicines and test results to discuss at appointments.",
        "Preparing for birth":"Learn about birth settings, support people, transport, documents and what to pack. Discuss your options and birth preferences with your care team.",
        "Breastfeeding basics":"Breastfeeding is a skill that parents and babies learn together. A trained midwife or lactation professional can help with positioning, latch and feeding concerns.",
        "Newborn care basics":"Learn about safe sleep, newborn feeding cues, hygiene, routine checks and when to seek urgent medical help. Follow local clinical guidance."
    }
    for title, content in topics.items():
        with st.expander("📖 "+title): st.write(content)
    st.markdown("### Myth or fact?")
    myth = st.selectbox("Choose a statement", ["All exercise must stop during pregnancy.", "Every pregnancy has exactly the same symptoms.", "Antenatal visits are useful even when you feel well."])
    if st.button("Reveal answer"):
        answers = {
            "All exercise must stop during pregnancy.":"Myth. Many people can continue suitable activity, but the type and amount should be discussed with their healthcare professional.",
            "Every pregnancy has exactly the same symptoms.":"Myth. Experiences vary. Symptoms that are severe, new or concerning should be assessed.",
            "Antenatal visits are useful even when you feel well.":"Fact. Routine visits monitor health and provide opportunities for screening, advice and questions."
        }
        st.info(answers[myth])

# ---------------------------- Safety guide ----------------------------
elif view == "Safety Guide":
    st.markdown("<div class='hero'><div class='hero-badge'>LEARN & SUPPORT</div><h1>Pregnancy Safety Guide 🛡️</h1><p>Know when symptoms need prompt medical attention.</p></div>", unsafe_allow_html=True)
    st.error("Seek urgent medical assessment for vaginal bleeding, severe abdominal pain, severe headache or vision changes, chest pain, difficulty breathing, seizures, fluid leakage, or reduced baby movements once you have an established movement pattern. Contact your maternity unit or local emergency service.")
    st.markdown("### Contact your care team promptly if you notice")
    st.write("• Fever or feeling seriously unwell\n• Persistent vomiting or inability to keep fluids down\n• New or worsening swelling, especially with headache or visual symptoms\n• Pain, burning or concerns about urination\n• Any symptom that feels unusual or worrying to you")
    st.info("If you think it may be an emergency, do not wait for an app response. Seek medical care immediately.")

# ---------------------------- Profile ----------------------------
elif view == "My Profile":
    st.markdown("<div class='hero'><div class='hero-badge'>ACCOUNT</div><h1>My Pregnancy Profile 🌸</h1><p>Keep your basic pregnancy preferences up to date.</p></div>", unsafe_allow_html=True)
    week_saved, due_saved, lang_saved = get_profile_row()
    with st.form("profile_form"):
        st.text_input("Full name", value=user_name, disabled=True)
        st.text_input("Username", value=username, disabled=True)
        week = st.number_input("Pregnancy week (optional)", 1, 42, int(week_saved or 20))
        default_due = datetime.date.fromisoformat(due_saved) if due_saved else datetime.date.today()+datetime.timedelta(days=140)
        due = st.date_input("Expected due date (optional)", value=default_due)
        language = st.selectbox("Preferred language", ["English", "Hindi", "Hinglish"], index=["English","Hindi","Hinglish"].index(lang_saved) if lang_saved in ["English","Hindi","Hinglish"] else 0)
        save = st.form_submit_button("Save profile →", use_container_width=True)
    if save:
        save_profile_row(week, due, language); st.success("Profile updated."); st.rerun()
    st.caption("Only enter a pregnancy week or due date if you know it. These details organise educational content; they do not determine medical advice.")

# ---------------------------- Admin ----------------------------
elif view == "Admin Dashboard" and is_admin(username):
    st.markdown(f'<div class="hero"><h1>{ADMIN_TITLE}</h1><p>{ADMIN_SUB}</p></div>', unsafe_allow_html=True)
    users_df = get_all_users(); all_preds_df = get_all_predictions(); counts = get_checkup_counts()
    a,b,c = st.columns(3)
    with a: st.metric("Registered users", len(users_df))
    with b: st.metric("Total check-ups", len(all_preds_df))
    with c: st.metric("High-risk flags", int((all_preds_df["risk_level"]=="HIGH").sum()) if not all_preds_df.empty else 0)
    if not users_df.empty:
        users_df["checkup_count"] = users_df["username"].map(counts).fillna(0).astype(int)
        st.dataframe(users_df, use_container_width=True, hide_index=True)
    if not all_preds_df.empty: st.dataframe(format_predictions_table(all_preds_df), use_container_width=True, hide_index=True)

# The existing, original ML check-up form continues below unchanged.
if view != "Health Check-up":
    st.markdown(f'<div class="footer">{FOOTER}</div>', unsafe_allow_html=True)
    st.stop()

# =========================
# STEP 3 — PARAMETERS
# =========================

back_l, back_r, logout_r = st.columns([1, 6, 1])
with back_l:
    if st.button(BACK, key="back_btn"):
        st.session_state.started = False
        st.session_state.view = "Dashboard"
        st.rerun()
with logout_r:
    if st.button(LOGOUT, key="logout_btn_form"):
        do_logout()
        st.rerun()

st.markdown(f"""
<div class="hero">
<div class="blob blob-2"></div>
<h1>{APP_TITLE}</h1>
<p>{welcome_msg(st.session_state.user_name)} — {WELCOME_SUB}</p>
</div>
""", unsafe_allow_html=True)

# =========================
# Load Model
# =========================
@st.cache_resource
def load_all():
    model = joblib.load(os.path.join(BASE_DIR, "voting_model_presplit_smote.pkl"))
    feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names_presplit_smote.pkl"))
    return model, feature_names


model, feature_names = load_all()

st.markdown(
    f'<p class="section-label">{SECTION_YOUR_INFO}</p>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f'<div class="card"><p class="card-title">{CARD_HISTORY}</p>', unsafe_allow_html=True)
    age             = st.number_input(fl("age"),             min_value=10,  max_value=60,  value=None,step=1,placeholder="25")
    gravida         = st.number_input(fl("gravida"),         min_value=0,   max_value=15,  value=None,step=1,placeholder="1")
    para            = st.number_input(fl("para"),            min_value=0,   max_value=15,  value=None,step=1,placeholder="0")
    live_child      = st.number_input(fl("live_child"),      min_value=0,   max_value=15,  value=None,step=1,placeholder="0")
    abortion        = st.number_input(fl("abortion"),        min_value=0,   max_value=10,  value=None,step=1,placeholder="0")
    death           = st.number_input(fl("death"),           min_value=0,   max_value=10,  value=None,step=1,placeholder="0")
    gestational_age = st.number_input(fl("gestational_age"), min_value=1,   max_value=42,  value=None,step=1,placeholder="20")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown(f'<div class="card"><p class="card-title">{CARD_VITALS}</p>', unsafe_allow_html=True)
    systolic_bp      = st.number_input(fl("systolic_bp"),      min_value=70,   max_value=200,   value=None,step=1,placeholder="120")
    diastolic_bp     = st.number_input(fl("diastolic_bp"),     min_value=40,   max_value=130,   value=None,step=1,placeholder="80")
    heart_rate       = st.number_input(fl("heart_rate"),       min_value=40,   max_value=180,   value=None,step=1,placeholder="80")
    body_temp        = st.number_input(fl("body_temp"),        min_value=95.0, max_value=106.0, value=None,step=.1,placeholder="98.6")
    respiratory_rate = st.number_input(fl("respiratory_rate"), min_value=10,   max_value=40,    value=None,step=1,placeholder="18")
    spo2             = st.number_input(fl("spo2"),             min_value=70,   max_value=100,   value=None,step=1,placeholder="98")
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown(f'<div class="card"><p class="card-title">{CARD_LABS}</p>', unsafe_allow_html=True)
    random_blood_sugar = st.number_input(fl("random_blood_sugar"), min_value=50,   max_value=400,   value=None,step=1,placeholder="100")
    hemoglobin         = st.number_input(fl("hemoglobin"),         min_value=4.0,  max_value=20.0,  value=None, step=0.1,placeholder="11.0")
    hba1c              = st.number_input(fl("hba1c"),              min_value=3.0,  max_value=15.0,  value=None,  step=0.1,placeholder="5.5")
    bmi                = st.number_input(fl("bmi"),                min_value=10.0, max_value=50.0,  value=None, step=0.1,placeholder="22.0")
    edema_severity_label = st.selectbox(fl("edema_severity"),options=["None", "Mild", "Severe"],index=None,placeholder="Select severity")
    edema_map = {"None": 0, "Mild": 2, "Severe": 3}
    edema_severity = edema_map.get(edema_severity_label)
    symptoms_score     = st.slider(fl("symptoms_score"),           min_value=0,    max_value=10,    value=2)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if st.button(CHECK_RISK_BTN):

    raw_input = {
        'age_years': age, 'gravida_G': gravida, 'para_P': para,
        'live_child_L': live_child, 'abortion_A': abortion, 'death_D': death,
        'gestational_age_weeks': gestational_age, 'systolic_bp_mmHg': systolic_bp,
        'diastolic_bp_mmHg': diastolic_bp, 'random_blood_sugar_mg_dL': random_blood_sugar,
        'body_temperature_F': body_temp, 'heart_rate_bpm': heart_rate,
        'hemoglobin_g_dL': hemoglobin, 'hba1c_percent': hba1c,
        'respiratory_rate_bpm': respiratory_rate, 'bmi': bmi,
        'spo2_percent': spo2, 'edema_severity': edema_severity,
        'symptoms_score_0_10': symptoms_score
    }

    
    missing = [
        FIELD_LABELS[RAW_COL_TO_FL_KEY[col]]
        for col in RAW_INPUT_COLUMNS
        if raw_input.get(col) is None
    ]
    if missing:
        st.error("⚠️ Please fill in all fields. Missing: " + ", ".join(missing))
        st.stop()

    input_df = pd.DataFrame([raw_input])
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_names]

    probability = model.predict_proba(input_df)[0][1]

    # ── Risk level is decided purely by the AI model's predicted probability ──
    RISK_PROBABILITY_THRESHOLD = 0.30
    risk_level = "HIGH" if probability >= RISK_PROBABILITY_THRESHOLD else "LOW"

    # ── Save to history ──────────────────────────────────────────────────────
    try:
        save_prediction(st.session_state.username, raw_input, risk_level, float(probability))
        saved_ok = True
    except Exception:
        saved_ok = False

    st.markdown(f'<p class="section-label">{SECTION_RESULT}</p>', unsafe_allow_html=True)

    res_col, xai_col = st.columns([1, 1.6])

    with res_col:
        if risk_level == "HIGH":
            st.markdown(f"""
            <div class="result-high">
                <h2>{RESULT_HIGH_TITLE}</h2>
                <p>{RESULT_HIGH_MSG}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-safe">
                <h2>{RESULT_LOW_TITLE}</h2>
                <p>{RESULT_LOW_MSG}</p>
            </div>
            """, unsafe_allow_html=True)

        if saved_ok:
            st.markdown(f'<p style="color:#2E7D5A; font-size:0.85rem; margin-top:10px;">{SAVED_NOTE}</p>', unsafe_allow_html=True)

    with xai_col:
        st.markdown(f'<div class="card"><p class="card-title">{WHY_RESULT}</p>', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#7A6E8A;font-size:0.82rem;margin-top:-12px;margin-bottom:16px;">'
            'This is just for your understanding — the badges below compare your numbers to typical reference ranges. '
            'They do not decide your risk level; only the AI model does that.</p>',
            unsafe_allow_html=True
        )

        checks = [
            (systolic_bp,        90,   140,  sfl('systolic_bp'),      'mmHg'),
            (diastolic_bp,       60,   90,   sfl('diastolic_bp'),     'mmHg'),
            (random_blood_sugar, 70,   140,  sfl('random_blood_sugar'), 'mg/dL'),
            (hba1c,              4.0,  5.6,  sfl('hba1c'),            '%'),
            (hemoglobin,         11.0, 15.0, sfl('hemoglobin'),       'g/dL'),
            (bmi,                18.5, 24.9, sfl('bmi'),              ''),
            (spo2,               95,   100,  sfl('spo2'),             '%'),
            (body_temp,          97.0, 99.0, sfl('body_temp'),        '°F'),
            (heart_rate,         60,   100,  sfl('heart_rate'),       'bpm'),
            (respiratory_rate,   12,   20,   sfl('respiratory_rate'), 'bpm'),
            (symptoms_score,     0,    3,    sfl('symptoms_score'),   ''),
            (age,                18,   35,   sfl('age'),              YRS),
        ]

        high_factors   = []
        low_factors    = []
        normal_factors = []

        for val, lo, hi, label, unit in checks:
            u = f" {unit}" if unit else ""
            if val > hi:
                high_factors.append(f"<b>{label}</b> {ABOVE_NORMAL}: {val}{u} ({lo}–{hi}{u})")
            elif val < lo:
                low_factors.append(f"<b>{label}</b> {BELOW_NORMAL}: {val}{u} ({lo}–{hi}{u})")
            else:
                normal_factors.append(f"<b>{label}</b>: {val}{u} — {WITHIN_NORMAL}")

        if high_factors:
            st.markdown(f'<p class="card-title" style="color:#C0622A;font-size:0.72rem;letter-spacing:1.5px;">{ELEVATED_PARAMS}</p>', unsafe_allow_html=True)
            for f in high_factors:
                st.markdown(f'<div class="factor-tag">⬆ {f}</div>', unsafe_allow_html=True)

        if low_factors:
            st.markdown('<br>', unsafe_allow_html=True)
            st.markdown(f'<p class="card-title" style="color:#2A5EA0;font-size:0.72rem;letter-spacing:1.5px;">{LOW_PARAMS}</p>', unsafe_allow_html=True)
            for f in low_factors:
                st.markdown(f'<div class="factor-tag" style="border-left-color:#5A8ABF;background:#EEF3FE;color:#1A3060;">⬇ {f}</div>', unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)
        st.markdown(f'<p class="card-title" style="color:#2E7D5A;font-size:0.72rem;letter-spacing:1.5px;">{NORMAL_PARAMS}</p>', unsafe_allow_html=True)
        for f in normal_factors:
            st.markdown(f'<div class="factor-tag" style="border-left-color:#72BFA0;background:#EEF7F2;color:#1A4A30;">✓ {f}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

st.markdown(f'<div class="footer">{FOOTER}</div>', unsafe_allow_html=True)