# ============================================================
# CyberShield — Adaptive Scam Detection System
# TF-IDF + MiniLM + handcrafted feature-fusion dashboard
# ============================================================

import streamlit as st
import textwrap
import sys
import os

# Ensure project root is importable before importing project modules.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.hybrid_predict import HybridPredictor
from src.decision_fusion import predict_with_rules


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CyberShield — Hybrid Threat Analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto"
)


# ============================================================
# CATEGORY INFORMATION
# ============================================================

CATEGORY_INFO = {
    "safe": {
        "id": 0,
        "emoji": "✅",
        "tone": "safe",
        "desc": "This message appears safe and legitimate.",
        "what_is": "A message classified as safe does not currently match one of the model's threat categories. This is not proof of safety; check unexpected links, attachments, and requests independently.",
        "advice": "No action needed. Continue normally."
    },

    "phishing": {
        "id": 1,
        "emoji": "🎣",
        "tone": "danger",
        "desc": "Attempts to steal credentials or personal information.",
        "what_is": "Phishing is a deceptive message designed to make someone reveal sensitive information or visit a fake website. Attackers often imitate familiar services and use links or login prompts to collect data.",
        "advice": "Do NOT click links or provide personal information."
    },

    "urgency_manipulation": {
        "id": 2,
        "emoji": "⚡",
        "tone": "warning",
        "desc": "Creates artificial urgency to force quick action.",
        "what_is": "Urgency manipulation pressures someone to act immediately by creating fear, deadlines, or threats. The pressure is intended to stop the recipient from pausing and verifying the request.",
        "advice": "Pause and verify. Avoid acting under pressure."
    },

    "authority_impersonation": {
        "id": 3,
        "emoji": "🎭",
        "tone": "danger",
        "desc": "Pretends to be from a trusted authority or institution.",
        "what_is": "Authority impersonation occurs when a message pretends to come from a trusted organization or person, such as a bank, government body, employer, or support team, to gain compliance or information.",
        "advice": "Contact the real organization through official channels."
    },

    "financial_scam": {
        "id": 4,
        "emoji": "💰",
        "tone": "danger",
        "desc": "Offers fake financial rewards or requests money.",
        "what_is": "A financial scam uses deceptive claims or requests to obtain money or banking information. Common patterns include fake prizes, refunds, investment opportunities, payment demands, and requests for transfers.",
        "advice": "Never send money or share banking details based on unsolicited messages."
    },

    "malware_suspicious_link": {
        "id": 5,
        "emoji": "🦠",
        "tone": "danger",
        "desc": "Contains suspicious links or malware delivery attempts.",
        "what_is": "This category covers messages that may lead to malicious websites, downloads, or attachments. Opening them could expose a device or account to harmful software or credential theft.",
        "advice": "Do NOT click suspicious links or download attachments."
    },

    "credential_theft": {
        "id": 6,
        "emoji": "🔑",
        "tone": "danger",
        "desc": "Targets passwords, OTPs, PINs, or account credentials.",
        "what_is": "Credential theft targets passwords, one-time passwords (OTPs), PINs, or other account access details. A message may ask the recipient to share these details or enter them on a deceptive page.",
        "advice": "Never share OTPs, passwords, or PINs."
    }
}


# Detailed threat intelligence shown in the explanation card.
THREAT_DETAILS = {
    "safe": {
        "how": "The message does not currently match the model's defined attack patterns.",
        "signs": "No strong indicators were identified. Still inspect unexpected links, attachments, payment requests, and sender details.",
        "impact": "No specific threat was identified by the classifier. Undetected or unfamiliar threats may still exist.",
        "action": "Continue cautiously. Verify unexpected requests through a trusted channel."
    },
    "phishing": {
        "how": "An attacker impersonates a legitimate service and directs the recipient to a deceptive page or conversation to collect sensitive information.",
        "signs": "Unexpected login links, mismatched domains, requests to verify account details, unusual sender addresses, and generic greetings.",
        "impact": "Stolen personal information, compromised accounts, identity misuse, or unauthorized access.",
        "action": "Do not open suspicious links or enter credentials. Visit the official website directly and verify the sender."
    },
    "urgency_manipulation": {
        "how": "The attacker creates artificial pressure using deadlines, threats, account suspension warnings, or claims that immediate action is required.",
        "signs": "Phrases such as 'act now', 'within minutes', 'final warning', or threats of losing access unless you respond immediately.",
        "impact": "Rushed decisions can lead to credential disclosure, fraudulent payments, or unsafe downloads.",
        "action": "Pause. Do not let a deadline dictate your decision. Contact the organization using independently verified details."
    },
    "authority_impersonation": {
        "how": "The sender pretends to represent a trusted institution, government department, employer, bank, or support team to gain cooperation.",
        "signs": "Claims of official authority, threats of penalties, requests for confidential information, unusual payment instructions, or pressure to bypass normal procedures.",
        "impact": "Disclosure of sensitive information, financial loss, account compromise, or misuse of institutional trust.",
        "action": "Do not rely on the sender's claimed identity. Contact the real institution through its official website or known contact number."
    },
    "financial_scam": {
        "how": "The attacker uses fake rewards, refunds, investments, job offers, emergencies, or payment demands to persuade someone to transfer money or reveal banking details.",
        "signs": "Unexpected prizes, advance fees, guaranteed returns, requests for bank details, unfamiliar payment accounts, or pressure to transfer money.",
        "impact": "Direct financial loss, unauthorized transactions, stolen banking information, or follow-up fraud.",
        "action": "Do not transfer money or share banking information based on an unsolicited message. Verify the offer independently."
    },
    "malware_suspicious_link": {
        "how": "The message may direct the recipient to a harmful website or encourage the download or execution of a malicious file.",
        "signs": "Unexpected attachments, unfamiliar download links, shortened URLs, requests to install software, or instructions to enable macros or run files.",
        "impact": "Malware infection, data theft, device compromise, unauthorized access, or further attacks.",
        "action": "Do not open the link or run the attachment. Verify the source and scan files with trusted security software."
    },
    "credential_theft": {
        "how": "The attacker attempts to obtain passwords, OTPs, PINs, verification codes, or other information used to access an account.",
        "signs": "Requests to share an OTP or password, enter login details through an unexpected link, or provide security codes to someone claiming to offer support.",
        "impact": "Account takeover, unauthorized transactions, identity misuse, and loss of access to personal or financial accounts.",
        "action": "Never share passwords, OTPs, or PINs. If credentials were disclosed, change the password through the official service and secure the account immediately."
    }
}


CAT_COLORS = {
    "safe": "#52b788",
    "phishing": "#e63946",
    "urgency_manipulation": "#e07b39",
    "authority_impersonation": "#c1121f",
    "financial_scam": "#9b2226",
    "malware_suspicious_link": "#6a0572",
    "credential_theft": "#1e4db7"
}


# ============================================================
# QUICK EXAMPLES
# ============================================================

EXAMPLES = {
    "-- Select an example --": "",

    "Authority Impersonation — Bank":
        "As a valued customer of HDFC Bank, we noticed unusual activity "
        "on your account. Please verify your account details immediately "
        "to avoid suspension.",

    "Urgency Manipulation — Account Closure":
        "Your account will be permanently blocked in 10 minutes. "
        "Click this link immediately to prevent losing access.",

    "Phishing — Fake Login":
        "Your account has been suspended. Verify your identity now "
        "by logging in through this link: http://secure-login.example.com",

    "Obfuscation — Leet Speak":
        "V3r1fy your acc0unt n0w or it w1ll be cl0sed: "
        "http://secure-bank.tk/l0gin",

    "Credential Theft — OTP":
        "Your OTP is required to complete verification. Please share "
        "your OTP and password immediately to avoid account closure.",

    "Financial Scam — Lottery":
        "Congratulations! You won a lottery of $1,000,000. "
        "Send your bank account details to claim your prize.",

    "Malware — Suspicious Download":
        "Your package delivery failed. Download the attached file "
        "and install the application to track your package.",

    "Safe — Casual Message":
        "Hey, are we still on for lunch tomorrow at 1pm? Let me know!"
}


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

:root {
    --navy: #0f1f3d;
    --blue: #2563eb;
    --blue-dark: #1e4db7;
    --green: #2d6a4f;
    --red: #c1121f;
    --orange: #e07b39;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp {
    background-color: #0d1117 !important;
    color: #e6edf3 !important;
}

/* Hide Streamlit header/footer */
#MainMenu,
footer,
header {
    visibility: hidden;
}

/* Main container */
.block-container {
    max-width: 1450px !important;
    padding-top: 0.5rem !important;
    padding-bottom: 2rem !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #102142 !important;
    border-right: 1px solid #24385e !important;
}

section[data-testid="stSidebar"] * {
    color: #c8d4f0 !important;
}

section[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

/* Sidebar statistics */
.cs-sidebar-stat {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 9px;
    padding: 11px 13px;
    margin-bottom: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.cs-sidebar-stat-label {
    font-size: 11px;
    color: #9db0d2;
}

.cs-sidebar-stat-value {
    font-size: 13px;
    color: #ffffff;
    font-weight: 700;
}

/* Category list */
.cs-cat-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 9px;
    font-size: 12px;
    color: #b7c6df;
    border-radius: 7px;
}

.cs-cat-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
}

/* Header */
.cs-header {
    background: #102142;
    padding: 12px 24px;
    border: 1px solid #20375f;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 25px;
}

.cs-header-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.cs-header-logo {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #2563eb, #1e4db7);
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
}

.cs-header-title {
    color: white;
    font-size: 18px;
    font-weight: 700;
}

.cs-header-sub {
    color: #8fa6d0;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.cs-header-badges {
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
}

.cs-header-badge {
    padding: 5px 9px;
    border-radius: 20px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.10);
    font-size: 9px;
    color: #b6c5df;
}

.cs-header-badge.live {
    color: #4ade80;
    background: rgba(45,196,108,0.12);
    border-color: rgba(45,196,108,0.25);
}

/* Section labels */
.cs-section-label {
    font-size: 10px;
    font-weight: 700;
    color: #3b82f6;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
}

.cs-section-title {
    font-size: 27px;
    font-weight: 700;
    color: #e6edf3;
    margin-bottom: 6px;
}

.cs-section-desc {
    font-size: 12px;
    color: #8794a9;
    line-height: 1.6;
    margin-bottom: 20px;
}

/* Text area */
.stTextArea textarea {
    background: #f4f6fb !important;
    color: #172033 !important;
    border: 1px solid #d4dbea !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
}

.stTextArea textarea:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37,99,235,0.15) !important;
}

/* Primary button */
.stButton button[kind="primary"] {
    background: linear-gradient(135deg, #1e4db7, #2563eb) !important;
    border: none !important;
    color: white !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 12px !important;
}

/* Secondary button */
.stButton button:not([kind="primary"]) {
    background: #ffffff !important;
    color: #172033 !important;
    border: 1px solid #d4dbea !important;
    border-radius: 9px !important;
}

/* Information cards */
.cs-how-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 20px;
    min-height: 145px;
    border: 1px solid #e0e5ee;
    margin-bottom: 10px;
}

.cs-layer-badge {
    display: inline-block;
    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 4px 8px;
    border-radius: 20px;
    background: #eff4ff;
    color: #2563eb;
    margin-bottom: 9px;
}

.cs-layer-badge.red {
    background: #fff0f0;
    color: #d64252;
}

.cs-layer-title {
    font-size: 14px;
    color: #15223d;
    font-weight: 700;
    margin-bottom: 6px;
}

.cs-layer-desc {
    font-size: 11px;
    color: #64718a;
    line-height: 1.6;
    margin-bottom: 12px;
}

.cs-layer-stat {
    display: flex;
    align-items: baseline;
    gap: 6px;
}

.cs-layer-stat-num {
    font-size: 23px;
    font-weight: 700;
    color: #15223d;
}

.cs-layer-stat-label {
    font-size: 10px;
    color: #8290a8;
}

/* Result banner */
.cs-verdict {
    border-radius: 12px;
    padding: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 20px;
    border: 1px solid;
}

.cs-verdict.safe {
    background: #102a21;
    border-color: #2d6a4f;
}

.cs-verdict.danger {
    background: #32191d;
    border-color: #a63242;
}

.cs-verdict.warning {
    background: #302719;
    border-color: #b88632;
}

.cs-verdict-icon {
    font-size: 36px;
}

.cs-verdict-label {
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.75;
}

.cs-verdict-title {
    font-size: 21px;
    font-weight: 700;
    margin: 4px 0;
}

.cs-verdict-desc {
    font-size: 12px;
    opacity: 0.85;
    margin-bottom: 9px;
}

.cs-verdict-advice {
    font-size: 12px;
    font-weight: 600;
}

/* Metrics */
.cs-metrics-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 20px;
}

.cs-metric {
    background: #151c28;
    border: 1px solid #263244;
    border-radius: 10px;
    padding: 15px;
}

.cs-metric-label {
    font-size: 10px;
    color: #8794a9;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 8px;
}

.cs-metric-value {
    font-size: 22px;
    font-weight: 700;
    color: #e6edf3;
}

.cs-metric-sub {
    font-size: 10px;
    color: #8794a9;
    margin-top: 5px;
}

/* Analysis cards */
.cs-analysis-card {
    background: #151c28;
    border: 1px solid #263244;
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 15px;
}

.cs-analysis-card-header {
    padding: 14px 18px;
    border-bottom: 1px solid #263244;
    display: flex;
    align-items: center;
    gap: 10px;
}

.cs-analysis-card-icon {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.cs-analysis-card-icon.blue {
    background: #1d3357;
}

.cs-analysis-card-icon.orange {
    background: #3a2c1b;
}

.cs-analysis-card-title {
    font-size: 13px;
    font-weight: 700;
    color: #e6edf3;
}

.cs-analysis-card-sub {
    font-size: 10px;
    color: #8794a9;
}

.cs-analysis-card-body {
    padding: 18px;
}

/* Probability bars */
.cs-prob-row {
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 12px;
}

.cs-prob-label {
    width: 155px;
    font-size: 11px;
    color: #b6c1d2;
    flex-shrink: 0;
}

.cs-prob-track {
    flex: 1;
    height: 7px;
    background: #263244;
    border-radius: 10px;
    overflow: hidden;
}

.cs-prob-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563eb, #60a5fa);
    border-radius: 10px;
}

.cs-prob-fill.top {
    background: linear-gradient(90deg, #1e4db7, #3b82f6);
}

.cs-prob-pct {
    width: 42px;
    text-align: right;
    font-size: 10px;
    color: #b6c1d2;
}

/* Prediction box */
.cs-ml-prediction {
    background: #1d2635;
    border: 1px solid #2e3b4f;
    border-radius: 10px;
    padding: 14px;
    display: flex;
    gap: 12px;
    align-items: center;
    margin-bottom: 16px;
}

.cs-ml-pred-emoji {
    font-size: 27px;
}

.cs-ml-pred-label {
    font-size: 9px;
    color: #8794a9;
    text-transform: uppercase;
}

.cs-ml-pred-value {
    font-size: 15px;
    font-weight: 700;
    color: #e6edf3;
}

.cs-ml-pred-conf {
    font-size: 11px;
    color: #b6c1d2;
}

/* Footer */
.cs-footer {
    text-align: center;
    padding: 25px 0;
    margin-top: 35px;
    border-top: 1px solid #263244;
    font-size: 10px;
    color: #8794a9;
}

/* Responsive */
@media (max-width: 768px) {
    .cs-header {
        flex-direction: column;
        gap: 12px;
        align-items: flex-start;
    }

    .cs-metrics-row {
        grid-template-columns: 1fr;
    }

    .cs-prob-label {
        width: 110px;
    }
}



/* ============================================================
   CYBERSHIELD SPACE THEME + RESPONSIVE LAYOUT
   Designed for phones, tablets, 24-inch FHD and 27-inch QHD displays.
   ============================================================ */

:root {
    --space-ink: #080817;
    --space-navy: #0c1028;
    --space-purple: #21113f;
    --space-violet: #8b5cf6;
    --space-blue: #4f8cff;
    --space-cyan: #66d9ff;
    --space-text: #edf0ff;
    --space-muted: #b3b8d6;
    --glass: rgba(16, 18, 48, 0.76);
    --glass-border: rgba(157, 139, 255, 0.24);
}

/* Layered night-sky background: no external image dependency. */
.stApp {
    background:
        radial-gradient(ellipse at 15% 18%, rgba(105, 49, 166, .36), transparent 34%),
        radial-gradient(ellipse at 82% 12%, rgba(35, 93, 173, .32), transparent 33%),
        radial-gradient(ellipse at 55% 78%, rgba(80, 38, 130, .24), transparent 38%),
        linear-gradient(145deg, #070817 0%, #10102b 48%, #090d20 100%) !important;
    background-attachment: fixed !important;
    color: var(--space-text) !important;
    min-height: 100vh;
    position: relative;
}

/* Fine star points and subtle cosmic glow. */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: .62;
    background-image:
        radial-gradient(1px 1px at 8% 14%, #fff 98%, transparent),
        radial-gradient(1px 1px at 19% 72%, #dce7ff 98%, transparent),
        radial-gradient(2px 2px at 31% 28%, #fff 98%, transparent),
        radial-gradient(1px 1px at 47% 83%, #c9d7ff 98%, transparent),
        radial-gradient(1px 1px at 63% 19%, #fff 98%, transparent),
        radial-gradient(2px 2px at 77% 56%, #d8caff 98%, transparent),
        radial-gradient(1px 1px at 91% 31%, #fff 98%, transparent),
        radial-gradient(1px 1px at 87% 88%, #c9e8ff 98%, transparent);
    background-size: 370px 290px;
}

/* Keep the actual app content above the decorative sky. */
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stSidebar"] {
    position: relative;
    z-index: 1;
}

.block-container {
    width: 100% !important;
    max-width: 1760px !important;
    padding: clamp(1rem, 2vw, 2rem) clamp(1rem, 3vw, 3.25rem) 3rem !important;
}

/* Sidebar: dark translucent purple-blue glass. */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(20, 17, 48, .96), rgba(10, 19, 43, .96)) !important;
    border-right: 1px solid rgba(151, 132, 255, .25) !important;
    backdrop-filter: blur(18px);
}

/* Main dashboard panels/cards. */
.cs-header,
.cs-how-card,
.cs-metric,
.cs-analysis-card,
.cs-ml-prediction,
.cs-sidebar-stat {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    box-shadow: 0 12px 34px rgba(0, 0, 0, .20), inset 0 1px 0 rgba(255,255,255,.035);
    backdrop-filter: blur(14px);
}

.cs-header {
    border-radius: 16px;
    padding: clamp(14px, 1.5vw, 22px) clamp(16px, 2vw, 30px);
    margin-bottom: clamp(18px, 2vw, 30px);
}

.cs-header-logo {
    background: linear-gradient(135deg, #7654db, #287fe8) !important;
    box-shadow: 0 0 22px rgba(112, 91, 255, .35);
}

.cs-header-title,
.cs-section-title,
.cs-verdict-title,
.cs-metric-value,
.cs-analysis-card-title,
.cs-ml-pred-value {
    color: #f3f1ff !important;
}

.cs-header-sub,
.cs-section-desc,
.cs-metric-label,
.cs-metric-sub,
.cs-analysis-card-sub,
.cs-footer,
.cs-prob-label,
.cs-prob-pct {
    color: var(--space-muted) !important;
}

.cs-section-label {
    color: #a99aff !important;
}

.cs-layer-title,
.cs-layer-desc,
.cs-layer-stat-num,
.cs-layer-stat-label {
    color: #e8e8ff !important;
}

.cs-layer-badge {
    background: rgba(109, 91, 220, .20) !important;
    color: #c7bdff !important;
    border: 1px solid rgba(160, 143, 255, .22);
}

.cs-layer-badge.red {
    background: rgba(220, 70, 110, .15) !important;
    color: #ffb7c8 !important;
}

.cs-analysis-card-header {
    border-bottom-color: rgba(157, 139, 255, .18) !important;
}

.cs-analysis-card-icon.blue {
    background: rgba(61, 116, 224, .22) !important;
}

.cs-analysis-card-icon.orange {
    background: rgba(190, 115, 57, .20) !important;
}

.cs-prob-track {
    background: rgba(196, 199, 255, .14) !important;
}

.cs-prob-fill,
.cs-prob-fill.top {
    background: linear-gradient(90deg, #7756e8, #4ca9ff) !important;
}

.stTextArea textarea {
    background: rgba(9, 13, 34, .88) !important;
    color: #f3f1ff !important;
    border: 1px solid rgba(143, 133, 255, .38) !important;
    border-radius: 13px !important;
    min-height: 150px;
}

.stTextArea textarea::placeholder {
    color: #9699bb !important;
}

.stTextArea textarea:focus {
    border-color: #8d7bff !important;
    box-shadow: 0 0 0 2px rgba(141, 123, 255, .20), 0 0 22px rgba(95, 113, 255, .12) !important;
}

.stButton button[kind="primary"] {
    background: linear-gradient(115deg, #6546cf, #276fce) !important;
    border: 1px solid rgba(190, 178, 255, .30) !important;
    color: #fff !important;
    border-radius: 11px !important;
    min-height: 44px;
    box-shadow: 0 7px 22px rgba(64, 75, 190, .22);
    transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}

.stButton button[kind="primary"]:hover {
    transform: translateY(-2px);
    filter: brightness(1.12);
    box-shadow: 0 10px 28px rgba(94, 90, 220, .34);
}

.stButton button:not([kind="primary"]) {
    background: rgba(29, 29, 65, .88) !important;
    color: #e9e7ff !important;
    border: 1px solid rgba(157, 139, 255, .30) !important;
    border-radius: 11px !important;
    min-height: 44px;
}

/* Streamlit columns should not force horizontal overflow. */
[data-testid="stHorizontalBlock"] {
    gap: clamp(.55rem, 1.2vw, 1.25rem);
}

[data-testid="stVerticalBlock"] {
    min-width: 0;
}

/* Tablets and smaller laptops. */
@media (max-width: 1100px) {
    .block-container {
        max-width: 100% !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }

    .cs-section-title {
        font-size: clamp(22px, 3vw, 27px) !important;
    }

    .cs-metrics-row {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}

/* Phones and narrow tablets. */
@media (max-width: 768px) {
    .block-container {
        padding: 1rem .85rem 2rem !important;
    }

    section[data-testid="stSidebar"] {
        min-width: 0 !important;
    }

    .cs-header {
        flex-direction: column;
        align-items: flex-start;
        gap: 12px;
        padding: 15px;
    }

    .cs-header-title {
        font-size: 16px !important;
    }

    .cs-header-badges {
        gap: 6px;
    }

    .cs-section-title {
        font-size: 22px !important;
        line-height: 1.25 !important;
    }

    .cs-section-desc {
        font-size: 12px !important;
    }

    .cs-metrics-row {
        grid-template-columns: 1fr !important;
        gap: 9px !important;
    }

    .cs-metric {
        padding: 13px;
    }

    .cs-metric-value {
        font-size: 20px !important;
    }

    .cs-verdict {
        align-items: flex-start;
        padding: 15px;
        gap: 11px;
    }

    .cs-verdict-icon {
        font-size: 27px;
    }

    .cs-verdict-title {
        font-size: 18px !important;
        overflow-wrap: anywhere;
    }

    .cs-analysis-card-body {
        padding: 13px;
    }

    .cs-prob-row {
        gap: 7px;
    }

    .cs-prob-label {
        width: 105px;
        font-size: 10px;
    }

    .cs-prob-pct {
        width: 38px;
    }

    .stTextArea textarea {
        font-size: 16px !important; /* prevents iOS zoom on focus */
        min-height: 135px;
    }

    .stButton button {
        width: 100%;
    }
}

/* Very small phones. */
@media (max-width: 420px) {
    .block-container {
        padding-left: .65rem !important;
        padding-right: .65rem !important;
    }

    .cs-header-logo {
        width: 32px;
        height: 32px;
        font-size: 16px;
    }

    .cs-header-title {
        font-size: 15px !important;
    }

    .cs-header-badge {
        font-size: 8px;
        padding: 4px 7px;
    }

    .cs-prob-label {
        width: 88px;
        font-size: 9px;
    }

    .cs-prob-pct {
        width: 34px;
        font-size: 9px;
    }

    .cs-verdict {
        flex-direction: column;
    }
}

/* Standard 24-inch Full HD monitors (commonly 1920x1080). */
@media (min-width: 1500px) and (max-width: 2199px) {
    .block-container {
        max-width: 1680px !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
    }

    .cs-section-title {
        font-size: 29px !important;
    }

    .cs-analysis-card-body {
        padding: 20px;
    }
}

/* 27-inch QHD and larger desktop monitors (commonly 2560x1440). */
@media (min-width: 2200px) {
    .block-container {
        max-width: 1900px !important;
        padding-left: 3.5rem !important;
        padding-right: 3.5rem !important;
    }

    .cs-header {
        padding: 22px 32px;
    }

    .cs-header-title {
        font-size: 21px !important;
    }

    .cs-section-title {
        font-size: 32px !important;
    }

    .cs-section-desc {
        font-size: 14px !important;
    }

    .cs-metric {
        padding: 20px;
    }

    .cs-metric-value {
        font-size: 26px !important;
    }
}

/* Respect reduced-motion preferences. */
@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        scroll-behavior: auto !important;
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}



/* ============================================================
   RESULT EXPERIENCE + PORTRAIT DISPLAY REFINEMENTS
   ============================================================ */
.cs-result-kicker {
    color: #b7a8ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
    margin: 6px 0 10px;
}
.cs-severity {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border-radius: 999px;
    padding: 6px 11px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .06em;
    border: 1px solid;
    margin: 0 0 12px;
}
.cs-severity.safe {
    color: #9af0c4;
    background: rgba(38, 170, 112, .13);
    border-color: rgba(90, 220, 160, .35);
}
.cs-severity.medium {
    color: #ffd58a;
    background: rgba(225, 154, 46, .13);
    border-color: rgba(255, 190, 90, .35);
}
.cs-severity.high {
    color: #ffb1c0;
    background: rgba(225, 65, 105, .14);
    border-color: rgba(255, 110, 145, .38);
}
.cs-explain-box {
    background: rgba(24, 25, 62, .72);
    border: 1px solid rgba(157, 139, 255, .25);
    border-radius: 12px;
    padding: 15px 17px;
    margin: 12px 0 18px;
}
.cs-explain-title {
    color: #e9e5ff;
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 7px;
}
.cs-explain-text {
    color: #c4c8e5;
    font-size: 12px;
    line-height: 1.65;
}
.cs-confidence-wrap {
    background: rgba(12, 15, 39, .72);
    border: 1px solid rgba(157, 139, 255, .20);
    border-radius: 11px;
    padding: 13px 15px;
    margin: 10px 0 16px;
}
.cs-confidence-head {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    color: #c7c9e5;
    font-size: 11px;
    margin-bottom: 9px;
}
.cs-confidence-track {
    height: 9px;
    border-radius: 20px;
    background: rgba(205, 207, 255, .13);
    overflow: hidden;
}
.cs-confidence-fill {
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #8b5cf6, #45b8ff);
    box-shadow: 0 0 15px rgba(91, 151, 255, .32);
}
.cs-scan-line {
    height: 3px;
    width: 100%;
    border-radius: 10px;
    overflow: hidden;
    background: rgba(145, 126, 255, .13);
    margin: 10px 0 15px;
    position: relative;
}
.cs-scan-line::after {
    content: "";
    display: block;
    height: 100%;
    width: 32%;
    background: linear-gradient(90deg, transparent, #a78bfa, #62d7ff, transparent);
    animation: cs-scan 1.35s ease-in-out infinite;
}
@keyframes cs-scan {
    from { transform: translateX(-110%); }
    to { transform: translateX(330%); }
}
div[data-testid="stExpander"] {
    background: rgba(17, 19, 49, .70);
    border: 1px solid rgba(157, 139, 255, .22);
    border-radius: 11px;
}
div[data-testid="stExpander"] summary {
    color: #e8e5ff !important;
    font-weight: 650;
}
.stAlert {
    border-radius: 11px;
}
.stTextArea label {
    color: #c9c5ed !important;
    font-weight: 600 !important;
}
.stSelectbox label {
    color: #c9c5ed !important;
}

/* Portrait monitors: treat narrow/vertical viewports like a tablet.
   Streamlit columns wrap into one column to avoid squeezed cards. */
@media (orientation: portrait) and (min-width: 700px) {
    .block-container {
        max-width: 1120px !important;
        padding-left: clamp(1rem, 3vw, 2rem) !important;
        padding-right: clamp(1rem, 3vw, 2rem) !important;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 100% !important;
        min-width: min(100%, 520px) !important;
    }
}
@media (max-width: 768px) {
    .cs-explain-box { padding: 12px; }
    .cs-confidence-wrap { padding: 11px; }
    .cs-verdict-title { line-height: 1.25; }
    .cs-analysis-card { margin-bottom: 12px; }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
}
@media (prefers-reduced-motion: reduce) {
    .cs-scan-line::after { animation: none; width: 100%; opacity: .45; }
}



/* ============================================================
   CYBERSHIELD ACCESSIBILITY + DISPLAY-SIZE OVERRIDES
   Breakpoints target common viewport widths, not physical inches.
   ============================================================ */

/* Base typography: larger and easier to read. */
html, body, [class*="css"], .stMarkdown, .stText,
[data-testid="stCaptionContainer"] {
    font-size: 16px;
}
.cs-sidebar-stat-label { font-size: 14px !important; }
.cs-sidebar-stat-value { font-size: 15px !important; }
.cs-cat-pill { font-size: 14px !important; padding: 9px 10px !important; }
.cs-header-logo {
    width: 54px !important;
    height: 54px !important;
    min-width: 54px;
    font-size: 29px !important;
    border-radius: 13px !important;
}
.cs-header-title { font-size: 23px !important; }
.cs-header-sub { font-size: 12px !important; }
.cs-header-badge { font-size: 12px !important; padding: 7px 11px !important; }
.cs-section-label { font-size: 13px !important; }
.cs-section-title { font-size: 32px !important; }
.cs-section-desc { font-size: 15px !important; }
.stTextArea textarea { font-size: 17px !important; }
.stTextArea label, .stSelectbox label { font-size: 15px !important; }
.stButton button { font-size: 15px !important; min-height: 48px; }
.cs-layer-badge { font-size: 11px !important; }
.cs-layer-title { font-size: 17px !important; }
.cs-layer-desc { font-size: 14px !important; }
.cs-layer-stat-num { font-size: 27px !important; }
.cs-layer-stat-label { font-size: 13px !important; }
.cs-verdict-icon { font-size: 46px !important; }
.cs-verdict-label { font-size: 12px !important; }
.cs-verdict-title { font-size: 25px !important; }
.cs-verdict-desc, .cs-verdict-advice { font-size: 15px !important; line-height: 1.55; }
.cs-metric-label { font-size: 12px !important; }
.cs-metric-value { font-size: 25px !important; overflow-wrap: anywhere; }
.cs-metric-sub { font-size: 13px !important; }
.cs-analysis-card-icon { width: 42px !important; height: 42px !important; font-size: 20px; }
.cs-analysis-card-title { font-size: 16px !important; }
.cs-analysis-card-sub { font-size: 13px !important; }
.cs-prob-label { font-size: 13px !important; }
.cs-prob-pct { font-size: 13px !important; }
.cs-ml-pred-emoji { font-size: 36px !important; }
.cs-ml-pred-label { font-size: 12px !important; }
.cs-ml-pred-value { font-size: 18px !important; }
.cs-ml-pred-conf { font-size: 14px !important; }
.cs-result-kicker { font-size: 13px !important; }
.cs-severity { font-size: 13px !important; }
.cs-explain-title { font-size: 16px !important; }
.cs-explain-text { font-size: 15px !important; line-height: 1.7 !important; }
.cs-confidence-head { font-size: 14px !important; }
.cs-footer { font-size: 12px !important; line-height: 1.7; }

/* New threat explanation card. */
.cs-threat-card {
    background: linear-gradient(135deg, rgba(32, 31, 77, .88), rgba(17, 34, 67, .88));
    border: 1px solid rgba(132, 151, 255, .32);
    border-radius: 14px;
    padding: 20px 22px;
    margin: 14px 0 20px;
    box-shadow: 0 10px 28px rgba(0,0,0,.18);
}
.cs-threat-card-heading {
    display: flex;
    align-items: center;
    gap: 11px;
    color: #f1efff;
    font-size: 18px;
    font-weight: 800;
    margin-bottom: 10px;
}
.cs-threat-card-icon {
    display: inline-flex;
    width: 40px;
    height: 40px;
    align-items: center;
    justify-content: center;
    border-radius: 11px;
    background: rgba(139, 92, 246, .20);
    font-size: 22px;
}
.cs-threat-card-text {
    color: #d0d4ef;
    font-size: 15px;
    line-height: 1.75;
}

/* Mobile phones: compact, single-column, touch-friendly. */
@media (max-width: 600px) {
    .block-container { padding: .85rem .75rem 1.5rem !important; }
    .cs-header { padding: 15px !important; gap: 13px !important; }
    .cs-header-logo {
        width: 48px !important; height: 48px !important;
        min-width: 48px; font-size: 26px !important;
    }
    .cs-header-title { font-size: 21px !important; }
    .cs-header-sub { font-size: 11px !important; }
    .cs-header-badges { gap: 7px !important; }
    .cs-header-badge { font-size: 11px !important; }
    .cs-section-title { font-size: 25px !important; }
    .cs-section-desc { font-size: 14px !important; }
    .cs-metrics-row { grid-template-columns: 1fr !important; }
    .cs-metric-value { font-size: 23px !important; }
    .cs-verdict { align-items: flex-start !important; padding: 15px !important; }
    .cs-verdict-icon { font-size: 36px !important; }
    .cs-verdict-title { font-size: 21px !important; }
    .cs-verdict-desc, .cs-verdict-advice { font-size: 14px !important; }
    .cs-prob-label { width: 112px !important; font-size: 11px !important; }
    .cs-prob-pct { width: 42px !important; font-size: 11px !important; }
    .cs-threat-card { padding: 15px !important; }
    .cs-threat-card-heading { font-size: 16px !important; }
    .cs-threat-card-text { font-size: 14px !important; }
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 100% !important; min-width: 100% !important;
    }
}

/* Tablets and compact laptop windows. */
@media (min-width: 601px) and (max-width: 1024px) {
    .block-container { max-width: 100% !important; padding: 1.2rem 1.25rem 2rem !important; }
    .cs-header-logo { width: 52px !important; height: 52px !important; font-size: 28px !important; }
    .cs-section-title { font-size: 29px !important; }
    .cs-metrics-row { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
    .cs-prob-label { width: 135px !important; }
    .cs-threat-card-text { font-size: 15px !important; }
}

/* Typical 24-inch Full HD monitor viewport (roughly 1920 CSS pixels wide). */
@media (min-width: 1025px) and (max-width: 1999px) {
    .block-container { max-width: 1660px !important; padding-left: 2.2rem !important; padding-right: 2.2rem !important; }
    .cs-header-logo { width: 58px !important; height: 58px !important; font-size: 31px !important; }
    .cs-header-title { font-size: 25px !important; }
    .cs-section-title { font-size: 34px !important; }
    .cs-threat-card { padding: 22px 25px; }
}

/* Typical 27-inch QHD / large desktop viewport. */
@media (min-width: 2000px) {
    .block-container { max-width: 1900px !important; padding-left: 3rem !important; padding-right: 3rem !important; }
    .cs-header { padding: 24px 34px !important; }
    .cs-header-logo { width: 64px !important; height: 64px !important; font-size: 34px !important; }
    .cs-header-title { font-size: 28px !important; }
    .cs-header-sub { font-size: 13px !important; }
    .cs-section-title { font-size: 38px !important; }
    .cs-section-desc { font-size: 17px !important; }
    .cs-metric-value { font-size: 29px !important; }
    .cs-threat-card-heading { font-size: 20px !important; }
    .cs-threat-card-text { font-size: 16px !important; }
}

/* Respect reduced-motion settings. */
@media (prefers-reduced-motion: reduce) {
    .cs-scan-line::after { animation: none !important; }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def render_metric(label, value, sub=""):
    return f"""
    <div class="cs-metric">
        <div class="cs-metric-label">{label}</div>
        <div class="cs-metric-value">{value}</div>
        <div class="cs-metric-sub">{sub}</div>
    </div>
    """


def render_probability(label, probability, top=False):
    percentage = round(float(probability) * 100, 1)

    css_class = "top" if top else ""

    return f"""
    <div class="cs-prob-row">
        <span class="cs-prob-label">{label}</span>

        <div class="cs-prob-track">
            <div class="cs-prob-fill {css_class}"
                 style="width:{percentage}%">
            </div>
        </div>

        <span class="cs-prob-pct">{percentage}%</span>
    </div>
    """


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        st.markdown("### 🧠 MODEL VERSION")

        st.html(textwrap.dedent("""
            <div class="cs-sidebar-stat">
                <span class="cs-sidebar-stat-label">Model</span>
                <span class="cs-sidebar-stat-value">Hybrid</span>
            </div>

            <div class="cs-sidebar-stat">
                <span class="cs-sidebar-stat-label">Architecture</span>
                <span class="cs-sidebar-stat-value">Feature Fusion</span>
            </div>

            <div class="cs-sidebar-stat">
                <span class="cs-sidebar-stat-label">Classifier</span>
                <span class="cs-sidebar-stat-value">Logistic Regression</span>
            </div>

            <div class="cs-sidebar-stat">
                <span class="cs-sidebar-stat-label">Embedding Size</span>
                <span class="cs-sidebar-stat-value">384</span>
            </div>
        """))

        st.markdown("### 📊 MODEL STATISTICS")

        stats = [
            ("TF-IDF Features", "10,000 max"),
            ("MiniLM Embeddings", "384 dimensions"),
            ("Handcrafted Features", "5 indicators"),
            ("Output Categories", "7"),
        ]

        for label, value in stats:

            st.html(textwrap.dedent(f"""
                <div class="cs-sidebar-stat">
                    <span class="cs-sidebar-stat-label">{label}</span>
                    <span class="cs-sidebar-stat-value">{value}</span>
                </div>
            """))

        st.markdown("### 🎯 ATTACK CATEGORIES")

        for category, info in CATEGORY_INFO.items():

            color = CAT_COLORS[category]
            name = category.replace("_", " ").title()

            st.html(textwrap.dedent(f"""
                <div class="cs-cat-pill">
                    <div class="cs-cat-dot"
                         style="background:{color};">
                    </div>
                    {info['emoji']} {name}
                </div>
            """))

        st.markdown("### 📝 QUICK EXAMPLES")

        selected_example = st.selectbox(
            "Load example:",
            list(EXAMPLES.keys()),
            label_visibility="collapsed"
        )

    return selected_example


# ============================================================
# HEADER
# ============================================================

def render_header():

    st.html("""
    <div class="cs-header">

        <div class="cs-header-brand">

            <div class="cs-header-logo">🛡️</div>

            <div>
                <div class="cs-header-title">CyberShield</div>
                <div class="cs-header-sub">
                    Adaptive Scam Detection System
                </div>
            </div>

        </div>

        <div class="cs-header-badges">

            <span class="cs-header-badge live">
                System Active
            </span>

            <span class="cs-header-badge">
                7 Categories
            </span>

            <span class="cs-header-badge">
                Hybrid Detection
            </span>

            <span class="cs-header-badge">
                MiniLM + Logistic Regression
            </span>

        </div>

    </div>
    """)


# ============================================================
# MODEL INFORMATION CARDS
# ============================================================

def render_model_information():
    col1, col2 = st.columns(2)

    with col1:
        st.html("""
        <div class="cs-how-card">
            <div class="cs-layer-badge">HYBRID MODEL</div>
            <div class="cs-layer-title">Multi-Feature Classification</div>
            <div class="cs-layer-desc">
                CyberShield combines TF-IDF lexical features, five handcrafted
                security indicators, and 384-dimensional MiniLM semantic
                embeddings. Logistic Regression classifies the fused feature
                representation into one of seven categories.
            </div>
            <div class="cs-layer-stat">
                <span class="cs-layer-stat-num">3</span>
                <span class="cs-layer-stat-label">complementary feature sources</span>
            </div>
        </div>
        """)

    with col2:
        st.html("""
        <div class="cs-how-card">
            <div class="cs-layer-badge red">MODEL STATUS</div>
            <div class="cs-layer-title">Baseline Hybrid Model Loaded</div>
            <div class="cs-layer-desc">
                This dashboard currently loads the trained baseline hybrid
                artifact. Offline drift-adaptation experiments evaluate
                retraining with a small set of new-style messages; the
                adaptation experiment is separate from this loaded artifact.
            </div>
            <div class="cs-layer-stat">
                <span class="cs-layer-stat-num">7</span>
                <span class="cs-layer-stat-label">message classification categories</span>
            </div>
        </div>
        """)


# ============================================================
# PREDICTION RESULTS
# ============================================================

def render_results(result):
    """Render the single prediction produced by the trained hybrid classifier."""
    category = result["category"]
    confidence = max(0.0, min(1.0, float(result["confidence"])))
    probabilities = result.get("probabilities", {}) or {}
    info = CATEGORY_INFO.get(category, CATEGORY_INFO["phishing"])
    title = category.replace("_", " ").title()
    emoji = info["emoji"]
    tone = info["tone"]

    # Severity is a user-facing guide, not a separately predicted model output.
    if category == "safe":
        severity, severity_class = "NO THREAT INDICATOR", "safe"
        why_text = (
            "The hybrid classifier did not assign this message to a threat category. "
            "This automated assessment is not a guarantee that the message is safe."
        )
    elif category == "urgency_manipulation":
        severity, severity_class = "ELEVATED CAUTION", "medium"
        why_text = (
            "The message was classified as urgency manipulation. Pressure to act "
            "immediately is a common social-engineering tactic; pause and verify "
            "through an independent channel."
        )
    else:
        severity, severity_class = "HIGH CAUTION", "high"
        why_text = (
            f"The hybrid classifier assigned the category {title.lower()}. "
            f"{info['desc']} Treat unexpected requests, links, downloads, and demands "
            "for personal or financial information with caution."
        )

    st.markdown('<div class="cs-result-kicker">Hybrid analysis outcome</div>', unsafe_allow_html=True)
    st.html(textwrap.dedent(f"""
        <div class="cs-verdict {tone}">
            <div class="cs-verdict-icon">{emoji}</div>
            <div>
                <div class="cs-verdict-label">
                    {"No Threat Indicator Detected" if category == "safe" else "Potential Attack Detected"}
                </div>
                <div class="cs-verdict-title">{title}</div>
                <div class="cs-verdict-desc">{info["desc"]}</div>
                <div class="cs-verdict-advice">
                    {"✅" if category == "safe" else "⚠️"} {info["advice"]}
                </div>
            </div>
        </div>
        <div class="cs-severity {severity_class}">● {severity}</div>
        <div class="cs-explain-box">
            <div class="cs-explain-title">Why this result?</div>
            <div class="cs-explain-text">{why_text}</div>
        </div>
    """))

    # Risk tier is determined by the ML category, not the rule-engine score.
    details = THREAT_DETAILS.get(category, THREAT_DETAILS["safe"])

    if category == "safe":
        risk_label = "LOW RISK"
        risk_color = "#52b788"
        risk_description = "No strong threat indicators identified by the classifier."
    elif category in ("credential_theft", "financial_scam", "malware_suspicious_link"):
        risk_label = "HIGH RISK"
        risk_color = "#ff647c"
        risk_description = "The predicted category represents a potentially serious security threat."
    else:
        risk_label = "POTENTIAL RISK"
        risk_color = "#f5b942"
        risk_description = "Suspicious behaviour was identified. Verify before taking action."

    st.html(textwrap.dedent(f"""
        <div style="
            display:flex; align-items:center; gap:14px; flex-wrap:wrap;
            padding:14px 18px; margin:14px 0;
            background:rgba(24,25,62,.72);
            border:1px solid {risk_color}66; border-radius:12px;">
            <div style="
                color:{risk_color}; font-size:14px; font-weight:900;
                letter-spacing:.08em; padding:8px 13px;
                border:1px solid {risk_color}88; border-radius:8px;
                background:{risk_color}18;">
                ● {risk_label}
            </div>
            <div style="color:#d0d4ef; font-size:14px; line-height:1.5;">
                {risk_description}
            </div>
        </div>

        <div class="cs-threat-card">
            <div class="cs-threat-card-heading">
                <span class="cs-threat-card-icon">{emoji}</span>
                <span>Threat Intelligence &amp; Explanation</span>
            </div>
            <div class="cs-threat-card-text" style="margin-bottom:18px;">
                {info["what_is"]}
            </div>

            <div style="display:grid; grid-template-columns:1fr; gap:15px;">
                <div>
                    <div style="color:#b7a8ff;font-weight:800;margin-bottom:5px;">
                        HOW DOES IT WORK?
                    </div>
                    <div class="cs-threat-card-text">{details["how"]}</div>
                </div>
                <div>
                    <div style="color:#b7a8ff;font-weight:800;margin-bottom:5px;">
                        WARNING SIGNS
                    </div>
                    <div class="cs-threat-card-text">{details["signs"]}</div>
                </div>
                <div>
                    <div style="color:#b7a8ff;font-weight:800;margin-bottom:5px;">
                        POSSIBLE IMPACT
                    </div>
                    <div class="cs-threat-card-text">{details["impact"]}</div>
                </div>
                <div style="
                    padding:13px 15px; border-radius:10px;
                    background:rgba(82,183,136,.09);
                    border:1px solid rgba(82,183,136,.25);">
                    <div style="color:#78dfad;font-weight:800;margin-bottom:5px;">
                        RECOMMENDED ACTION
                    </div>
                    <div class="cs-threat-card-text">{details["action"]}</div>
                </div>
            </div>
        </div>
        <div style="color:#aab2d0;font-size:12px;margin:0 0 18px;line-height:1.5;">
            Risk tier is a category-based guidance indicator, not a calibrated
            probability or guarantee. A low-risk result does not guarantee safety.
        </div>
    """))

    confidence_percent = confidence * 100
    st.html(textwrap.dedent(f"""
        <div class="cs-metrics-row">
            {render_metric("Hybrid Prediction", title, "Single fused classifier output")}
            {render_metric("Predicted-Class Probability", f"{confidence_percent:.1f}%", "Logistic Regression output; not calibrated")}
            {render_metric("Class ID", str(result.get("class_id", CATEGORY_INFO[category]["id"])), "Seven-class label mapping")}
        </div>
        <div class="cs-confidence-wrap">
            <div class="cs-confidence-head">
                <span>Predicted-class probability (not calibrated confidence)</span>
                <strong>{confidence_percent:.1f}%</strong>
            </div>
            <div class="cs-confidence-track">
                <div class="cs-confidence-fill" style="width:{confidence_percent:.1f}%"></div>
            </div>
        </div>
    """))

    with st.expander("View hybrid model class probabilities", expanded=True):
        st.html(textwrap.dedent(f"""
            <div class="cs-ml-prediction">
                <span class="cs-ml-pred-emoji">{emoji}</span>
                <div>
                    <div class="cs-ml-pred-label">Hybrid classifier prediction</div>
                    <div class="cs-ml-pred-value">{title}</div>
                    <div class="cs-ml-pred-conf">Predicted-class probability: {confidence_percent:.1f}%</div>
                </div>
            </div>
        """))
        probability_html = "".join(
            render_probability(
                cat.replace("_", " ").title(),
                probabilities.get(cat, 0.0),
                cat == category
            )
            for cat in CATEGORY_INFO
        )
        st.html(probability_html)
        st.caption(
            "Probabilities are the classifier's outputs and are not guaranteed to be "
            "calibrated. A low or close score should be treated with caution."
        )


def render_rule_analysis(rule_analysis):
    """Display supplementary rule-engine findings without changing ML output."""

    st.markdown("---")
    st.subheader("🔎 Experimental Rule-Based Analysis")
    st.caption(
        "Supplementary heuristic analysis. These findings do not modify "
        "the hybrid classifier's prediction or probability."
    )

    if not rule_analysis:
        st.info("No supplementary rule analysis is available.")
        return

    risk_level = rule_analysis.get("risk_level", "LOW")
    threat_score = rule_analysis.get("threat_score", 0)

    risk_colors = {
        "LOW": "🟢",
        "MEDIUM": "🟡",
        "HIGH": "🟠",
        "CRITICAL": "🔴"
    }

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Rule-based risk indicator",
            f"{risk_colors.get(risk_level, '⚪')} {risk_level}"
        )
    with col2:
        st.metric("Heuristic threat score", f"{threat_score}/100")

    st.caption(
        "The heuristic score is rule-engine output, not a probability "
        "or calibrated measure of attack likelihood."
    )

    detected = rule_analysis.get("detected_categories", [])
    if detected:
        st.markdown("**Detected attack categories**")
        st.write(", ".join(
            category.replace("_", " ").title()
            for category in detected
        ))
    else:
        st.info(
            "No attack-category rules were triggered. This does not "
            "guarantee that the message is safe."
        )

    scores = rule_analysis.get("category_scores", {})
    if scores:
        with st.expander("View rule category scores"):
            for category, score in scores.items():
                st.write(
                    f"**{category.replace('_', ' ').title()}** — {score}/100"
                )

    triggered = rule_analysis.get("triggered_rules", [])
    st.markdown(f"**Triggered rules ({len(triggered)})**")

    if triggered:
        for index, rule in enumerate(triggered, start=1):
            rule_name = rule.get("rule_name", "Unnamed rule")
            with st.expander(f"{index}. {rule_name.replace('_', ' ').title()}"):
                st.write("**Category:**", rule.get("category", "Unknown"))
                st.write("**Severity:**", rule.get("severity", "Unknown"))
                st.write("**Rule score:**", rule.get("score", 0))
                st.write("**Explanation:**", rule.get("explanation", "Not provided"))
                st.write("**Matched evidence:**", rule.get("evidence", "Not provided"))
    else:
        st.write("No individual rule patterns were triggered.")

    disagreements = rule_analysis.get("disagreements", [])
    if disagreements:
        st.warning(
            "The rule engine identified additional categories that differ "
            "from the hybrid model prediction: "
            + ", ".join(disagreements)
        )
    else:
        st.success(
            "No disagreement was reported between the rule findings "
            "and the hybrid prediction."
        )

    st.caption(rule_analysis.get("summary", ""))


# ============================================================
# APPLICATION
# ============================================================

@st.cache_resource
def load_predictor():
    return HybridPredictor()


def clear_message():
    # Callback runs before Streamlit recreates the text_area widget.
    st.session_state["message_input"] = ""
    st.session_state["last_result"] = None
    st.session_state["last_rule_analysis"] = None


def main():
    predictor = load_predictor()

    selected_example = render_sidebar()
    render_header()

    st.html(textwrap.dedent("""
        <div style="margin: 8px 0 22px 0;">
            <div class="cs-section-label">MESSAGE ANALYSIS</div>
            <div class="cs-section-title">Detect suspicious messages</div>
            <div class="cs-section-desc">
                Paste an email, SMS, or chat message. CyberShield combines lexical,
                handcrafted security, and MiniLM semantic features, then classifies
                the fused representation into one of seven categories.
            </div>
        </div>
    """))

    if "last_selected_example" not in st.session_state:
        st.session_state["last_selected_example"] = "-- Select an example --"

    if selected_example != st.session_state["last_selected_example"]:
        if selected_example != "-- Select an example --":
            st.session_state["message_input"] = EXAMPLES[selected_example]
        st.session_state["last_selected_example"] = selected_example

    user_input = st.text_area(
        "Enter message to analyse",
        key="message_input",
        height=170,
        placeholder="Paste the suspicious email, SMS, or chat message here..."
    )

    button_col1, button_col2 = st.columns([3, 1], gap="small")
    with button_col1:
        analyze = st.button(
            "🛡️  Analyse Message",
            type="primary",
            use_container_width=True
        )
    with button_col2:
        st.button(
            "✖  Clear",
            on_click=clear_message,
            use_container_width=True
        )
        if st.session_state.get("last_result") is not None:
            if st.button("Clear results", use_container_width=True):
                st.session_state["last_result"] = None
                st.session_state["last_rule_analysis"] = None
                st.rerun()

    if analyze:
        cleaned_input = user_input.strip()
        if not cleaned_input:
            st.warning("Please enter a message before clicking Analyse.")
            st.session_state["last_result"] = None
            st.session_state["last_rule_analysis"] = None
        elif len(cleaned_input) > 20000:
            st.warning("Please keep the message under 20,000 characters.")
            st.session_state["last_result"] = None
            st.session_state["last_rule_analysis"] = None
        else:
            try:
                with st.spinner("Analysing message with the hybrid feature-fusion model..."):
                    st.markdown(
                        '<div class="cs-scan-line"></div>',
                        unsafe_allow_html=True
                    )
                    combined_result = predict_with_rules(cleaned_input, predictor)
                    result = combined_result["ml_prediction"]
                    rule_analysis = combined_result["rule_analysis"]
                    rule_analysis["disagreements"] = combined_result["disagreements"]

                st.session_state["last_result"] = result
                st.session_state["last_rule_analysis"] = rule_analysis
            except Exception:
                st.error("The prediction could not be completed. Check the terminal for the technical error.")
                st.session_state["last_result"] = None
                st.session_state["last_rule_analysis"] = None

    result_to_show = st.session_state.get("last_result")
    rule_analysis_to_show = st.session_state.get("last_rule_analysis")

    if result_to_show is not None:
        st.markdown("---")
        render_results(result_to_show)
        render_rule_analysis(rule_analysis_to_show)

    st.markdown("---")
    render_model_information()

    st.html("""
        <div class="cs-footer">
            CyberShield · Adaptive Detection of Evolving Language-Based Cyber Attacks
            <br>
            TF-IDF + MiniLM embeddings + handcrafted security features · Logistic Regression
            <br>
            Automated predictions can be wrong. Verify suspicious messages independently.
        </div>
    """)



if __name__ == "__main__":
    main()
