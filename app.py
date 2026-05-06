import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import joblib
import numpy as np

model = joblib.load('models/fraud_model.pkl')

st.set_page_config(page_title="Behavioral Fraud Detector", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
    .title { text-align: center; font-size: 38px; font-weight: 800;
             background: linear-gradient(90deg, #00c6ff, #0072ff);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .subtitle { text-align: center; color: #888; font-size: 15px; margin-bottom: 30px; }
    .metric-box { background: #1c1f2e; border-radius: 12px; padding: 16px;
                  text-align: center; border: 1px solid #2e3250; }
    .metric-label { color: #888; font-size: 12px; margin-bottom: 4px; }
    .metric-value { color: #ffffff; font-size: 24px; font-weight: 700; }
    .result-high { background: #1a0a0a; border: 1px solid #ff4b4b;
                   border-radius: 16px; padding: 24px; }
    .result-mid  { background: #1a1200; border: 1px solid #ffa500;
                   border-radius: 16px; padding: 24px; }
    .result-low  { background: #0a1a0e; border: 1px solid #00c852;
                   border-radius: 16px; padding: 24px; }
    .score { font-size: 52px; font-weight: 900; line-height: 1; }
    .action-box { border-radius: 12px; padding: 16px 20px; margin-top: 16px; }
    .action-title { font-size: 13px; font-weight: 700; margin-bottom: 10px;
                    text-transform: uppercase; letter-spacing: 0.05em; }
    .action-item { font-size: 13px; padding: 6px 0;
                   border-bottom: 1px solid rgba(255,255,255,0.06);
                   display: flex; align-items: center; gap: 8px; }
    .action-item:last-child { border-bottom: none; }
    .stButton>button { width: 100%;
                       background: linear-gradient(90deg, #00c6ff, #0072ff);
                       color: white; font-size: 17px; font-weight: 700;
                       border: none; border-radius: 10px; padding: 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🛡️ Behavioral Fraud Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detecting fraud through behavioral intelligence', unsafe_allow_html=True)

st.divider()
st.markdown("### 📝 Enter Transaction Details")

col1, col2, col3, col4 = st.columns(4)

with col1:
    amount   = st.number_input("💰 Amount (₹)", 0, 100000, 500)
    is_round = 1 if (amount % 1 == 0) else 0

with col2:
    hour = st.slider("🕐 Hour", 0, 23, 14)
    day  = st.slider("📅 Day (0=Mon)", 0, 6, 2)

with col3:
    zscore   = st.slider("📊 Z-score", -3.0, 6.0, 0.5)
    velocity = st.number_input("⚡ Past Transactions", 0, 500, 10)

with col4:
    user_mean  = st.number_input("📈 User Avg (₹)", 0, 50000, 400)
    user_count = st.number_input("🔢 Total User Txn", 1, 1000, 20)
    user_max   = st.number_input("🔝 User Max (₹)", 0, 500000, 1000)

st.divider()

is_night      = 1 if (hour >= 23 or hour <= 5) else 0
is_weekend    = 1 if day >= 5 else 0
high_velocity = 1 if velocity > 5 else 0
amount_ratio  = amount / (user_mean + 1e-6)
is_max_amount = 1 if amount == user_max else 0

if st.button("🔍 Analyze Transaction"):

    features = np.array([[
    amount, zscore, amount_ratio,
    hour, day, velocity,
    user_mean, user_count, user_max,
    is_night, is_weekend, is_round,
    high_velocity, is_max_amount,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0
]])

    prob    = model.predict_proba(features)[0][1]
    percent = round(prob * 100)

    st.divider()

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 🎯 Fraud Score")

        if prob > 0.7:
            st.markdown(f"""
            <div class="result-high">
                <div class="score" style="color:#ff4b4b;">{percent}%</div>
                <div style="color:#ff8080;font-size:18px;font-weight:700;margin-top:4px;">High Fraud Risk</div>
                <div style="color:#aaa;font-size:13px;margin-top:4px;">Confidence: {round(prob*100)}% probability of fraud</div>
                <div class="action-box" style="background:#2a0a0a;border:1px solid #ff4b4b44;">
                    <div class="action-title" style="color:#ff6b6b;">Recommended Actions</div>
                    <div class="action-item" style="color:#ffaaaa;">🚫 Block transaction immediately</div>
                    <div class="action-item" style="color:#ffaaaa;">🔒 Freeze card temporarily</div>
                    <div class="action-item" style="color:#ffaaaa;">📱 Send SMS fraud alert to user</div>
                    <div class="action-item" style="color:#ffaaaa;">👤 Escalate to fraud review team</div>
                    <div class="action-item" style="color:#ffaaaa;">🪪 Request identity verification</div>
                    <div class="action-item" style="color:#ffaaaa;">📋 Log incident for audit trail</div>
                </div>
            </div>""", unsafe_allow_html=True)

        elif prob > 0.4:
            st.markdown(f"""
            <div class="result-mid">
                <div class="score" style="color:#ffa500;">{percent}%</div>
                <div style="color:#ffcc66;font-size:18px;font-weight:700;margin-top:4px;">Medium Fraud Risk</div>
                <div style="color:#aaa;font-size:13px;margin-top:4px;">Confidence: {round(prob*100)}% probability of fraud</div>
                <div class="action-box" style="background:#1a1200;border:1px solid #ffa50044;">
                    <div class="action-title" style="color:#ffc04d;">Recommended Actions</div>
                    <div class="action-item" style="color:#ffe0a0;">⏸️ Hold transaction for 10 minutes</div>
                    <div class="action-item" style="color:#ffe0a0;">📲 Send OTP to registered mobile</div>
                    <div class="action-item" style="color:#ffe0a0;">📍 Ask user to confirm location</div>
                    <div class="action-item" style="color:#ffe0a0;">👁️ Monitor next 3 transactions</div>
                    <div class="action-item" style="color:#ffe0a0;">📋 Flag for soft review</div>
                </div>
            </div>""", unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-low">
                <div class="score" style="color:#00c852;">{percent}%</div>
                <div style="color:#66ff99;font-size:18px;font-weight:700;margin-top:4px;">Low Fraud Risk</div>
                <div style="color:#aaa;font-size:13px;margin-top:4px;">Confidence: {round((1-prob)*100)}% probability of legitimate</div>
                <div class="action-box" style="background:#0a1a0e;border:1px solid #00c85244;">
                    <div class="action-title" style="color:#00c852;">Recommended Actions</div>
                    <div class="action-item" style="color:#99ffbb;">✅ Approve transaction</div>
                    <div class="action-item" style="color:#99ffbb;">📋 Log for audit trail</div>
                    <div class="action-item" style="color:#99ffbb;">🔄 Update user behavior profile</div>
                    <div class="action-item" style="color:#99ffbb;">📊 Add to model training data</div>
                </div>
            </div>""", unsafe_allow_html=True)

    with right:
        st.markdown("### 🔎 Behavioral Signals")

        signals = [
            ("Z-score",           f"{zscore}",                    zscore > 2),
            ("Amount ratio",      f"{round(amount_ratio,2)}x",    amount_ratio > 3),
            ("Night transaction", "Yes" if is_night else "No",    is_night == 1),
            ("High velocity",     "Yes" if high_velocity else "No", high_velocity == 1),
            ("Weekend",           "Yes" if is_weekend else "No",  is_weekend == 1),
            ("Round amount",      "Yes" if is_round else "No",    is_round == 1),
            ("Largest ever",      "Yes" if is_max_amount else "No", is_max_amount == 1),
            ("Hour",              f"{hour}:00",                   is_night == 1),
        ]

        for label, value, is_suspicious in signals:
            color  = "#ff6b6b" if is_suspicious else "#66ff99"
            dot    = "🔴" if is_suspicious else "🟢"
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:10px 14px;margin-bottom:6px;border-radius:8px;
                        background:#1c1f2e;border:1px solid #2e3250;">
                <span style="color:#aaa;font-size:13px;">{dot} {label}</span>
                <span style="color:{color};font-size:14px;font-weight:700;">{value}</span>
            </div>""", unsafe_allow_html=True)

st.divider()
st.markdown('<p style="text-align:center;color:#555;font-size:12px;">FraudBehavior AI • XGBoost + SHAP • IEEE-CIS Fraud Dataset </p>', unsafe_allow_html=True)