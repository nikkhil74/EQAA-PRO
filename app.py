"""
EQAA Pro -- Streamlit Dashboard
=================================
Production-grade AI-powered quantitative trading assistant.
All 17 innovation feature tabs fully wired up.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from database.db import init_db, SessionLocal
from database.models import Alert
from data.fetcher import fetch_stock_data, get_stock_info, fetch_multiple_stocks, PERIOD_MAP
from features.indicators import compute_all_indicators, get_feature_columns
from models.rf_model import train_random_forest, predict_rf
from models.xgb_model import train_xgboost, predict_xgb, is_available as xgb_ok
from models.ensemble import ensemble_predict
from analysis.explain import generate_explanation, compute_shap_values, _SHAP_AVAILABLE
from analysis.risk import classify_risk, calculate_levels, aggregate_portfolio_risk
from analysis.backtest import backtest_model
from analysis.sentiment import get_sentiment_for_stock
from analysis.portfolio import optimize_portfolio, compute_efficient_frontier
from innovation.whatif import simulate_price_scenario, simulate_portfolio_scenarios, SCENARIOS
from innovation.personalize import load_profile, save_profile, adapt_prediction, get_thresholds, record_analysis
from innovation.whynot import generate_why_whynot
from innovation.scenarios import simulate_regimes, synthetic_scenario
from innovation.strategy import build_strategy, STRATEGY_TEMPLATES
from innovation.confidence import breakdown_confidence
from innovation.failures import analyse_failures
from innovation.learning import (INDICATOR_LESSONS, CONCEPT_LESSONS,
                                  get_all_indicator_names, get_all_concept_names)

init_db()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="EQAA Pro", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.main-hdr{font-size:2.6rem;font-weight:800;background:linear-gradient(135deg,#1f77b4 0%,#7c3aed 50%,#06b6d4 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-align:center;margin-bottom:.2rem;letter-spacing:-1px}
.sub-hdr{text-align:center;color:#94a3b8;font-size:.95rem;margin-bottom:1.5rem;font-weight:500}

.sig-buy{background:linear-gradient(135deg,#059669,#10b981);padding:1.4rem;border-radius:16px;color:#fff;text-align:center;font-size:1.5rem;font-weight:800;border:1px solid rgba(16,185,129,.3);box-shadow:0 0 30px rgba(16,185,129,.2)}
.sig-sell{background:linear-gradient(135deg,#dc2626,#ef4444);padding:1.4rem;border-radius:16px;color:#fff;text-align:center;font-size:1.5rem;font-weight:800;border:1px solid rgba(239,68,68,.3);box-shadow:0 0 30px rgba(239,68,68,.2)}
.sig-hold{background:linear-gradient(135deg,#d97706,#f59e0b);padding:1.4rem;border-radius:16px;color:#fff;text-align:center;font-size:1.5rem;font-weight:800;border:1px solid rgba(245,158,11,.3);box-shadow:0 0 30px rgba(245,158,11,.2)}

.why-buy-card{background:linear-gradient(135deg,rgba(5,150,105,.15),rgba(16,185,129,.08));border-left:4px solid #10b981;border-radius:12px;padding:1rem 1.2rem;margin:.5rem 0}
.why-sell-card{background:linear-gradient(135deg,rgba(220,38,38,.15),rgba(239,68,68,.08));border-left:4px solid #ef4444;border-radius:12px;padding:1rem 1.2rem;margin:.5rem 0}
.why-hold-card{background:linear-gradient(135deg,rgba(217,119,6,.15),rgba(245,158,11,.08));border-left:4px solid #f59e0b;border-radius:12px;padding:1rem 1.2rem;margin:.5rem 0}
.why-neutral-card{background:rgba(100,116,139,.1);border-left:4px solid #64748b;border-radius:12px;padding:1rem 1.2rem;margin:.5rem 0}

.learn-card{background:linear-gradient(135deg,rgba(124,58,237,.12),rgba(79,70,229,.06));border:1px solid rgba(124,58,237,.2);border-radius:16px;padding:1.4rem;margin:.8rem 0}
.concept-card{background:linear-gradient(135deg,rgba(6,182,212,.12),rgba(14,165,233,.06));border:1px solid rgba(6,182,212,.2);border-radius:16px;padding:1.4rem;margin:.8rem 0}

.strategy-card{background:linear-gradient(135deg,rgba(251,191,36,.1),rgba(245,158,11,.05));border:1px solid rgba(251,191,36,.2);border-radius:16px;padding:1.4rem;margin:.8rem 0}
.rule-item{background:rgba(255,255,255,.04);border-radius:8px;padding:.5rem .8rem;margin:.3rem 0;font-size:.9rem}

.scenario-impact-pos{background:linear-gradient(135deg,rgba(16,185,129,.15),rgba(5,150,105,.08));border:1px solid rgba(16,185,129,.25);border-radius:12px;padding:1rem;text-align:center}
.scenario-impact-neg{background:linear-gradient(135deg,rgba(239,68,68,.15),rgba(220,38,38,.08));border:1px solid rgba(239,68,68,.25);border-radius:12px;padding:1rem;text-align:center}

.failure-warn{background:linear-gradient(135deg,rgba(239,68,68,.15),rgba(220,38,38,.08));border:1px solid rgba(239,68,68,.3);border-radius:12px;padding:1rem;margin:.5rem 0}
.failure-ok{background:linear-gradient(135deg,rgba(16,185,129,.12),rgba(5,150,105,.06));border:1px solid rgba(16,185,129,.2);border-radius:12px;padding:1rem;margin:.5rem 0}

.conf-bar-fill{height:20px;border-radius:10px;transition:width .8s ease}

.persona-card{background:linear-gradient(135deg,rgba(31,119,180,.12),rgba(124,58,237,.08));border:1px solid rgba(124,58,237,.2);border-radius:16px;padding:1.4rem;margin:.8rem 0}

.section-hdr{font-size:1.1rem;font-weight:700;color:#cbd5e1;margin:1.2rem 0 .6rem;letter-spacing:.5px;text-transform:uppercase;border-bottom:1px solid rgba(255,255,255,.07);padding-bottom:.4rem}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="main-hdr">EQAA Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-hdr">Explainable Quant AI Assistant &mdash; Production Edition &nbsp;|&nbsp; v3.0</div>', unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────

POPULAR = {
    "US": ["AAPL","MSFT","GOOGL","AMZN","TSLA","META","NVDA","JPM"],
    "India NSE (.NS)": ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS"],
    "India BSE (.BO)": ["RELIANCE.BO","TCS.BO","INFY.BO"],
}

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    ticker = st.text_input("Stock Ticker", value="AAPL",
                           help="e.g. AAPL, RELIANCE.NS, TCS.BO").upper().strip()
    with st.expander("🌍 Popular Tickers"):
        for mkt, syms in POPULAR.items():
            st.caption(f"**{mkt}:** {', '.join(syms)}")

    period_lbl = st.selectbox("Time Period", list(PERIOD_MAP.keys()), index=3)
    period = PERIOD_MAP[period_lbl]

    st.divider()
    st.markdown("### 📊 Multi-Stock / Portfolio")
    comp_input = st.text_input("Compare With (comma-sep)", "")
    comp_tickers = [t.strip().upper() for t in comp_input.split(",") if t.strip()]
    budget = st.number_input("Investment Budget ($)", value=100_000, step=10_000, min_value=1_000)

    st.divider()
    st.markdown("### 🧠 Deep Learning")
    enable_lstm = st.checkbox("Enable LSTM", value=False, help="Slower but adds neural-net prediction")
    lstm_epochs = st.slider("LSTM Epochs", 10, 100, 30, 10) if enable_lstm else 30

    st.divider()
    st.markdown("### 👤 Your Profile")
    risk_tolerance = st.selectbox("Risk Tolerance", ["conservative", "moderate", "aggressive"], index=1)

    st.divider()
    analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)
    st.caption("EQAA Pro v3.0 | Educational only. Not financial advice.")

# ── Helper: Signal badge ─────────────────────────────────────────────────────

def _sig_badge(sig: str) -> str:
    css = f"sig-{sig.lower()}" if sig in ("BUY","SELL","HOLD") else "sig-hold"
    icons = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}
    icon = icons.get(sig, "⚪")
    return f'<div class="{css}">{icon} {sig}</div>'

# ── Main ─────────────────────────────────────────────────────────────────────

if analyze and ticker:
    # ── Fetch ────────────────────────────────────────────────────────────────
    with st.spinner(f"Fetching {ticker}..."):
        df = fetch_stock_data(ticker, period)
        info = get_stock_info(ticker)

    if df.empty:
        st.error(f"No data for '{ticker}'.")
        base = ticker.split(".")[0]
        if "." in ticker:
            sfx = ticker.split(".")[-1]
            if sfx not in ("NS","BO","L","TO","AX","HK","T","SS","SZ"):
                st.info(f"Did you mean: **{base}.NS** (NSE) | **{base}.BO** (BSE)?")
        else:
            st.info(f"For Indian stocks try: **{base}.NS** or **{base}.BO**")
        st.stop()

    with st.spinner("Computing indicators..."):
        df = compute_all_indicators(df)

    price = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2]) if len(df) > 1 else price
    chg = (price - prev) / prev * 100
    currency = info.get("currency", "USD")
    sym = "$" if currency == "USD" else ("₹" if currency == "INR" else currency + " ")

    # ── Header metrics ──────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stock", info.get("name", ticker))
    c2.metric("Price", f"{sym}{price:,.2f}", f"{chg:+.2f}%")
    c3.metric("Volume", f"{df['Volume'].iloc[-1]:,.0f}")
    c4.metric("High", f"{sym}{df['High'].max():,.2f}")
    c5.metric("Low", f"{sym}{df['Low'].min():,.2f}")
    st.divider()

    # ── Train models ────────────────────────────────────────────────────────
    with st.spinner("Training Random Forest..."):
        rf_m, rf_acc, rf_rpt, rf_imp, *_ = train_random_forest(df)
        rf_pred = predict_rf(rf_m, df)

    with st.spinner("Training XGBoost..."):
        if xgb_ok():
            xgb_m, xgb_acc, xgb_rpt, xgb_imp, *_ = train_xgboost(df)
            xgb_pred = predict_xgb(xgb_m, df)
        else:
            xgb_m, xgb_acc, xgb_rpt, xgb_imp = None, 0, "XGBoost not installed", {}
            xgb_pred = {"signal": "N/A", "confidence": 0, "probabilities": {"BUY": 0, "SELL": 0}}

    lstm_pred = {"signal": "N/A", "confidence": 0, "probabilities": {"BUY": 0, "SELL": 0}}
    lstm_acc = 0
    if enable_lstm:
        with st.spinner("Training LSTM (may take a minute)..."):
            try:
                from models.lstm_model import train_lstm, predict_lstm, is_available as lstm_ok
                if lstm_ok():
                    lstm_m, lstm_acc, _, lstm_sc, lstm_f = train_lstm(df, epochs=lstm_epochs)
                    if lstm_m:
                        lstm_pred = predict_lstm(lstm_m, df, lstm_sc, lstm_f)
            except Exception as e:
                st.warning(f"LSTM failed: {e}")

    # Ensemble
    preds = [rf_pred, xgb_pred]
    wts = [0.5, 0.5]
    if enable_lstm and lstm_pred["signal"] != "N/A":
        preds.append(lstm_pred)
        wts = [0.4, 0.3, 0.3]
    ens = ensemble_predict(preds, wts)

    # Sentiment
    with st.spinner("Analyzing sentiment..."):
        sent_data = get_sentiment_for_stock(ticker)
        sent_overall = sent_data["overall"]
    adj_conf = max(0, min(100, ens["confidence"] + sent_overall["confidence_adj"]))

    # Explanation
    imps = rf_imp or xgb_imp or {}
    expl = generate_explanation(ens["signal"], imps, df) if imps else {
        "summary": "N/A", "factors": [], "all_interpretations": []}

    # Risk
    risk = classify_risk(df)
    levels = calculate_levels(price)

    # Alert
    if ens["confidence"] > 70 and ens["signal"] in ("BUY", "SELL"):
        color = "success" if ens["signal"] == "BUY" else "error"
        getattr(st, color)(f"🚨 STRONG {ens['signal']} SIGNAL for {ticker} — {ens['confidence']}% confidence!")
        try:
            db = SessionLocal()
            db.add(Alert(ticker=ticker, signal=ens["signal"], confidence=ens["confidence"],
                         message=f"Strong {ens['signal']} ({ens['confidence']}%)"))
            db.commit(); db.close()
        except Exception:
            pass

    # ── Personalisation ─────────────────────────────────────────────────────
    profile = load_profile()
    profile["risk_tolerance"] = risk_tolerance
    profile = record_analysis(profile, ticker)
    save_profile(profile)
    adapted = adapt_prediction(ens, profile)

    # ══════════════════════════════ TABS ═════════════════════════════════════
    tabs = st.tabs([
        "📈 Market Overview",
        "🤖 AI Predictions",
        "🔍 Explanation",
        "❓ Why / Why Not",
        "📊 Confidence Breakdown",
        "⚠️ Risk & Levels",
        "📉 Backtesting",
        "📰 Sentiment",
        "🔮 What-If Simulator",
        "🌐 Market Scenarios",
        "🛠️ Strategy Builder",
        "💡 Personalized AI",
        "🚨 Failure Analysis",
        "📚 Learning Mode",
        "🔗 Multi-Stock",
        "💼 Portfolio",
        "📋 Alerts & Export",
    ])

    # ── Tab 0: Market Overview ───────────────────────────────────────────────
    with tabs[0]:
        st.subheader("📈 Price & Technical Indicators")
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                            row_heights=[0.45, 0.2, 0.2, 0.15],
                            subplot_titles=("Price & MAs", "RSI", "MACD", "Volume"))

        fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                      low=df["Low"], close=df["Close"], name="Price"), row=1, col=1)
        for ma, clr in [("MA10","#ff9800"),("MA50","#2196f3"),("MA200","#9c27b0")]:
            if ma in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[ma], name=ma,
                                          line=dict(width=1.5, color=clr)), row=1, col=1)
        if "BB_Upper" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                                      line=dict(width=1, dash="dash", color="rgba(150,150,150,.5)")), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                                      line=dict(width=1, dash="dash", color="rgba(150,150,150,.5)"),
                                      fill="tonexty", fillcolor="rgba(150,150,150,.08)"), row=1, col=1)

        if "RSI" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                      line=dict(color="#e91e63", width=1.5)), row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

        if "MACD" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                                      line=dict(color="#2196f3", width=1.5)), row=3, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                                      line=dict(color="#ff9800", width=1.5)), row=3, col=1)
            colors = ["green" if v >= 0 else "red" for v in df["MACD_Hist"].fillna(0)]
            fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Hist", marker_color=colors), row=3, col=1)

        vc = ["green" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "red" for i in range(len(df))]
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Vol", marker_color=vc, opacity=.7), row=4, col=1)

        fig.update_layout(height=900, xaxis_rangeslider_visible=False, template="plotly_dark",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 1: AI Predictions ─────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("🤖 AI Predictions")
        p1, p2, p3 = st.columns(3)
        for col, name, pred, acc in [(p1,"Random Forest",rf_pred,rf_acc),
                                      (p2,"XGBoost",xgb_pred,xgb_acc),
                                      (p3,"Ensemble",ens,None)]:
            with col:
                st.markdown(_sig_badge(pred["signal"]), unsafe_allow_html=True)
                st.markdown(f"**{name}**", help="Model name")
                st.metric("Confidence", f"{pred['confidence']}%")
                if acc is not None:
                    st.metric("Accuracy", f"{acc*100:.1f}%")

        if enable_lstm and lstm_pred["signal"] != "N/A":
            st.divider()
            st.subheader("LSTM Deep Learning")
            lc1, lc2, lc3 = st.columns(3)
            lc1.markdown(_sig_badge(lstm_pred["signal"]), unsafe_allow_html=True)
            lc2.metric("Confidence", f"{lstm_pred['confidence']}%")
            lc3.metric("Accuracy", f"{lstm_acc*100:.1f}%")

        st.divider()
        st.markdown(f"**Sentiment-adjusted confidence:** {adj_conf:.1f}% (adj {sent_overall['confidence_adj']:+.1f}%)")
        st.progress(adj_conf / 100)

        st.divider()
        st.subheader("Probability Distributions")
        pr1, pr2 = st.columns(2)
        for col, name, pred in [(pr1,"Random Forest",rf_pred),(pr2,"XGBoost",xgb_pred)]:
            with col:
                fg = go.Figure(go.Bar(x=["BUY","SELL"],
                                       y=[pred["probabilities"]["BUY"], pred["probabilities"]["SELL"]],
                                       marker_color=["#10b981","#ef4444"]))
                fg.update_layout(title=name, yaxis_title="%", template="plotly_dark", height=300)
                st.plotly_chart(fg, use_container_width=True)

    # ── Tab 2: Explanation ────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("🔍 AI Explanation")
        st.markdown(expl["summary"])
        st.divider()
        st.subheader("Top Influencing Factors")
        for i, f in enumerate(expl["factors"], 1):
            st.markdown(f"**{i}. {f['feature']}** ({f['importance']}%) — {f['interpretation']}")

        if imps:
            st.divider()
            st.subheader("Feature Importance")
            names = list(imps.keys())
            vals = [float(v) * 100 for v in imps.values()]
            median_val = float(np.median(vals))
            colors_fi = ["#7c3aed" if v > median_val else "#1f77b4" for v in vals]
            fi = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors_fi))
            fi.update_layout(template="plotly_dark", height=450, yaxis=dict(autorange="reversed"),
                             xaxis_title="Importance (%)")
            st.plotly_chart(fi, use_container_width=True)

        if _SHAP_AVAILABLE and rf_m is not None:
            st.divider()
            st.subheader("SHAP Analysis")
            with st.spinner("Computing SHAP values..."):
                sv, X_s = compute_shap_values(rf_m, df)
            if sv is not None:
                try:
                    sv_use = sv[1] if isinstance(sv, list) and len(sv) > 1 else sv
                    if hasattr(sv_use, 'values'):
                        sv_use = sv_use.values
                    sv_arr = np.array(sv_use, dtype=float)
                    if sv_arr.ndim == 1:
                        sv_arr = sv_arr.reshape(1, -1)
                    mean_abs = np.abs(sv_arr).mean(axis=0)
                    # ensure scalars
                    shap_pairs = [(col, float(val)) for col, val in zip(X_s.columns, mean_abs)]
                    shap_pairs.sort(key=lambda x: x[1], reverse=True)
                    sn = [p[0] for p in shap_pairs[:15]]
                    svl = [p[1] for p in shap_pairs[:15]]
                    sf = go.Figure(go.Bar(x=svl, y=sn, orientation="h", marker_color="#7c3aed"))
                    sf.update_layout(title="SHAP Feature Importance (mean |SHAP|)", template="plotly_dark",
                                     height=400, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(sf, use_container_width=True)
                except Exception as shap_err:
                    st.info(f"SHAP visualization skipped: {shap_err}")

        st.divider()
        st.subheader("All Interpretations")
        for item in expl["all_interpretations"]:
            st.markdown(f"- **{item['feature']}** ({item['importance']}%): {item['interpretation']}")

    # ── Tab 3: Why / Why Not ─────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("❓ Why / Why Not Dual Reasoning")
        st.markdown("> The AI gives you **both sides of the trade**: why it recommends this signal *and* why the opposite is unlikely right now.")

        with st.spinner("Generating dual reasoning..."):
            wn = generate_why_whynot(ens["signal"], df)

        # Signal summary
        sw1, sw2, sw3, sw4 = st.columns(4)
        sw1.markdown(_sig_badge(wn["signal"]), unsafe_allow_html=True)
        sw2.metric("🟢 Bullish Signals", wn["bullish_count"])
        sw3.metric("🔴 Bearish Signals", wn["bearish_count"])
        sw4.metric("⚪ Neutral Signals", wn["neutral_count"])

        st.divider()

        col_why, col_whynot = st.columns(2)

        with col_why:
            sig = wn["signal"]
            card_cls = "why-buy-card" if sig == "BUY" else ("why-sell-card" if sig == "SELL" else "why-hold-card")
            icon = "🟢" if sig == "BUY" else ("🔴" if sig == "SELL" else "🟡")
            st.markdown(f"### {icon} Why **{sig}**?")
            st.markdown(f"*These indicators support the {sig} recommendation:*")
            for reason in wn["why_signal"]:
                st.markdown(f'<div class="{card_cls}">✅ {reason}</div>', unsafe_allow_html=True)

        with col_whynot:
            opp = wn["why_not_label"]
            opp_card = "why-sell-card" if opp == "SELL" else ("why-buy-card" if opp == "BUY" else "why-neutral-card")
            opp_icon = "🔴" if opp == "SELL" else ("🟢" if opp == "BUY" else "⚪")
            st.markdown(f"### {opp_icon} Why NOT **{opp}**?")
            st.markdown(f"*These factors argue against {opp} right now:*")
            for reason in wn["why_not_opposite"]:
                st.markdown(f'<div class="{opp_card}">❌ {reason}</div>', unsafe_allow_html=True)

        st.divider()
        # Bullish vs Bearish meters
        total_signals = wn["bullish_count"] + wn["bearish_count"] + wn["neutral_count"] or 1
        bull_pct = wn["bullish_count"] / total_signals * 100
        bear_pct = wn["bearish_count"] / total_signals * 100
        neut_pct = wn["neutral_count"] / total_signals * 100

        st.subheader("Signal Balance Meter")
        fig_wn = go.Figure(go.Bar(
            x=[wn["bullish_count"], wn["bearish_count"], wn["neutral_count"]],
            y=["Bullish", "Bearish", "Neutral"],
            orientation="h",
            marker_color=["#10b981", "#ef4444", "#64748b"],
            text=[f"{v} signals" for v in [wn["bullish_count"], wn["bearish_count"], wn["neutral_count"]]],
            textposition="inside"
        ))
        fig_wn.update_layout(template="plotly_dark", height=200, margin=dict(t=20,b=20))
        st.plotly_chart(fig_wn, use_container_width=True)

    # ── Tab 4: Confidence Breakdown ──────────────────────────────────────────
    with tabs[4]:
        st.subheader("📊 Confidence Breakdown")
        st.markdown("> The overall confidence score is built from multiple factor groups. This view shows *exactly* what drives the model's certainty.")

        cb = breakdown_confidence(adj_conf, imps, sent_overall["confidence_adj"])
        cats = cb["categories"]

        # Radar chart
        cat_names = list(cats.keys())
        cat_scores = [cats[c]["score"] for c in cat_names]

        fig_radar = go.Figure(go.Scatterpolar(
            r=cat_scores,
            theta=cat_names,
            fill="toself",
            fillcolor="rgba(124,58,237,0.2)",
            line=dict(color="#7c3aed", width=2),
            marker=dict(size=8, color="#7c3aed"),
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, max(cat_scores) * 1.2 or 10])),
            template="plotly_dark",
            height=420,
            title="Confidence Factor Radar",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.divider()
        st.subheader("Factor Breakdown Details")

        # Category cards
        cat_icons = {"Trend": "📈", "Momentum": "⚡", "Volume": "📦", "Volatility": "🌊", "Sentiment": "💬"}
        cat_colors = {
            "Trend": "#10b981", "Momentum": "#f59e0b", "Volume": "#06b6d4",
            "Volatility": "#ef4444", "Sentiment": "#a78bfa"
        }

        # rows of 3
        cat_list = list(cats.items())
        for i in range(0, len(cat_list), 3):
            row_cats = cat_list[i:i+3]
            cols = st.columns(len(row_cats))
            for col, (cat_name, cat_data) in zip(cols, row_cats):
                with col:
                    icon = cat_icons.get(cat_name, "📌")
                    color = cat_colors.get(cat_name, "#7c3aed")
                    st.markdown(f"""
                    <div style="background:linear-gradient(135deg,{color}22,{color}08);border:1px solid {color}44;border-radius:14px;padding:1.2rem;margin:.4rem 0">
                        <div style="font-size:1.6rem;margin-bottom:.3rem">{icon}</div>
                        <div style="font-weight:700;font-size:1.1rem;color:{color}">{cat_name}</div>
                        <div style="font-size:2rem;font-weight:800;margin:.3rem 0">{cat_data['score']:.1f}%</div>
                        <div style="font-size:.8rem;color:#94a3b8">{cat_data['pct']:.1f}% of confidence</div>
                    </div>""", unsafe_allow_html=True)
                    if cat_data.get("features"):
                        with st.expander(f"Features ({len(cat_data['features'])})"):
                            for feat in cat_data["features"][:6]:
                                st.markdown(f"• **{feat['feature']}** — {feat['importance']}%")
                    if "direction" in cat_data:
                        st.caption(cat_data["direction"])

        st.divider()
        # Horizontal bar breakdown
        fig_cb = go.Figure(go.Bar(
            x=[cats[c]["score"] for c in cat_names],
            y=cat_names,
            orientation="h",
            marker_color=[cat_colors.get(c, "#7c3aed") for c in cat_names],
            text=[f"{cats[c]['score']:.1f}%" for c in cat_names],
            textposition="inside"
        ))
        fig_cb.update_layout(
            title="Confidence Score by Factor Category",
            template="plotly_dark",
            height=300,
            xaxis_title="Score contribution (%)"
        )
        st.plotly_chart(fig_cb, use_container_width=True)

    # ── Tab 5: Risk & Levels ─────────────────────────────────────────────────
    with tabs[5]:
        st.subheader("⚠️ Risk Analysis")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Risk Level", risk["level"])
        r2.metric("Volatility", f"{risk['volatility']}%")
        r3.metric("Max Drawdown", f"{risk['max_drawdown']}%")
        r4.metric("Sharpe", risk["sharpe"])
        st.info(risk["details"])

        st.divider()
        st.subheader("Stop-Loss & Take-Profit Levels")
        for label, data in levels.items():
            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.write(f"**{label.title()}**")
            lc2.metric("Stop-Loss", f"{sym}{data['stop_loss']:,.2f}", f"-{data['risk_pct']}%")
            lc3.metric("Take-Profit", f"{sym}{data['take_profit']:,.2f}", f"+{data['reward_pct']}%")
            lc4.metric("R:R Ratio", f"1:{data['reward_pct']//data['risk_pct']}")

    # ── Tab 6: Backtesting ───────────────────────────────────────────────────
    with tabs[6]:
        st.subheader("📉 Backtesting Engine")
        with st.spinner("Running backtest..."):
            bt = backtest_model(rf_m, df)
        if bt.get("success"):
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Strategy Return", f"{bt['strategy_return_pct']}%")
            b2.metric("Market Return", f"{bt['market_return_pct']}%")
            b3.metric("Max Drawdown", f"{bt['max_drawdown']}%")
            b4.metric("Sharpe", bt["sharpe"])

            b5, b6, b7, b8 = st.columns(4)
            b5.metric("Accuracy", f"{bt['accuracy']}%")
            b6.metric("Buy Win Rate", f"{bt['buy_win_rate']}%")
            b7.metric("Buy Signals", bt["buy_signals"])
            b8.metric("Sell Signals", bt["sell_signals"])

            st.divider()
            bf = go.Figure()
            bf.add_trace(go.Scatter(x=bt["dates"], y=bt["cum_strategy"], name="AI Strategy",
                                     line=dict(color="#10b981", width=2)))
            bf.add_trace(go.Scatter(x=bt["dates"], y=bt["cum_market"], name="Buy & Hold",
                                     line=dict(color="#1f77b4", width=2, dash="dash")))
            bf.update_layout(title="Cumulative Returns", yaxis_title="Growth", template="plotly_dark", height=450)
            st.plotly_chart(bf, use_container_width=True)

            st.divider()
            fc1, fc2 = st.columns(2)
            fc1.metric("Initial Capital", f"${bt['initial_capital']:,.0f}")
            fc1.metric("Final (Strategy)", f"${bt['final_strategy']:,.2f}")
            fc2.metric("Final (Market)", f"${bt['final_market']:,.2f}")
        else:
            st.warning(bt.get("message", "Backtest unavailable."))

    # ── Tab 7: Sentiment ──────────────────────────────────────────────────────
    with tabs[7]:
        st.subheader("📰 News Sentiment Analysis")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Sentiment", sent_overall["label"])
        s2.metric("Score", sent_overall["score"])
        s3.metric("Positive", sent_overall["pos"])
        s4.metric("Negative", sent_overall["neg"])

        st.divider()
        for a in sent_data["articles"]:
            st.markdown(f"**[{a['date']}]** {a['headline']} | *{a['source']}* | "
                        f"<span style='color:{a['color']}'>{a['sentiment']} ({a['compound']})</span>",
                        unsafe_allow_html=True)

        st.divider()
        sp = go.Figure(go.Pie(labels=["Positive","Negative","Neutral"],
                               values=[sent_overall["pos"], sent_overall["neg"], sent_overall["neu"]],
                               marker_colors=["#10b981","#ef4444","#64748b"], hole=.4))
        sp.update_layout(title="Sentiment Distribution", template="plotly_dark", height=350)
        st.plotly_chart(sp, use_container_width=True)

    # ── Tab 8: What-If Simulator ─────────────────────────────────────────────
    with tabs[8]:
        st.subheader("🔮 What-If Simulation Engine")
        st.markdown("> Simulate hypothetical price moves and instantly see the impact on your position, risk level, and recommended actions.")

        wi1, wi2 = st.columns([1, 1])
        with wi1:
            st.markdown('<div class="section-hdr">Scenario Settings</div>', unsafe_allow_html=True)
            scen_name = st.selectbox("📌 Preset Scenario", list(SCENARIOS.keys()), key="wi_scen")
            scen_def = SCENARIOS[scen_name]
            if scen_name == "Custom":
                wi_pct = st.slider("Price Change (%)", -50, 100, 0, 1, key="wi_pct")
                wi_vol_mult = st.slider("Volatility Multiplier", 0.5, 5.0, 1.0, 0.1, key="wi_vol")
            else:
                wi_pct = scen_def["price_change_pct"]
                wi_vol_mult = scen_def["vol_multiplier"]
                st.info(f"Price: **{wi_pct:+.0f}%** | Vol multiplier: **{wi_vol_mult}x**")

            wi_portfolio = st.number_input("Portfolio Value ($)", value=budget, step=10_000, key="wi_port")
            wi_alloc = st.slider("Allocation to this stock (%)", 5, 100, 20, 5, key="wi_alloc")

        with wi2:
            st.markdown('<div class="section-hdr">Simulation Result</div>', unsafe_allow_html=True)
            wi_result = simulate_price_scenario(
                current_price=price,
                price_change_pct=wi_pct,
                current_volatility=risk["volatility"],
                vol_multiplier=wi_vol_mult,
                risk_level=risk["level"],
                signal=ens["signal"],
                confidence=adj_conf,
                portfolio_value=wi_portfolio,
                allocation_pct=wi_alloc,
            )
            impact_cls = "scenario-impact-pos" if wi_result["portfolio_pct_impact"] >= 0 else "scenario-impact-neg"
            impact_icon = "📈" if wi_result["portfolio_pct_impact"] >= 0 else "📉"
            st.markdown(f"""
            <div class="{impact_cls}">
                <div style="font-size:2.5rem;font-weight:800">{impact_icon} {wi_result['portfolio_pct_impact']:+.2f}%</div>
                <div style="font-size:.9rem;opacity:.8">Portfolio Impact</div>
            </div>""", unsafe_allow_html=True)
            st.metric("New Price", f"{sym}{wi_result['new_price']:,.2f}",
                      f"{wi_pct:+.1f}%")
            st.metric("$ Impact", f"${wi_result['portfolio_dollar_impact']:+,.2f}")
            st.metric("New Risk Level", wi_result["new_risk"])
            st.metric("New Volatility", f"{wi_result['new_volatility']:.1f}%",
                      f"{wi_result['new_volatility'] - risk['volatility']:+.1f}%")

        st.divider()
        st.markdown("### 🎯 Suggested Actions")
        for action in wi_result["actions"]:
            st.markdown(f"➤ {action}")

        # ── Price path visualization ──
        st.divider()
        st.markdown("### 📊 All Preset Scenarios at a Glance")
        scenario_results = []
        for s_name, s_def in SCENARIOS.items():
            if s_name == "Custom":
                continue
            r = simulate_price_scenario(
                current_price=price,
                price_change_pct=s_def["price_change_pct"],
                current_volatility=risk["volatility"],
                vol_multiplier=s_def["vol_multiplier"],
                risk_level=risk["level"],
                signal=ens["signal"],
                confidence=adj_conf,
                portfolio_value=wi_portfolio,
                allocation_pct=wi_alloc,
            )
            scenario_results.append({
                "Scenario": s_name,
                "Price Change": f"{s_def['price_change_pct']:+.0f}%",
                "New Price": f"{sym}{r['new_price']:,.2f}",
                "Portfolio Impact": f"{r['portfolio_pct_impact']:+.2f}%",
                "$ Impact": f"${r['portfolio_dollar_impact']:+,.2f}",
                "New Risk": r["new_risk"],
            })
        st.dataframe(pd.DataFrame(scenario_results), use_container_width=True, hide_index=True)

        fig_wi = go.Figure()
        for sr in scenario_results:
            pct = float(sr["Price Change"].replace("%",""))
            color = "#10b981" if pct >= 0 else "#ef4444"
            fig_wi.add_trace(go.Bar(x=[sr["Scenario"]], y=[pct], marker_color=color,
                                    name=sr["Scenario"], showlegend=False))
        fig_wi.add_hline(y=0, line_color="#64748b", line_dash="dot")
        fig_wi.update_layout(title="Scenario Price Change (%)", template="plotly_dark", height=350,
                             yaxis_title="% Change")
        st.plotly_chart(fig_wi, use_container_width=True)

    # ── Tab 9: Market Scenarios ──────────────────────────────────────────────
    with tabs[9]:
        st.subheader("🌐 Market Scenario Simulator")
        st.markdown("> See how the AI strategy would perform across different market regimes: Bull, Bear, and Sideways.")

        with st.spinner("Simulating market regimes..."):
            regimes = simulate_regimes(rf_m, df)

        # Regime performance cards
        reg_icons = {"bull": "🐂", "bear": "🐻", "sideways": "↔️"}
        reg_colors = {"bull": "#10b981", "bear": "#ef4444", "sideways": "#f59e0b"}

        rc1, rc2, rc3 = st.columns(3)
        for col, regime in zip([rc1, rc2, rc3], ["bull", "bear", "sideways"]):
            rd = regimes[regime]
            clr = reg_colors[regime]
            icon = reg_icons[regime]
            with col:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,{clr}22,{clr}08);border:1px solid {clr}44;border-radius:16px;padding:1.4rem;text-align:center">
                    <div style="font-size:2rem;margin-bottom:.3rem">{icon}</div>
                    <div style="font-size:1.2rem;font-weight:700;color:{clr};text-transform:capitalize">{regime} Market</div>
                    <div style="margin-top:.8rem">
                        <div style="font-size:.8rem;color:#94a3b8">ACCURACY</div>
                        <div style="font-size:2rem;font-weight:800">{rd['accuracy']:.1f}%</div>
                    </div>
                    <div style="margin-top:.4rem">
                        <div style="font-size:.8rem;color:#94a3b8">AVG DAILY RETURN</div>
                        <div style="font-size:1.4rem;font-weight:700;color:{'#10b981' if rd['avg_return'] >= 0 else '#ef4444'}">{rd['avg_return']:+.4f}%</div>
                    </div>
                    <div style="margin-top:.4rem">
                        <div style="font-size:.8rem;color:#94a3b8">BUY WIN RATE</div>
                        <div style="font-size:1.4rem;font-weight:700">{rd['win_rate']:.1f}%</div>
                    </div>
                    <div style="font-size:.8rem;color:#64748b;margin-top:.6rem">{rd['count']} data points</div>
                </div>""", unsafe_allow_html=True)

        st.divider()

        # Synthetic forward-looking projections
        st.subheader("🔭 Forward-Looking Scenario Projections")
        proj_days = st.slider("Projection Days", 30, 180, 60, 15, key="proj_days")

        fig_proj = go.Figure()
        fig_proj.add_trace(go.Scatter(x=df.index[-60:], y=df["Close"].iloc[-60:],
                                      name="Historical", line=dict(color="#94a3b8", width=2)))

        proj_clrs = {"bull": "#10b981", "bear": "#ef4444", "sideways": "#f59e0b"}
        try:
            for regime_name in ["bull", "bear", "sideways"]:
                sim_df = synthetic_scenario(df, regime_name, proj_days)
                fig_proj.add_trace(go.Scatter(
                    x=sim_df.index, y=sim_df["Close"],
                    name=f"{reg_icons[regime_name]} {regime_name.title()} Scenario",
                    line=dict(color=proj_clrs[regime_name], width=2, dash="dash"),
                ))

            # Use the last historical date as x-position for vline
            last_date = df.index[-1]
            # Convert to string in ISO format which plotly accepts for datetime axes
            last_date_str = str(last_date)[:10]  # YYYY-MM-DD
            try:
                fig_proj.add_vline(x=last_date_str, line_color="#64748b", line_dash="dot",
                                   annotation_text="Today", annotation_position="top right")
            except Exception:
                pass  # vline is cosmetic, skip if unsupported

            fig_proj.update_layout(
                title=f"Simulated Price Paths - {proj_days} Days",
                yaxis_title="Price",
                template="plotly_dark", height=500,
            )
            st.plotly_chart(fig_proj, use_container_width=True)
        except Exception as proj_err:
            st.warning(f"Projection chart error: {proj_err}")
            st.plotly_chart(fig_proj, use_container_width=True)

        st.divider()
        st.subheader("📊 Regime Performance Comparison")
        regime_df = pd.DataFrame([{
            "Market": f"{reg_icons[r]} {r.title()}", "Days": regimes[r]["count"],
            "Accuracy (%)": regimes[r]["accuracy"], "Avg Return (%)": regimes[r]["avg_return"],
            "Buy Win Rate (%)": regimes[r]["win_rate"]
        } for r in ["bull", "bear", "sideways"]])
        st.dataframe(regime_df, use_container_width=True, hide_index=True)

    # ── Tab 10: Strategy Builder ─────────────────────────────────────────────
    with tabs[10]:
        st.subheader("🛠️ Strategy Builder AI")
        st.markdown("> The AI generates a custom trading strategy based on your risk tolerance, the current signal, and prevailing market conditions.")

        # Build strategy
        strat = build_strategy(
            risk_tolerance=risk_tolerance,
            signal=ens["signal"],
            confidence=adj_conf,
            volatility=risk["volatility"],
            current_price=price,
            budget=budget,
        )

        # Strategy name banner
        action_color = "#10b981" if strat["should_enter"] else "#ef4444"
        action_icon = "✅" if strat["should_enter"] else "⛔"
        st.markdown(f"""
        <div class="strategy-card">
            <div style="display:flex;align-items:center;gap:1rem;margin-bottom:.8rem">
                <div style="font-size:2rem">🏦</div>
                <div>
                    <div style="font-size:1.4rem;font-weight:800;color:#fbbf24">{strat['strategy_name']}</div>
                    <div style="color:#94a3b8;font-size:.9rem">{strat['description']}</div>
                </div>
            </div>
            <div style="background:{action_color}22;border:1px solid {action_color}44;border-radius:10px;padding:.8rem 1rem;font-weight:700;color:{action_color}">
                {action_icon} {strat['action']}
            </div>
        </div>""", unsafe_allow_html=True)

        st.divider()

        # Key metrics
        km1, km2, km3, km4, km5 = st.columns(5)
        km1.metric("Entry Price", f"{sym}{strat['entry_price']:,.2f}")
        km2.metric("Stop-Loss", f"{sym}{strat['stop_loss']:,.2f}")
        km3.metric("Take-Profit", f"{sym}{strat['take_profit']:,.2f}")
        km4.metric("Risk:Reward", strat["risk_reward"])
        km5.metric("Position Value", f"${strat['position_value']:,.0f}")

        st.divider()
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("### 📋 Strategy Rules")
            for rule in strat["rules"]:
                st.markdown(f'<div class="rule-item">📌 {rule}</div>', unsafe_allow_html=True)

        with c_right:
            st.markdown("### ✅ Entry Checklist")
            if strat["checklist"]:
                for check in strat["checklist"]:
                    color = "#10b981" if "PASS" in check else "#ef4444"
                    st.markdown(f'<div style="background:{color}22;border-left:3px solid {color};border-radius:6px;padding:.5rem .8rem;margin:.3rem 0;font-size:.9rem">{check}</div>',
                                unsafe_allow_html=True)
            else:
                st.warning("Entry conditions not met — see action above.")

        st.divider()
        # Compare all strategies
        st.subheader("📊 All Strategy Profiles")
        strat_rows = []
        for tol_name, tmpl in STRATEGY_TEMPLATES.items():
            strat_rows.append({
                "Risk Profile": tol_name.title(),
                "Strategy": tmpl["name"],
                "Min Confidence (%)": tmpl["min_confidence"],
                "Stop-Loss (%)": tmpl["stop_loss_pct"],
                "Take-Profit (%)": tmpl["take_profit_pct"],
                "Position Size (%)": tmpl["position_size_pct"],
                "Max Volatility (%)": tmpl["max_volatility"],
                "Max Stocks": tmpl["max_stocks"],
            })
        st.dataframe(pd.DataFrame(strat_rows), use_container_width=True, hide_index=True)

        # Visual gauge for position sizing
        st.divider()
        fig_strat = go.Figure(go.Indicator(
            mode="gauge+number",
            value=adj_conf,
            title={"text": "Confidence vs Min Threshold"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#7c3aed"},
                "steps": [
                    {"range": [0, STRATEGY_TEMPLATES[risk_tolerance]["min_confidence"]], "color": "rgba(239,68,68,0.1)"},
                    {"range": [STRATEGY_TEMPLATES[risk_tolerance]["min_confidence"], 100], "color": "rgba(16,185,129,0.1)"},
                ],
                "threshold": {
                    "line": {"color": "#fbbf24", "width": 3},
                    "thickness": 0.8,
                    "value": STRATEGY_TEMPLATES[risk_tolerance]["min_confidence"],
                },
            },
        ))
        fig_strat.update_layout(template="plotly_dark", height=300)
        st.plotly_chart(fig_strat, use_container_width=True)

    # ── Tab 11: Personalized AI ──────────────────────────────────────────────
    with tabs[11]:
        st.subheader("💡 Personalized AI Engine")
        st.markdown("> The AI adapts its recommendations based on your risk tolerance, past behavior, and analysis history.")

        pa1, pa2 = st.columns([1, 1])

        with pa1:
            thresh = get_thresholds(profile)
            st.markdown(f"""
            <div class="persona-card">
                <div style="font-size:1.1rem;font-weight:700;color:#818cf8;margin-bottom:.8rem">👤 Your Risk Profile</div>
                <div style="font-size:1.8rem;font-weight:800;text-transform:capitalize">{profile['risk_tolerance']}</div>
                <div style="color:#94a3b8;margin-top:.3rem">{thresh['label']}</div>
                <div style="margin-top:1rem;display:grid;grid-template-columns:1fr 1fr;gap:.6rem">
                    <div style="background:rgba(255,255,255,.05);border-radius:8px;padding:.6rem;text-align:center">
                        <div style="font-size:.8rem;color:#94a3b8">BUY threshold</div>
                        <div style="font-weight:700">{thresh['buy']}%</div>
                    </div>
                    <div style="background:rgba(255,255,255,.05);border-radius:8px;padding:.6rem;text-align:center">
                        <div style="font-size:.8rem;color:#94a3b8">SELL threshold</div>
                        <div style="font-weight:700">{thresh['sell']}%</div>
                    </div>
                    <div style="background:rgba(255,255,255,.05);border-radius:8px;padding:.6rem;text-align:center">
                        <div style="font-size:.8rem;color:#94a3b8">Stop-loss</div>
                        <div style="font-weight:700">{thresh['stop_loss_pct']}%</div>
                    </div>
                    <div style="background:rgba(255,255,255,.05);border-radius:8px;padding:.6rem;text-align:center">
                        <div style="font-size:.8rem;color:#94a3b8">Analyses done</div>
                        <div style="font-weight:700">{profile.get('analysis_count', 0)}</div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

        with pa2:
            sig_color = "#10b981" if adapted["adapted_signal"] == "BUY" else ("#ef4444" if adapted["adapted_signal"] == "SELL" else "#f59e0b")
            st.markdown(f"""
            <div class="persona-card">
                <div style="font-size:1.1rem;font-weight:700;color:#818cf8;margin-bottom:.8rem">🎯 Personalized Recommendation</div>
                <div style="font-size:2rem;font-weight:800;color:{sig_color}">{adapted['adapted_signal']}</div>
                <div style="font-size:1.2rem;margin:.3rem 0">{adapted['adapted_confidence']:.1f}% confidence</div>
                <div style="background:rgba(255,255,255,.05);border-radius:10px;padding:.8rem;margin-top:.8rem;color:#cbd5e1;line-height:1.6">
                    {adapted['personal_note']}
                </div>
            </div>""", unsafe_allow_html=True)

        st.divider()
        # Raw vs Adapted signal comparison
        st.subheader("🔄 Raw vs Adapted Signal")
        cmp1, cmp2, cmp3 = st.columns(3)
        cmp1.metric("Raw Ensemble Signal", ens["signal"], f"{ens['confidence']}%")
        cmp2.metric("Adapted Signal", adapted["adapted_signal"], f"{adapted['adapted_confidence']:.1f}%")
        cmp3.metric("Profile Confidence Threshold", f"{thresh['buy']}% (BUY)")

        if ens["signal"] != adapted["adapted_signal"]:
            st.warning(f"⚠️ Your risk profile changed the signal from **{ens['signal']}** → **{adapted['adapted_signal']}**. Your thresholds are stricter than the default model.")
        else:
            st.success(f"✅ Your profile agrees with the model's {ens['signal']} signal.")

        st.divider()
        # Analysis history
        if profile.get("favorite_tickers"):
            st.subheader("📜 Your Analysis History")
            favs = profile["favorite_tickers"]
            st.markdown(f"**Stocks analyzed:** {', '.join(favs[-10:])}")

            # Mini bar chart of analysis frequency
            from collections import Counter
            ticker_counts = Counter(favs)
            top_tickers = dict(sorted(ticker_counts.items(), key=lambda x: x[1], reverse=True)[:10])
            fig_hist = go.Figure(go.Bar(
                x=list(top_tickers.keys()),
                y=list(top_tickers.values()),
                marker_color="#7c3aed"
            ))
            fig_hist.update_layout(title="Most Analyzed Stocks", template="plotly_dark",
                                   height=280, yaxis_title="Times Analyzed")
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Tab 12: Failure Analysis ──────────────────────────────────────────────
    with tabs[12]:
        st.subheader("🚨 Failure Analysis")
        st.markdown("> Understand *when* and *why* the model gets it wrong — so you can avoid acting on unreliable predictions.")

        with st.spinner("Analyzing failure patterns..."):
            fa = analyse_failures(rf_m, df)

        # Key stats
        fa1, fa2, fa3, fa4 = st.columns(4)
        fa1.metric("Total Predictions", fa["total_predictions"])
        fa2.metric("Correct", fa["correct"])
        fa3.metric("Incorrect", fa["incorrect"])
        fa4.metric("Historical Accuracy", f"{fa['accuracy']:.1f}%")

        if fa["warning"]:
            st.markdown(f'<div class="failure-warn">⚠️ <b>Warning:</b> {fa["warning"]}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="failure-ok">✅ Current conditions do not closely resemble past failure modes. Model is operating in familiar territory.</div>',
                        unsafe_allow_html=True)

        st.divider()
        # Correct vs incorrect pie
        fc_left, fc_right = st.columns([1, 2])
        with fc_left:
            fig_fa_pie = go.Figure(go.Pie(
                labels=["Correct", "Incorrect"],
                values=[fa["correct"], fa["incorrect"]],
                marker_colors=["#10b981", "#ef4444"],
                hole=0.5,
            ))
            fig_fa_pie.update_layout(title="Prediction Accuracy", template="plotly_dark", height=300)
            st.plotly_chart(fig_fa_pie, use_container_width=True)

        with fc_right:
            st.markdown("### 🔎 Failure Conditions Identified")
            if fa["failure_conditions"]:
                for cond in fa["failure_conditions"]:
                    st.markdown(f'<div class="failure-warn">🔸 {cond}</div>', unsafe_allow_html=True)
            else:
                st.info("No dominant failure patterns detected.")

        if fa["failure_feature_stats"]:
            st.divider()
            st.subheader("📊 Feature Comparison: Failure vs Success")
            feat_rows = []
            for feat, stats in fa["failure_feature_stats"].items():
                diff = stats["failure_mean"] - stats["success_mean"]
                feat_rows.append({
                    "Feature": feat,
                    "Failure Mean": stats["failure_mean"],
                    "Success Mean": stats["success_mean"],
                    "Difference": round(diff, 4),
                    "Direction": "Higher in failures ⬆️" if diff > 0 else "Lower in failures ⬇️"
                })
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

            # Visual comparison
            feat_names = list(fa["failure_feature_stats"].keys())[:8]
            fail_vals = [fa["failure_feature_stats"][f]["failure_mean"] for f in feat_names]
            succ_vals = [fa["failure_feature_stats"][f]["success_mean"] for f in feat_names]

            fig_fa_comp = go.Figure()
            fig_fa_comp.add_trace(go.Bar(name="Failure Conditions", x=feat_names, y=fail_vals,
                                         marker_color="#ef4444"))
            fig_fa_comp.add_trace(go.Bar(name="Success Conditions", x=feat_names, y=succ_vals,
                                         marker_color="#10b981"))
            fig_fa_comp.update_layout(barmode="group", template="plotly_dark", height=380,
                                      title="Feature Mean: Failures vs Successes")
            st.plotly_chart(fig_fa_comp, use_container_width=True)

        st.divider()
        st.markdown("""
        ### 💡 How to Use Failure Analysis
        - If current market conditions **resemble past failures**, reduce position size or wait for confirmation
        - Features consistently **higher in failures** indicate market states where the model struggles
        - Use this alongside **Confidence Breakdown** to assess overall signal reliability
        """)

    # ── Tab 13: Learning Mode ─────────────────────────────────────────────────
    with tabs[13]:
        st.subheader("📚 Learning Mode")
        st.markdown("> Understand every indicator and concept in plain English — designed for beginner and intermediate traders.")

        learn_tab1, learn_tab2 = st.tabs(["📊 Indicator Guide", "🎓 Trading Concepts"])

        with learn_tab1:
            st.markdown("### Select an Indicator to Learn About")
            indicator_names = get_all_indicator_names()
            selected_ind = st.selectbox("Choose Indicator", indicator_names, key="learn_ind")
            lesson = INDICATOR_LESSONS[selected_ind]

            st.markdown(f"""
            <div class="learn-card">
                <div style="font-size:1.4rem;font-weight:800;color:#a78bfa;margin-bottom:.6rem">
                    📊 {lesson['full_name']}
                </div>
                <div style="color:#e2e8f0;line-height:1.8;margin-bottom:1rem">{lesson['what']}</div>
                <div style="background:rgba(124,58,237,.1);border-radius:8px;padding:.6rem .8rem;margin-bottom:.8rem">
                    <span style="color:#94a3b8;font-size:.85rem">Range:</span>
                    <span style="font-weight:600;margin-left:.4rem">{lesson['range']}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("#### 📖 How to Read It")
            st.markdown(lesson["how_to_read"])

            st.markdown("#### 💡 Analogy")
            st.info(f"🧠 {lesson['analogy']}")

            # Current value display
            st.divider()
            st.markdown("#### 📍 Current Value in This Stock")
            ind_map = {
                "RSI": ("RSI", "Between 0-100. >70 = overbought, <30 = oversold"),
                "MACD": ("MACD", "Positive = bullish trend, Negative = bearish"),
                "Moving Averages": ("MA50", "Compare to current price above/below"),
                "Bollinger Bands": ("BB_Width", "Band width = volatility level"),
                "ATR": ("ATR", "Average daily price range"),
                "Volume": ("Volume_Ratio", "Volume relative to 20-day avg (1.0 = normal)"),
                "Stochastic": ("Stoch_K", "0-100, >80 = overbought, <20 = oversold"),
                "Volatility": ("Volatility", "Annualized % volatility"),
            }
            if selected_ind in ind_map:
                col_name, interpretation = ind_map[selected_ind]
                if col_name in df.columns:
                    curr_val = df[col_name].iloc[-1]
                    if not pd.isna(curr_val):
                        st.metric(f"Current {col_name}", f"{curr_val:.2f}")
                        st.caption(interpretation)

                        # Show recent trend
                        recent = df[col_name].dropna().tail(30)
                        fig_ind = go.Figure(go.Scatter(x=recent.index, y=recent.values,
                                                       mode="lines+markers",
                                                       line=dict(color="#818cf8", width=2),
                                                       marker=dict(size=4)))
                        fig_ind.update_layout(title=f"{col_name} — Last 30 Days",
                                              template="plotly_dark", height=250,
                                              margin=dict(t=40, b=20))
                        st.plotly_chart(fig_ind, use_container_width=True)

        with learn_tab2:
            st.markdown("### Explore Trading Concepts")
            concept_names = get_all_concept_names()
            selected_con = st.selectbox("Choose Concept", concept_names, key="learn_con")
            concept = CONCEPT_LESSONS[selected_con]

            st.markdown(f"""
            <div class="concept-card">
                <div style="font-size:1.4rem;font-weight:800;color:#06b6d4;margin-bottom:.6rem">
                    🎓 {selected_con}
                </div>
                <div style="color:#e2e8f0;line-height:1.8;margin-bottom:1rem">{concept['what']}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("#### 📋 Detailed Explanation")
            st.markdown(concept["detail"])

        st.divider()
        # Quick reference glossary
        st.subheader("📖 Quick Reference Glossary")
        glossary = {
            "BUY": "Model predicts price will rise. Consider entering a long position.",
            "SELL": "Model predicts price will fall. Consider exiting or shorting.",
            "HOLD": "Model is uncertain. Wait for a clearer signal.",
            "Confidence": "How certain the AI is (%). Higher = more reliable signal.",
            "Stop-Loss": "Price level to exit automatically to limit losses.",
            "Take-Profit": "Price level to exit to lock in gains.",
            "R:R Ratio": "Risk-to-Reward. 1:2 means risking $1 to potentially make $2.",
            "Sharpe Ratio": "Return per unit of risk. >1.0 is good; >2.0 is excellent.",
            "Backtesting": "Testing strategy on past data. Past results ≠ future returns.",
            "MACD": "Momentum indicator. Positive MACD = bullish trend.",
            "RSI": "Overbought/oversold indicator. >70 = overbought, <30 = oversold.",
            "Bollinger Bands": "Volatility envelope. Price at edges may revert to middle.",
        }
        cols_g = st.columns(2)
        items = list(glossary.items())
        half = len(items) // 2
        for col, chunk in zip(cols_g, [items[:half], items[half:]]):
            with col:
                for term, defn in chunk:
                    st.markdown(f"**{term}** — {defn}")

    # ── Tab 14: Multi-Stock ──────────────────────────────────────────────────
    with tabs[14]:
        st.subheader("🔗 Multi-Stock Comparison")
        if comp_tickers:
            all_t = [ticker] + comp_tickers
            st.write(f"Comparing: {', '.join(all_t)}")
            with st.spinner("Fetching comparison data..."):
                multi = fetch_multiple_stocks(all_t, period)
            if len(multi) < 2:
                st.warning("Need at least 2 valid tickers.")
            else:
                mf = go.Figure()
                risk_map = {}
                for t, tdf in multi.items():
                    tdf = compute_all_indicators(tdf)
                    norm = (tdf["Close"] / tdf["Close"].iloc[0] - 1) * 100
                    mf.add_trace(go.Scatter(x=tdf.index, y=norm, name=t))
                    risk_map[t] = classify_risk(tdf)
                mf.update_layout(title="Normalized Returns (%)", yaxis_title="%",
                                 template="plotly_dark", height=450)
                st.plotly_chart(mf, use_container_width=True)

                st.divider()
                st.subheader("Risk Comparison")
                rtbl = {"Stock": [], "Risk": [], "Volatility": [], "Drawdown": [], "Sharpe": []}
                for t, ra in risk_map.items():
                    rtbl["Stock"].append(t)
                    rtbl["Risk"].append(ra["level"])
                    rtbl["Volatility"].append(f"{ra['volatility']}%")
                    rtbl["Drawdown"].append(f"{ra['max_drawdown']}%")
                    rtbl["Sharpe"].append(ra["sharpe"])
                st.dataframe(pd.DataFrame(rtbl), use_container_width=True, hide_index=True)

                agg = aggregate_portfolio_risk(risk_map)
                st.metric("Portfolio Risk", agg["overall_level"])
        else:
            st.info("Enter comparison tickers in the sidebar to enable multi-stock comparison.")

    # ── Tab 15: Portfolio Optimization ───────────────────────────────────────
    with tabs[15]:
        st.subheader("💼 Portfolio Optimization (MPT)")
        all_port = [ticker] + comp_tickers
        if len(all_port) >= 2:
            with st.spinner("Optimizing portfolio..."):
                port_data = fetch_multiple_stocks(all_port, period)
                if len(port_data) >= 2:
                    ret_dict = {}
                    for t, tdf in port_data.items():
                        ret_dict[t] = tdf["Close"].pct_change().dropna()

                    opt = optimize_portfolio(ret_dict, budget=budget)

                    o1, o2, o3 = st.columns(3)
                    o1.metric("Expected Return", f"{opt['expected_return']}%")
                    o2.metric("Portfolio Volatility", f"{opt['volatility']}%")
                    o3.metric("Sharpe Ratio", opt["sharpe"])

                    st.divider()
                    st.subheader("Optimal Allocation")
                    ac1, ac2 = st.columns(2)
                    with ac1:
                        pf = go.Figure(go.Pie(labels=list(opt["weights"].keys()),
                                               values=list(opt["weights"].values()), hole=.4))
                        pf.update_layout(title="Weight Distribution", template="plotly_dark", height=350)
                        st.plotly_chart(pf, use_container_width=True)
                    with ac2:
                        for t, amt in opt["allocation"].items():
                            pct = opt["weights"][t] * 100
                            st.metric(t, f"${amt:,.2f}", f"{pct:.1f}%")

                    st.divider()
                    st.subheader("Efficient Frontier")
                    ef = compute_efficient_frontier(ret_dict, n_points=200)
                    if ef["returns"]:
                        eff = go.Figure()
                        eff.add_trace(go.Scatter(x=ef["volatilities"], y=ef["returns"],
                                                  mode="markers", marker=dict(size=5, color=ef["sharpe_ratios"],
                                                  colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe")),
                                                  name="Portfolios"))
                        eff.add_trace(go.Scatter(x=[opt["volatility"]], y=[opt["expected_return"]],
                                                  mode="markers", marker=dict(size=15, color="red", symbol="star"),
                                                  name="Optimal"))
                        eff.update_layout(xaxis_title="Volatility (%)", yaxis_title="Return (%)",
                                          template="plotly_dark", height=450)
                        st.plotly_chart(eff, use_container_width=True)
                else:
                    st.warning("Need valid data for 2+ tickers.")
        else:
            st.info("Add comparison tickers in sidebar for portfolio optimization.")

    # ── Tab 16: Alerts & Export ──────────────────────────────────────────────
    with tabs[16]:
        al_tab, ex_tab = st.tabs(["🚨 Alert History", "📥 Export Reports"])

        with al_tab:
            st.subheader("Recent Alerts")
            try:
                db = SessionLocal()
                alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(20).all()
                db.close()
                if alerts:
                    for a in alerts:
                        icon = "🟢" if a.signal == "BUY" else "🔴"
                        st.markdown(f"{icon} **{a.ticker}** {a.signal} ({a.confidence}%) — {a.message} | {a.created_at}")
                else:
                    st.info("No alerts yet. Strong signals (>70% confidence) trigger alerts automatically.")
            except Exception:
                st.info("Alert history unavailable.")

        with ex_tab:
            st.subheader("Export Reports")
            st.download_button("⬇️ Download Stock Data (CSV)", df.to_csv(), f"{ticker}_data.csv", "text/csv")

            summary = pd.DataFrame({
                "Metric": ["Stock","Price","Ensemble Signal","Confidence","Adapted Signal","Adapted Confidence",
                            "RF Accuracy","XGB Accuracy","Risk Level","Volatility","Sentiment","Sharpe"],
                "Value": [ticker, f"{sym}{price:,.2f}", ens["signal"], f"{ens['confidence']}%",
                           adapted["adapted_signal"], f"{adapted['adapted_confidence']:.1f}%",
                           f"{rf_acc*100:.1f}%", f"{xgb_acc*100:.1f}%",
                           risk["level"], f"{risk['volatility']}%", sent_overall["label"], risk["sharpe"]],
            })
            st.download_button("⬇️ Download Summary (CSV)", summary.to_csv(index=False),
                               f"{ticker}_summary.csv", "text/csv")

            st.divider()
            try:
                from fpdf import FPDF
                def make_pdf():
                    pdf = FPDF()
                    pdf.add_page()
                    pdf.set_font("Helvetica", "B", 20)
                    pdf.cell(0, 15, "EQAA Pro - Analysis Report", new_x="LMARGIN", new_y="NEXT", align="C")
                    pdf.ln(5)
                    pdf.set_font("Helvetica", "", 12)
                    for label, val in [("Stock", f"{ticker} ({info.get('name','')})" ),
                                        ("Period", period_lbl), ("Price", f"{sym}{price:,.2f}"),
                                        ("Ensemble Signal", f"{ens['signal']} ({ens['confidence']}%)"),
                                        ("Adapted Signal", f"{adapted['adapted_signal']} ({adapted['adapted_confidence']:.1f}%)"),
                                        ("Risk Level", f"{risk['level']} (Vol {risk['volatility']}%)"),
                                        ("Sentiment", f"{sent_overall['label']} ({sent_overall['score']})")]:
                        pdf.cell(0, 8, f"{label}: {val}", new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(3)
                    pdf.set_font("Helvetica", "B", 14)
                    pdf.cell(0, 10, "Personal Note", new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", "", 11)
                    note_text = adapted.get("personal_note", "")
                    pdf.multi_cell(0, 7, note_text, new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(3)
                    pdf.set_font("Helvetica", "B", 14)
                    pdf.cell(0, 10, "Top Factors", new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Helvetica", "", 11)
                    for f in expl["factors"]:
                        pdf.multi_cell(0, 7, f"- {f['feature']}: {f['interpretation']}", new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(5)
                    pdf.set_font("Helvetica", "I", 9)
                    pdf.cell(0, 8, "Disclaimer: Educational purposes only. Not financial advice.",
                             new_x="LMARGIN", new_y="NEXT", align="C")
                    return bytes(pdf.output())
                st.download_button("⬇️ Download Report (PDF)", make_pdf(), f"{ticker}_report.pdf", "application/pdf")
            except ImportError:
                st.warning("Install fpdf2 for PDF export: pip install fpdf2")

elif not ticker:
    st.info("Enter a ticker symbol and click Analyze.")
else:
    st.markdown("""
### 👋 Welcome to EQAA Pro v3.0!

Enter a stock ticker in the sidebar and click **Analyze** to unlock:

| Feature | Description |
|---|---|
| 📈 Market Overview | Candlestick chart with MA, RSI, MACD, Volume |
| 🤖 AI Predictions | Random Forest + XGBoost + LSTM ensemble |
| 🔍 Explanation | Feature importance + SHAP values |
| ❓ Why / Why Not | Dual bullish/bearish reasoning |
| 📊 Confidence Breakdown | Per-factor confidence decomposition |
| ⚠️ Risk & Levels | Stop-loss/take-profit levels |
| 📉 Backtesting | Historical strategy performance |
| 📰 Sentiment | News sentiment analysis |
| 🔮 What-If Simulator | Price scenario impact analysis |
| 🌐 Market Scenarios | Bull/Bear/Sideways regime simulation |
| 🛠️ Strategy Builder | Custom strategy for your risk profile |
| 💡 Personalized AI | Thresholds adapted to your behavior |
| 🚨 Failure Analysis | When & why the model fails |
| 📚 Learning Mode | Indicator & concept education |
| 🔗 Multi-Stock | Compare multiple stocks |
| 💼 Portfolio | MPT portfolio optimization |
| 📋 Alerts & Export | Alert history + CSV/PDF reports |

> **Educational purposes only. Not financial advice.**
""")
