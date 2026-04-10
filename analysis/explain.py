"""
Explainability Engine (SHAP + Feature Importance)
---------------------------------------------------
Generates human-readable explanations and SHAP-based visual
explanations for model predictions.
"""

import pandas as pd
import numpy as np
from features.indicators import get_feature_columns

_SHAP_AVAILABLE = True
try:
    import shap
except ImportError:
    _SHAP_AVAILABLE = False

# ── Human-readable interpretation rules ─────────────────────────────────────

_RULES = {
    "RSI": lambda v, _: (
        f"RSI is high ({v:.1f}) -- overbought" if v > 70
        else f"RSI is low ({v:.1f}) -- oversold (potential buy)" if v < 30
        else f"RSI is neutral ({v:.1f})"
    ),
    "MACD": lambda v, _: f"MACD is {'positive -- bullish momentum' if v > 0 else 'negative -- bearish momentum'} ({v:.4f})",
    "MACD_Hist": lambda v, _: f"MACD histogram {'positive -- bullish crossover' if v > 0 else 'negative -- bearish crossover'}",
    "MA10": lambda v, c: f"Price {'above' if c > v else 'below'} 10-day MA -- short-term {'uptrend' if c > v else 'downtrend'}",
    "MA50": lambda v, c: f"Price {'above' if c > v else 'below'} 50-day MA -- medium-term {'uptrend' if c > v else 'downtrend'}",
    "BB_Width": lambda v, _: f"Bollinger Band width is {'wide -- high volatility' if v > 0.1 else 'narrow -- low volatility'} ({v:.3f})",
    "ATR": lambda v, _: f"ATR is {v:.2f} -- {'high' if v > 3 else 'moderate' if v > 1.5 else 'low'} intraday volatility",
    "Volatility": lambda v, _: f"Annualized volatility is {v:.1f}% -- {'high risk' if v > 35 else 'moderate' if v > 20 else 'low risk'}",
    "Volume_Change": lambda v, _: f"Volume {'surged' if v > 30 else 'increased' if v > 5 else 'decreased' if v < -5 else 'steady'} ({v:.1f}%)",
    "Volume_Ratio": lambda v, _: f"Volume is {v:.1f}x the 20-day average -- {'strong interest' if v > 1.5 else 'normal' if v > 0.7 else 'weak interest'}",
    "Daily_Return": lambda v, _: f"Latest daily return: {v:+.2f}%",
    "Momentum_10": lambda v, _: f"10-day momentum is {'+' if v > 0 else ''}{v * 100:.1f}% -- {'bullish' if v > 0.02 else 'bearish' if v < -0.02 else 'neutral'}",
    "Stoch_K": lambda v, _: (
        f"Stochastic %K is {v:.1f} -- overbought" if v > 80
        else f"Stochastic %K is {v:.1f} -- oversold" if v < 20
        else f"Stochastic %K is {v:.1f} -- neutral"
    ),
}


def _interpret(feature: str, value: float, close: float) -> str:
    fn = _RULES.get(feature)
    if fn:
        return fn(value, close)
    return f"{feature} = {value:.4f}"


def generate_explanation(signal: str, importances: dict, df: pd.DataFrame, top_n: int = 5) -> dict:
    """
    Generate text explanations from feature importances.

    Returns:
        {summary, factors: [{feature, importance, interpretation}], all_interpretations}
    """
    features = get_feature_columns()
    row = df.dropna(subset=features).iloc[-1]
    close = row["Close"]
    sorted_feats = sorted(importances.items(), key=lambda x: x[1], reverse=True)

    factors = []
    for name, imp in sorted_feats[:top_n]:
        if name in row.index:
            factors.append({
                "feature": name,
                "importance": round(imp * 100, 2),
                "interpretation": _interpret(name, row[name], close),
            })

    all_interp = []
    for name, imp in sorted_feats:
        if name in row.index:
            all_interp.append({
                "feature": name,
                "importance": round(imp * 100, 2),
                "interpretation": _interpret(name, row[name], close),
            })

    reasons = "; ".join(f["interpretation"] for f in factors[:3])
    summary = f"**{signal}** because: {reasons}." if factors else f"Signal: {signal}"

    return {"summary": summary, "factors": factors, "all_interpretations": all_interp}


# ── SHAP Explanations ───────────────────────────────────────────────────────

def compute_shap_values(model, df: pd.DataFrame):
    """
    Compute SHAP values for the model's test data.
    Returns (shap_values, X_sample) or (None, None) if SHAP is unavailable.
    """
    if not _SHAP_AVAILABLE or model is None:
        return None, None

    features = get_feature_columns()
    X = df.dropna(subset=features)[features].tail(100)

    if X.empty:
        return None, None

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        return sv, X
    except Exception:
        return None, None
