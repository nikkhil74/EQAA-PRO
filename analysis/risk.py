"""
Risk Management System
-----------------------
Stop-loss / take-profit levels, risk scoring, and portfolio-level
risk aggregation.
"""

import pandas as pd
import numpy as np


def calculate_levels(price: float) -> dict:
    """Stop-loss and take-profit levels at multiple risk tolerances."""
    return {
        "conservative": {"stop_loss": round(price * 0.98, 2), "take_profit": round(price * 1.04, 2), "risk_pct": 2, "reward_pct": 4},
        "moderate":     {"stop_loss": round(price * 0.97, 2), "take_profit": round(price * 1.06, 2), "risk_pct": 3, "reward_pct": 6},
        "aggressive":   {"stop_loss": round(price * 0.95, 2), "take_profit": round(price * 1.10, 2), "risk_pct": 5, "reward_pct": 10},
    }


def classify_risk(df: pd.DataFrame) -> dict:
    """Classify a stock's risk based on volatility, drawdown, and returns."""
    df_c = df.dropna(subset=["Volatility", "Daily_Return"]).copy()
    if df_c.empty:
        return {"level": "Unknown", "color": "gray", "volatility": 0, "max_drawdown": 0,
                "avg_daily_return": 0, "sharpe": 0, "details": "Insufficient data."}

    vol = df_c["Volatility"].iloc[-1]

    cum = (1 + df_c["Close"].pct_change()).cumprod()
    dd = ((cum - cum.cummax()) / cum.cummax()).min()
    max_dd = abs(dd) * 100

    avg_ret = df_c["Daily_Return"].mean()
    std_ret = df_c["Daily_Return"].std()
    sharpe = (avg_ret / std_ret) * np.sqrt(252) if std_ret > 0 else 0

    score = 0
    score += 3 if vol > 35 else (2 if vol > 25 else (1 if vol > 15 else 0))
    score += 3 if max_dd > 30 else (2 if max_dd > 15 else (1 if max_dd > 8 else 0))
    score += 1 if abs(avg_ret) > 3 else 0

    if score >= 5:
        lvl, col = "High", "red"
    elif score >= 3:
        lvl, col = "Medium", "orange"
    else:
        lvl, col = "Low", "green"

    return {
        "level": lvl, "color": col,
        "volatility": round(vol, 2),
        "max_drawdown": round(max_dd, 2),
        "avg_daily_return": round(avg_ret, 4),
        "sharpe": round(sharpe, 2),
        "details": f"{lvl} risk | Volatility {vol:.1f}% | Max drawdown {max_dd:.1f}% | Sharpe {sharpe:.2f}",
    }


def aggregate_portfolio_risk(risk_analyses: dict) -> dict:
    """Compute portfolio-level risk metrics from individual stock analyses."""
    if not risk_analyses:
        return {"avg_volatility": 0, "max_drawdown_worst": 0, "overall_level": "Unknown"}

    vols = [r["volatility"] for r in risk_analyses.values()]
    dds = [r["max_drawdown"] for r in risk_analyses.values()]
    levels = [r["level"] for r in risk_analyses.values()]

    avg_vol = np.mean(vols)
    if avg_vol > 30 or "High" in levels:
        overall = "High"
    elif avg_vol > 20 or "Medium" in levels:
        overall = "Medium"
    else:
        overall = "Low"

    return {
        "avg_volatility": round(avg_vol, 2),
        "max_drawdown_worst": round(max(dds), 2),
        "overall_level": overall,
    }
