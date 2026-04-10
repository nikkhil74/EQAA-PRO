"""
What-If Simulation Engine
---------------------------
Lets users simulate price-change / market-crash scenarios and see
the impact on their portfolio, risk profile, and recommended actions.
"""

import pandas as pd
import numpy as np


SCENARIOS = {
    "Mild Dip":       {"price_change_pct": -5,  "vol_multiplier": 1.2},
    "Correction":     {"price_change_pct": -10, "vol_multiplier": 1.5},
    "Market Crash":   {"price_change_pct": -25, "vol_multiplier": 2.5},
    "Mild Rally":     {"price_change_pct": 5,   "vol_multiplier": 1.0},
    "Strong Rally":   {"price_change_pct": 15,  "vol_multiplier": 1.3},
    "Black Swan":     {"price_change_pct": -40, "vol_multiplier": 3.5},
    "Custom":         {"price_change_pct": 0,   "vol_multiplier": 1.0},
}


def simulate_price_scenario(
    current_price: float,
    price_change_pct: float,
    current_volatility: float,
    vol_multiplier: float,
    risk_level: str,
    signal: str,
    confidence: float,
    portfolio_value: float | None = None,
    allocation_pct: float = 100.0,
) -> dict:
    """
    Simulate the impact of a hypothetical price change.

    Returns dict with:
        new_price, portfolio_impact, new_risk, new_volatility,
        actions (list of recommended responses).
    """
    new_price = current_price * (1 + price_change_pct / 100)
    new_vol = current_volatility * vol_multiplier

    # Portfolio impact
    if portfolio_value:
        exposure = portfolio_value * (allocation_pct / 100)
        dollar_impact = exposure * (price_change_pct / 100)
        pct_impact = (dollar_impact / portfolio_value) * 100
    else:
        dollar_impact = 0.0
        pct_impact = price_change_pct * (allocation_pct / 100)

    # Re-classify risk under new volatility
    if new_vol > 45:
        new_risk = "Critical"
    elif new_vol > 35:
        new_risk = "High"
    elif new_vol > 25:
        new_risk = "Medium"
    else:
        new_risk = "Low"

    # Generate context-aware action suggestions
    actions = _suggest_actions(price_change_pct, new_risk, signal, confidence, new_vol)

    return {
        "scenario_pct": price_change_pct,
        "new_price": round(new_price, 2),
        "new_volatility": round(new_vol, 2),
        "new_risk": new_risk,
        "portfolio_dollar_impact": round(dollar_impact, 2),
        "portfolio_pct_impact": round(pct_impact, 2),
        "actions": actions,
    }


def _suggest_actions(chg: float, risk: str, signal: str, conf: float, vol: float) -> list[str]:
    actions = []
    if chg <= -20:
        actions.append("Consider reducing position size or hedging with options")
        actions.append("Tighten stop-losses to protect remaining capital")
        if signal == "BUY" and conf > 60:
            actions.append("Model still shows BUY -- potential contrarian opportunity, but exercise extreme caution")
        else:
            actions.append("Wait for stabilisation before re-entering")
    elif chg <= -10:
        actions.append("Review stop-loss levels and consider tightening them")
        if risk in ("High", "Critical"):
            actions.append("Reduce allocation to this stock given elevated risk")
        if signal == "BUY":
            actions.append("Dip may present a buying opportunity if fundamentals are intact")
    elif chg < 0:
        actions.append("Minor decline -- monitor but no immediate action required")
        if signal == "SELL":
            actions.append("Existing SELL signal + price decline -- consider exiting")
    elif chg > 15:
        actions.append("Strong rally -- consider taking partial profits")
        actions.append("Raise stop-loss to lock in gains (trailing stop)")
    elif chg > 5:
        actions.append("Healthy gain -- hold and raise stop-loss")
    else:
        actions.append("Minimal change -- maintain current strategy")

    if vol > 40:
        actions.append("Volatility is extremely elevated -- reduce position or hedge")
    return actions


def simulate_portfolio_scenarios(
    holdings: dict[str, dict],
    scenario_pct: float,
) -> dict:
    """
    Simulate a uniform market move across multiple holdings.

    Args:
        holdings: {ticker: {"price": float, "shares": int, "volatility": float}}
        scenario_pct: Market-wide price change percentage

    Returns:
        {total_before, total_after, total_impact, per_stock: [...]}
    """
    results = []
    total_before = 0.0
    total_after = 0.0

    for ticker, h in holdings.items():
        before = h["price"] * h.get("shares", 0)
        after = before * (1 + scenario_pct / 100)
        total_before += before
        total_after += after
        results.append({
            "ticker": ticker,
            "before": round(before, 2),
            "after": round(after, 2),
            "impact": round(after - before, 2),
        })

    return {
        "total_before": round(total_before, 2),
        "total_after": round(total_after, 2),
        "total_impact": round(total_after - total_before, 2),
        "total_impact_pct": round((total_after / total_before - 1) * 100, 2) if total_before > 0 else 0,
        "per_stock": results,
    }
