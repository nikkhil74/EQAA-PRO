"""
Strategy Builder AI
---------------------
Generates customised trading strategies based on user goals,
risk tolerance, and market conditions.
"""

import pandas as pd
import numpy as np


STRATEGY_TEMPLATES = {
    "conservative": {
        "name": "Capital Guardian",
        "description": "Prioritises capital preservation with strict risk controls.",
        "rules": [
            "Only enter on BUY signals with confidence > 70%",
            "Use tight stop-loss at 2% below entry",
            "Take profit at 4% gain (2:1 reward-risk)",
            "Maximum 30% of portfolio in any single stock",
            "Exit immediately on SELL signal regardless of P&L",
            "Avoid stocks with volatility > 30%",
        ],
        "position_size_pct": 10,
        "max_stocks": 8,
        "stop_loss_pct": 2.0,
        "take_profit_pct": 4.0,
        "min_confidence": 70,
        "max_volatility": 30,
    },
    "moderate": {
        "name": "Balanced Alpha",
        "description": "Balances growth potential with controlled risk.",
        "rules": [
            "Enter on BUY signals with confidence > 55%",
            "Use moderate stop-loss at 3% below entry",
            "Take profit at 8% gain",
            "Maximum 20% of portfolio in any single stock",
            "Hold through HOLD signals; exit on SELL",
            "Accept stocks with volatility up to 40%",
        ],
        "position_size_pct": 15,
        "max_stocks": 6,
        "stop_loss_pct": 3.0,
        "take_profit_pct": 8.0,
        "min_confidence": 55,
        "max_volatility": 40,
    },
    "aggressive": {
        "name": "Momentum Hunter",
        "description": "Maximises returns by acting on weaker signals and accepting higher drawdowns.",
        "rules": [
            "Enter on BUY signals with confidence > 50%",
            "Wide stop-loss at 5% below entry",
            "Let winners run -- take profit at 15%+ or on SELL signal",
            "Up to 30% of portfolio in a single high-conviction stock",
            "Add to winning positions on consecutive BUY signals",
            "Accept high-volatility stocks (>40%)",
        ],
        "position_size_pct": 25,
        "max_stocks": 4,
        "stop_loss_pct": 5.0,
        "take_profit_pct": 15.0,
        "min_confidence": 50,
        "max_volatility": 60,
    },
}


def build_strategy(
    risk_tolerance: str,
    signal: str,
    confidence: float,
    volatility: float,
    current_price: float,
    budget: float = 100_000,
) -> dict:
    """
    Generate a personalised strategy recommendation.

    Returns:
        Dictionary with strategy details, entry/exit levels,
        position sizing, and checklist.
    """
    template = STRATEGY_TEMPLATES.get(risk_tolerance, STRATEGY_TEMPLATES["moderate"])

    # Position sizing
    position_value = budget * (template["position_size_pct"] / 100)
    shares = int(position_value / current_price) if current_price > 0 else 0
    actual_value = shares * current_price

    entry = current_price
    stop_loss = round(entry * (1 - template["stop_loss_pct"] / 100), 2)
    take_profit = round(entry * (1 + template["take_profit_pct"] / 100), 2)

    # Should we act?
    should_enter = (
        signal == "BUY"
        and confidence >= template["min_confidence"]
        and volatility <= template["max_volatility"]
    )

    if should_enter:
        action = f"ENTER long position -- {shares} shares at {current_price:.2f}"
        checklist = [
            f"Confidence ({confidence:.1f}%) >= threshold ({template['min_confidence']}%) -- PASS",
            f"Volatility ({volatility:.1f}%) <= max ({template['max_volatility']}%) -- PASS",
            f"Signal is BUY -- PASS",
        ]
    else:
        action = "DO NOT ENTER -- conditions not met"
        checklist = []
        if signal != "BUY":
            checklist.append(f"Signal is {signal}, not BUY -- FAIL")
        if confidence < template["min_confidence"]:
            checklist.append(f"Confidence ({confidence:.1f}%) < threshold ({template['min_confidence']}%) -- FAIL")
        if volatility > template["max_volatility"]:
            checklist.append(f"Volatility ({volatility:.1f}%) > max ({template['max_volatility']}%) -- FAIL")

    return {
        "strategy_name": template["name"],
        "description": template["description"],
        "rules": template["rules"],
        "action": action,
        "should_enter": should_enter,
        "entry_price": current_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk_reward": f"1:{template['take_profit_pct'] / template['stop_loss_pct']:.1f}",
        "shares": shares,
        "position_value": round(actual_value, 2),
        "checklist": checklist,
    }
