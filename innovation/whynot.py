"""
Why / Why-Not Dual Reasoning Explainer
----------------------------------------
Generates dual explanations:
  - WHY the recommended signal (BUY/SELL/HOLD) makes sense
  - WHY the opposite signal does NOT apply right now
Gives users complete decision context.
"""

import pandas as pd
from features.indicators import get_feature_columns


def _indicator_state(row: pd.Series, close: float) -> dict:
    """Classify every indicator into a bullish/bearish/neutral bucket."""
    states = {}

    # RSI
    rsi = row.get("RSI", 50)
    if rsi > 70:
        states["RSI"] = ("bearish", f"RSI at {rsi:.1f} (overbought zone)")
    elif rsi < 30:
        states["RSI"] = ("bullish", f"RSI at {rsi:.1f} (oversold -- bounce likely)")
    else:
        states["RSI"] = ("neutral", f"RSI at {rsi:.1f} (neutral range)")

    # MAs
    for ma in ("MA10", "MA50"):
        val = row.get(ma)
        if val is not None and not pd.isna(val):
            if close > val:
                states[ma] = ("bullish", f"Price above {ma} -- uptrend")
            else:
                states[ma] = ("bearish", f"Price below {ma} -- downtrend")

    # MACD
    macd = row.get("MACD", 0)
    hist = row.get("MACD_Hist", 0)
    if macd > 0 and hist > 0:
        states["MACD"] = ("bullish", "MACD positive with rising histogram -- bullish momentum")
    elif macd < 0 and hist < 0:
        states["MACD"] = ("bearish", "MACD negative with falling histogram -- bearish momentum")
    else:
        states["MACD"] = ("neutral", "MACD showing mixed signals")

    # Volume
    vr = row.get("Volume_Ratio", 1)
    if vr is not None and not pd.isna(vr):
        if vr > 1.5:
            states["Volume"] = ("bullish", f"Volume {vr:.1f}x average -- strong conviction")
        elif vr < 0.6:
            states["Volume"] = ("bearish", f"Volume {vr:.1f}x average -- low conviction")
        else:
            states["Volume"] = ("neutral", f"Volume near average ({vr:.1f}x)")

    # Momentum
    mom = row.get("Momentum_10", 0)
    if mom is not None and not pd.isna(mom):
        if mom > 0.03:
            states["Momentum"] = ("bullish", f"10-day momentum +{mom*100:.1f}% -- strong upward move")
        elif mom < -0.03:
            states["Momentum"] = ("bearish", f"10-day momentum {mom*100:.1f}% -- strong downward move")
        else:
            states["Momentum"] = ("neutral", f"Momentum flat ({mom*100:.1f}%)")

    # Stochastic
    sk = row.get("Stoch_K", 50)
    if sk is not None and not pd.isna(sk):
        if sk > 80:
            states["Stochastic"] = ("bearish", f"Stochastic %K at {sk:.1f} -- overbought")
        elif sk < 20:
            states["Stochastic"] = ("bullish", f"Stochastic %K at {sk:.1f} -- oversold")
        else:
            states["Stochastic"] = ("neutral", f"Stochastic %K at {sk:.1f}")

    # Volatility
    vol = row.get("Volatility", 20)
    if vol is not None and not pd.isna(vol):
        if vol > 35:
            states["Volatility"] = ("bearish", f"High volatility ({vol:.1f}%) -- risky environment")
        elif vol < 15:
            states["Volatility"] = ("bullish", f"Low volatility ({vol:.1f}%) -- stable")
        else:
            states["Volatility"] = ("neutral", f"Moderate volatility ({vol:.1f}%)")

    # BB
    bbu = row.get("BB_Upper")
    bbl = row.get("BB_Lower")
    if bbu and bbl and not pd.isna(bbu) and not pd.isna(bbl):
        if close > bbu * 0.98:
            states["Bollinger"] = ("bearish", "Price near upper Bollinger Band -- may be stretched")
        elif close < bbl * 1.02:
            states["Bollinger"] = ("bullish", "Price near lower Bollinger Band -- potential bounce")
        else:
            states["Bollinger"] = ("neutral", "Price within Bollinger Band range")

    return states


def generate_why_whynot(signal: str, df: pd.DataFrame) -> dict:
    """
    Build dual reasoning: WHY this signal + WHY NOT the opposite.

    Returns:
        {
            "why_signal": [reasons the signal is correct],
            "why_not_opposite": [reasons the opposite is wrong],
            "bullish_count": int, "bearish_count": int, "neutral_count": int,
        }
    """
    features = get_feature_columns()
    row = df.dropna(subset=features).iloc[-1]
    close = row["Close"]
    states = _indicator_state(row, close)

    bullish = [(k, v[1]) for k, v in states.items() if v[0] == "bullish"]
    bearish = [(k, v[1]) for k, v in states.items() if v[0] == "bearish"]
    neutral = [(k, v[1]) for k, v in states.items() if v[0] == "neutral"]

    if signal == "BUY":
        why = [f"{name}: {desc}" for name, desc in bullish] or ["Overall model probability favours upside"]
        why_not = [f"{name}: {desc}" for name, desc in bearish]
        why_not_label = "SELL"
        if not why_not:
            why_not = ["No strong bearish indicators present right now"]
    elif signal == "SELL":
        why = [f"{name}: {desc}" for name, desc in bearish] or ["Overall model probability favours downside"]
        why_not = [f"{name}: {desc}" for name, desc in bullish]
        why_not_label = "BUY"
        if not why_not:
            why_not = ["No strong bullish indicators present right now"]
    else:  # HOLD
        why = [f"{name}: {desc}" for name, desc in neutral]
        if bullish:
            why.append(f"Some bullish signals exist ({len(bullish)}) but not dominant")
        if bearish:
            why.append(f"Some bearish signals exist ({len(bearish)}) but not dominant")
        if not why:
            why = ["Mixed signals -- no clear directional bias"]
        why_not = ["Neither BUY nor SELL has a strong enough edge right now"]
        why_not_label = "BUY or SELL"

    return {
        "signal": signal,
        "why_signal": why,
        "why_not_label": why_not_label,
        "why_not_opposite": why_not,
        "bullish_count": len(bullish),
        "bearish_count": len(bearish),
        "neutral_count": len(neutral),
    }
