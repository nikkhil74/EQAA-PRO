"""
Market Scenario Simulator
---------------------------
Simulates how the model's trading strategy would perform under
different market regimes: Bull, Bear, and Sideways.
Uses historical data slices to approximate regime behaviour.
"""

import pandas as pd
import numpy as np
from features.indicators import get_feature_columns


def _classify_regimes(df: pd.DataFrame, window: int = 40) -> pd.Series:
    """Label each day as bull / bear / sideways based on rolling return."""
    ret = df["Close"].pct_change(window)
    labels = pd.Series("sideways", index=df.index)
    labels[ret > 0.05] = "bull"
    labels[ret < -0.05] = "bear"
    return labels


def simulate_regimes(model, df: pd.DataFrame) -> dict:
    """
    Run the model on historical data grouped by market regime and
    report per-regime accuracy and return.

    Returns:
        {
            "bull":     {"count", "accuracy", "avg_return", "win_rate"},
            "bear":     {...},
            "sideways": {...},
        }
    """
    features = get_feature_columns()
    df_c = df.dropna(subset=features).copy()

    if model is None or len(df_c) < 60:
        return {r: {"count": 0, "accuracy": 0, "avg_return": 0, "win_rate": 0}
                for r in ("bull", "bear", "sideways")}

    df_c["Regime"] = _classify_regimes(df_c)
    df_c["Pred"] = model.predict(df_c[features])
    df_c["Next_Ret"] = df_c["Close"].pct_change().shift(-1)
    df_c["Actual_Dir"] = (df_c["Next_Ret"] > 0).astype(int)
    df_c["Strategy_Ret"] = df_c["Pred"] * df_c["Next_Ret"]
    df_c = df_c.dropna(subset=["Next_Ret"])

    results = {}
    for regime in ("bull", "bear", "sideways"):
        sub = df_c[df_c["Regime"] == regime]
        n = len(sub)
        if n == 0:
            results[regime] = {"count": 0, "accuracy": 0, "avg_return": 0, "win_rate": 0}
            continue
        acc = (sub["Pred"] == sub["Actual_Dir"]).mean() * 100
        avg_ret = sub["Strategy_Ret"].mean() * 100
        buys = sub[sub["Pred"] == 1]
        win = (buys["Next_Ret"] > 0).mean() * 100 if len(buys) > 0 else 0
        results[regime] = {
            "count": n,
            "accuracy": round(acc, 2),
            "avg_return": round(avg_ret, 4),
            "win_rate": round(win, 2),
        }
    return results


def synthetic_scenario(df: pd.DataFrame, regime: str, days: int = 60) -> pd.DataFrame:
    """
    Generate a synthetic price path overlaying a regime on recent data.
    Useful for forward-looking scenario visualisation.

    Args:
        df: Historical OHLCV data
        regime: "bull", "bear", or "sideways"
        days: Number of simulated days

    Returns:
        DataFrame with simulated Close prices.
    """
    last_price = df["Close"].iloc[-1]
    daily_vol = df["Close"].pct_change().std()

    drift_map = {"bull": 0.001, "bear": -0.001, "sideways": 0.0}
    vol_map = {"bull": daily_vol, "bear": daily_vol * 1.5, "sideways": daily_vol * 0.7}
    drift = drift_map.get(regime, 0)
    vol = vol_map.get(regime, daily_vol)

    rng = np.random.default_rng(42)
    returns = rng.normal(drift, vol, days)
    prices = [last_price]
    for r in returns:
        prices.append(prices[-1] * (1 + r))

    idx = pd.bdate_range(start=df.index[-1], periods=days + 1, freq="B")[:len(prices)]
    return pd.DataFrame({"Close": prices[:len(idx)]}, index=idx)
