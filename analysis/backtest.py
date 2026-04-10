"""
Advanced Backtesting Engine
-----------------------------
Simulates a long/cash strategy driven by model predictions.
Tracks capital growth, drawdown, Sharpe ratio, and win rate.
"""

import pandas as pd
import numpy as np
from features.indicators import get_feature_columns


def backtest_model(model, df: pd.DataFrame, initial_capital: float = 100_000) -> dict:
    """
    Run a backtest on the out-of-sample (last 20%) data.

    Strategy: go long when model predicts BUY, go to cash on SELL.
    """
    features = get_feature_columns()
    df_bt = df.dropna(subset=features).copy()

    if len(df_bt) < 50 or model is None:
        return {"success": False, "message": "Insufficient data or model unavailable."}

    split = int(len(df_bt) * 0.8)
    df_t = df_bt.iloc[split:].copy()
    if len(df_t) < 5:
        return {"success": False, "message": "Not enough test data."}

    X_t = df_t[features]
    df_t["Pred"] = model.predict(X_t)
    df_t["Actual_Ret"] = df_t["Close"].pct_change().shift(-1)
    df_t["Strategy_Ret"] = df_t["Pred"] * df_t["Actual_Ret"]
    df_t = df_t.iloc[:-1]  # drop last row (no next-day return)

    if df_t.empty:
        return {"success": False, "message": "Not enough test data after alignment."}

    # Cumulative returns
    df_t["Cum_Market"] = (1 + df_t["Actual_Ret"]).cumprod()
    df_t["Cum_Strategy"] = (1 + df_t["Strategy_Ret"]).cumprod()

    final_mkt = initial_capital * df_t["Cum_Market"].iloc[-1]
    final_strat = initial_capital * df_t["Cum_Strategy"].iloc[-1]

    # Drawdown
    cum = df_t["Cum_Strategy"]
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_drawdown = abs(drawdown.min()) * 100

    # Sharpe ratio (annualized, rf=0)
    strat_ret = df_t["Strategy_Ret"]
    sharpe = (strat_ret.mean() / strat_ret.std() * np.sqrt(252)) if strat_ret.std() > 0 else 0

    # Accuracy & win rate
    total = len(df_t)
    df_t["Actual_Dir"] = (df_t["Actual_Ret"] > 0).astype(int)
    accuracy = (df_t["Pred"] == df_t["Actual_Dir"]).mean() * 100

    buy_mask = df_t["Pred"] == 1
    buy_win = (df_t.loc[buy_mask, "Actual_Ret"] > 0).mean() * 100 if buy_mask.sum() > 0 else 0

    return {
        "success": True,
        "dates": df_t.index.tolist(),
        "cum_market": df_t["Cum_Market"].tolist(),
        "cum_strategy": df_t["Cum_Strategy"].tolist(),
        "initial_capital": initial_capital,
        "final_market": round(final_mkt, 2),
        "final_strategy": round(final_strat, 2),
        "market_return_pct": round((final_mkt / initial_capital - 1) * 100, 2),
        "strategy_return_pct": round((final_strat / initial_capital - 1) * 100, 2),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 2),
        "accuracy": round(accuracy, 2),
        "buy_win_rate": round(buy_win, 2),
        "total_signals": total,
        "buy_signals": int(buy_mask.sum()),
        "sell_signals": int((~buy_mask).sum()),
    }
