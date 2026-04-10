"""
Failure Analysis Module
------------------------
Identifies conditions under which the ML model's predictions fail,
analyses patterns in incorrect predictions, and warns the user when
current conditions resemble past failure modes.
"""

import pandas as pd
import numpy as np
from features.indicators import get_feature_columns


def analyse_failures(model, df: pd.DataFrame) -> dict:
    """
    Run the model on historical data and identify failure patterns.

    Returns:
        {
            "total_predictions", "correct", "incorrect", "accuracy",
            "failure_conditions": [str],
            "failure_feature_stats": {feature: {mean, std}},
            "current_resembles_failure": bool,
            "warning": str or None,
        }
    """
    features = get_feature_columns()
    df_c = df.dropna(subset=features).copy()

    if model is None or len(df_c) < 50:
        return {
            "total_predictions": 0, "correct": 0, "incorrect": 0, "accuracy": 0,
            "failure_conditions": ["Insufficient data for failure analysis"],
            "failure_feature_stats": {},
            "current_resembles_failure": False,
            "warning": None,
        }

    df_c["Pred"] = model.predict(df_c[features])
    df_c["Actual"] = (df_c["Close"].shift(-1) > df_c["Close"]).astype(int)
    df_c = df_c.dropna(subset=["Actual"])
    df_c["Correct"] = (df_c["Pred"] == df_c["Actual"]).astype(int)

    total = len(df_c)
    correct = int(df_c["Correct"].sum())
    incorrect = total - correct
    accuracy = correct / total * 100 if total > 0 else 0

    # Analyse incorrect predictions
    failures = df_c[df_c["Correct"] == 0]
    successes = df_c[df_c["Correct"] == 1]

    conditions = []
    feat_stats = {}

    if len(failures) > 5 and len(successes) > 5:
        for feat in features:
            f_mean = failures[feat].mean()
            s_mean = successes[feat].mean()
            f_std = failures[feat].std()

            # If the mean differs noticeably, it is a failure-correlated condition
            overall_std = df_c[feat].std()
            if overall_std > 0 and abs(f_mean - s_mean) > 0.5 * overall_std:
                direction = "higher" if f_mean > s_mean else "lower"
                conditions.append(
                    f"Model tends to fail when **{feat}** is {direction} than usual "
                    f"(failure avg: {f_mean:.2f} vs success avg: {s_mean:.2f})"
                )
                feat_stats[feat] = {"failure_mean": round(f_mean, 4), "success_mean": round(s_mean, 4)}

    if not conditions:
        conditions.append("No dominant failure pattern detected -- model errors appear random.")

    # Check if current market resembles failure conditions
    current = df_c[features].iloc[-1]
    warning = None
    resemblance = False

    if len(failures) >= 10:
        fail_means = failures[features].mean()
        fail_stds = failures[features].std().replace(0, 1)
        z_scores = ((current - fail_means) / fail_stds).abs()
        avg_z = z_scores.mean()
        if avg_z < 1.0:
            resemblance = True
            warning = (
                "Current market conditions closely resemble past failure modes "
                f"(avg z-score: {avg_z:.2f}). Treat the prediction with extra caution."
            )

    # High-volatility failure check
    if "Volatility" in df_c.columns:
        fail_vol = failures["Volatility"].mean() if len(failures) > 0 else 0
        curr_vol = current.get("Volatility", 0)
        if curr_vol > fail_vol * 1.3 and fail_vol > 0:
            conditions.append(
                f"Current volatility ({curr_vol:.1f}%) is significantly higher than "
                f"average failure volatility ({fail_vol:.1f}%) -- increased uncertainty."
            )

    return {
        "total_predictions": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(accuracy, 2),
        "failure_conditions": conditions[:8],
        "failure_feature_stats": feat_stats,
        "current_resembles_failure": resemblance,
        "warning": warning,
    }
