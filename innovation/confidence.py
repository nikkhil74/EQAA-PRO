"""
Confidence Breakdown
---------------------
Decomposes the overall prediction confidence into constituent
factor groups: Trend, Momentum, Volume, Sentiment, and Volatility.
"""

import pandas as pd
import numpy as np

# Map features to factor categories
_CATEGORY_MAP = {
    "MA10": "Trend", "MA50": "Trend", "BB_Middle": "Trend", "BB_Upper": "Trend", "BB_Lower": "Trend", "BB_Width": "Trend",
    "RSI": "Momentum", "MACD": "Momentum", "MACD_Signal": "Momentum", "MACD_Hist": "Momentum",
    "Momentum_10": "Momentum", "Momentum_20": "Momentum", "ROC": "Momentum",
    "Stoch_K": "Momentum", "Stoch_D": "Momentum",
    "Volume_Change": "Volume", "Volume_Ratio": "Volume",
    "Daily_Return": "Volatility", "Log_Return": "Volatility",
    "ATR": "Volatility", "Volatility": "Volatility",
}

CATEGORIES = ["Trend", "Momentum", "Volume", "Volatility", "Sentiment"]


def breakdown_confidence(
    overall_confidence: float,
    feature_importances: dict,
    sentiment_adj: float = 0.0,
) -> dict:
    """
    Break overall confidence into per-category contributions.

    Args:
        overall_confidence: Total confidence percentage (0-100)
        feature_importances: {feature_name: importance_float}
        sentiment_adj: Sentiment adjustment value

    Returns:
        {
            "overall": float,
            "categories": {name: {"score", "pct", "features": [...]}}
        }
    """
    # Sum importances per category
    cat_sums = {c: 0.0 for c in CATEGORIES}
    cat_features = {c: [] for c in CATEGORIES}

    total_imp = sum(feature_importances.values()) or 1.0

    for feat, imp in feature_importances.items():
        cat = _CATEGORY_MAP.get(feat, "Volatility")
        cat_sums[cat] += imp
        cat_features[cat].append({"feature": feat, "importance": round(imp / total_imp * 100, 2)})

    # Add sentiment as its own category
    sentiment_weight = abs(sentiment_adj) / 10  # normalise
    cat_sums["Sentiment"] = sentiment_weight
    total_with_sent = sum(cat_sums.values()) or 1.0

    categories = {}
    for cat in CATEGORIES:
        pct = cat_sums[cat] / total_with_sent * 100
        score = overall_confidence * (cat_sums[cat] / total_with_sent)
        categories[cat] = {
            "score": round(score, 2),
            "pct": round(pct, 2),
            "features": sorted(cat_features.get(cat, []), key=lambda x: x["importance"], reverse=True),
        }

    # Ensure Sentiment has a meaningful description
    if sentiment_adj > 0:
        categories["Sentiment"]["features"] = [{"feature": "News Sentiment", "importance": round(sentiment_weight * 100, 2)}]
        categories["Sentiment"]["direction"] = "Positive (boosts confidence)"
    elif sentiment_adj < 0:
        categories["Sentiment"]["features"] = [{"feature": "News Sentiment", "importance": round(sentiment_weight * 100, 2)}]
        categories["Sentiment"]["direction"] = "Negative (reduces confidence)"
    else:
        categories["Sentiment"]["direction"] = "Neutral (no impact)"

    return {
        "overall": round(overall_confidence, 2),
        "categories": categories,
    }
