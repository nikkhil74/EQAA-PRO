"""
Ensemble Model
---------------
Combines predictions from Random Forest, XGBoost, and LSTM
using weighted averaging of probabilities.
"""


def ensemble_predict(predictions: list[dict], weights: list[float] | None = None) -> dict:
    """
    Combine multiple model predictions into a single ensemble prediction.

    Args:
        predictions: List of prediction dicts, each with
                     {"signal", "confidence", "probabilities": {"BUY": %, "SELL": %}}
        weights: Optional list of weights (same length as predictions).
                 If None, uses equal weighting.

    Returns:
        Combined prediction dict.
    """
    valid = [(p, w) for p, w in zip(predictions, weights or [1.0] * len(predictions))
             if p.get("signal") not in (None, "N/A")]

    if not valid:
        return {"signal": "N/A", "confidence": 0, "probabilities": {"BUY": 0, "SELL": 0}, "models_used": 0}

    preds, wts = zip(*valid)
    total_w = sum(wts)

    buy_avg = sum(p["probabilities"]["BUY"] * w for p, w in zip(preds, wts)) / total_w
    sell_avg = sum(p["probabilities"]["SELL"] * w for p, w in zip(preds, wts)) / total_w

    if buy_avg > 55:
        sig, conf = "BUY", buy_avg
    elif sell_avg > 55:
        sig, conf = "SELL", sell_avg
    else:
        sig, conf = "HOLD", max(buy_avg, sell_avg)

    return {
        "signal": sig,
        "confidence": round(conf, 2),
        "probabilities": {"BUY": round(buy_avg, 2), "SELL": round(sell_avg, 2)},
        "models_used": len(valid),
    }
