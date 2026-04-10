"""
Personalized AI Engine
-----------------------
Learns user risk tolerance and past preferences, then adapts
prediction thresholds and recommendation language accordingly.
Stores profile in session state (or database for persistence).
"""

import json
import os

PROFILES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "instance"
)
os.makedirs(PROFILES_DIR, exist_ok=True)

DEFAULT_PROFILE = {
    "risk_tolerance": "moderate",      # conservative / moderate / aggressive
    "preferred_horizon": "medium",     # short / medium / long
    "past_signals_followed": [],       # list of {"ticker","signal","outcome"}
    "favorite_tickers": [],
    "analysis_count": 0,
    "avg_confidence_threshold": 55.0,  # adjusted over time
}

_TOLERANCE_THRESHOLDS = {
    "conservative": {"buy": 65, "sell": 60, "stop_loss_pct": 2.0, "label": "Conservative -- prioritise capital preservation"},
    "moderate":     {"buy": 55, "sell": 55, "stop_loss_pct": 3.0, "label": "Moderate -- balanced risk/reward"},
    "aggressive":   {"buy": 50, "sell": 50, "stop_loss_pct": 5.0, "label": "Aggressive -- maximise returns, accept higher risk"},
}


def load_profile(user_id: str = "default") -> dict:
    path = os.path.join(PROFILES_DIR, f"profile_{user_id}.json")
    if os.path.isfile(path):
        with open(path, "r") as f:
            return json.load(f)
    return dict(DEFAULT_PROFILE)


def save_profile(profile: dict, user_id: str = "default"):
    path = os.path.join(PROFILES_DIR, f"profile_{user_id}.json")
    with open(path, "w") as f:
        json.dump(profile, f, indent=2)


def get_thresholds(profile: dict) -> dict:
    """Return decision thresholds for the user's risk tolerance."""
    return _TOLERANCE_THRESHOLDS.get(profile["risk_tolerance"],
                                      _TOLERANCE_THRESHOLDS["moderate"])


def adapt_prediction(prediction: dict, profile: dict) -> dict:
    """
    Adjust a raw prediction dict based on user profile.
    Returns a new dict with adapted signal and personalised note.
    """
    thresh = get_thresholds(profile)
    buy_p = prediction["probabilities"]["BUY"]
    sell_p = prediction["probabilities"]["SELL"]

    if buy_p >= thresh["buy"]:
        sig = "BUY"
        conf = buy_p
    elif sell_p >= thresh["sell"]:
        sig = "SELL"
        conf = sell_p
    else:
        sig = "HOLD"
        conf = max(buy_p, sell_p)

    note = _personalise_note(sig, conf, profile)

    return {
        **prediction,
        "adapted_signal": sig,
        "adapted_confidence": round(conf, 2),
        "personal_note": note,
        "threshold_used": thresh,
    }


def _personalise_note(sig: str, conf: float, profile: dict) -> str:
    tol = profile["risk_tolerance"]
    if tol == "conservative":
        if sig == "BUY" and conf < 70:
            return "Your conservative profile suggests waiting for a stronger signal (>70% confidence) before entering."
        if sig == "SELL":
            return "Given your conservative approach, consider exiting early to protect capital."
        return "Signal meets your conservative criteria. Proceed with tight stop-losses."
    elif tol == "aggressive":
        if sig == "HOLD":
            return "Your aggressive profile may tolerate acting on this weaker signal -- but set a stop-loss."
        if sig == "BUY":
            return "Signal aligns with your aggressive profile. Consider a larger position with defined risk."
        return "SELL signal even for aggressive profiles -- respect the exit."
    else:
        if sig == "HOLD":
            return "Signal is borderline. Wait for confirmation or enter with a small position."
        return f"{sig} signal is within your moderate tolerance. Use standard position sizing."


def record_analysis(profile: dict, ticker: str):
    """Track that the user ran an analysis (for learning)."""
    profile["analysis_count"] = profile.get("analysis_count", 0) + 1
    favs = profile.get("favorite_tickers", [])
    if ticker not in favs:
        favs.append(ticker)
    profile["favorite_tickers"] = favs[-20:]   # keep last 20
    return profile
