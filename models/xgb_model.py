"""
XGBoost Model
--------------
Gradient-boosted tree classifier for stock direction prediction.
Falls back gracefully if xgboost is not installed.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from features.indicators import get_feature_columns

_XGB_AVAILABLE = True
try:
    from xgboost import XGBClassifier
except ImportError:
    _XGB_AVAILABLE = False


def is_available() -> bool:
    return _XGB_AVAILABLE


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    return df


def train_xgboost(df: pd.DataFrame, test_size: float = 0.2):
    """
    Returns:
        (model, accuracy, report_str, importances_dict, X_test, y_test, y_pred)
    """
    if not _XGB_AVAILABLE:
        return None, 0, "XGBoost not installed", {}, None, None, None

    features = get_feature_columns()
    df_m = _prepare(df).dropna(subset=features + ["Target"])

    if len(df_m) < 50:
        return None, 0, "Not enough data", {}, None, None, None

    X, y = df_m[features], df_m["Target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)

    model = XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, verbosity=0,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["SELL", "BUY"], zero_division=0)
    imps = dict(sorted(zip(features, model.feature_importances_), key=lambda x: x[1], reverse=True))

    return model, acc, report, imps, X_test, y_test, y_pred


def predict_xgb(model, df: pd.DataFrame) -> dict:
    if model is None:
        return {"signal": "N/A", "confidence": 0, "probabilities": {}}

    features = get_feature_columns()
    row = df.dropna(subset=features)[features].iloc[[-1]]
    proba = model.predict_proba(row)[0]
    buy_p = float(proba[1]) if len(proba) > 1 else 0
    sell_p = float(proba[0])

    if buy_p > 0.6:
        sig, conf = "BUY", buy_p
    elif sell_p > 0.6:
        sig, conf = "SELL", sell_p
    else:
        sig, conf = "HOLD", max(buy_p, sell_p)

    return {
        "signal": sig,
        "confidence": round(conf * 100, 2),
        "probabilities": {"BUY": round(buy_p * 100, 2), "SELL": round(sell_p * 100, 2)},
    }
