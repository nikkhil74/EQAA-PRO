"""
LSTM Deep Learning Model
--------------------------
Sequence-based neural network for stock direction prediction.
Uses past N days of features to predict next-day movement.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from features.indicators import get_feature_columns

SEQ_LEN = 15

_TF_AVAILABLE = True
try:
    import tensorflow as tf
except ImportError:
    _TF_AVAILABLE = False


def is_available() -> bool:
    return _TF_AVAILABLE


def _prepare_sequences(df: pd.DataFrame, seq_len: int = SEQ_LEN):
    features = get_feature_columns()
    df_c = df.dropna(subset=features).copy()

    if len(df_c) < seq_len + 30:
        return None, None, None, None, None, None

    df_c["Target"] = (df_c["Close"].shift(-1) > df_c["Close"]).astype(int)
    df_c = df_c.dropna()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df_c[features])
    targets = df_c["Target"].values

    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i - seq_len:i])
        y.append(targets[i])

    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.8)
    return X[:split], X[split:], y[:split], y[split:], scaler, features


def _build_model(input_shape):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization

    m = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        BatchNormalization(),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        BatchNormalization(),
        Dense(16, activation="relu"),
        Dropout(0.1),
        Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
    return m


def train_lstm(df: pd.DataFrame, epochs: int = 30, batch_size: int = 32):
    """
    Returns:
        (model, accuracy, history, scaler, feature_names) or Nones.
    """
    if not _TF_AVAILABLE:
        return None, 0, None, None, None

    data = _prepare_sequences(df)
    X_train, X_test, y_train, y_test, scaler, features = data
    if X_train is None:
        return None, 0, None, None, None

    model = _build_model((X_train.shape[1], X_train.shape[2]))
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                        validation_data=(X_test, y_test), verbose=0)
    _, acc = model.evaluate(X_test, y_test, verbose=0)
    return model, acc, history, scaler, features


def predict_lstm(model, df: pd.DataFrame, scaler, features: list, seq_len: int = SEQ_LEN) -> dict:
    if model is None or scaler is None:
        return {"signal": "N/A", "confidence": 0, "probabilities": {}}

    df_c = df.dropna(subset=features)
    if len(df_c) < seq_len:
        return {"signal": "N/A", "confidence": 0, "probabilities": {}}

    scaled = scaler.transform(df_c[features].iloc[-seq_len:])
    prob = float(model.predict(np.array([scaled]), verbose=0)[0][0])
    buy_p, sell_p = prob, 1 - prob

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
