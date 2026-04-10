"""
FastAPI Backend
----------------
RESTful API for the EQAA Pro system. Exposes endpoints for data
fetching, analysis, predictions, backtesting, and alerts.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timezone

from database.db import init_db, SessionLocal
from database.models import AnalysisLog, Alert
from data.fetcher import fetch_stock_data, get_stock_info, PERIOD_MAP
from features.indicators import compute_all_indicators, get_feature_columns
from models.rf_model import train_random_forest, predict_rf
from models.xgb_model import train_xgboost, predict_xgb, is_available as xgb_available
from models.ensemble import ensemble_predict
from analysis.explain import generate_explanation
from analysis.risk import classify_risk, calculate_levels
from analysis.backtest import backtest_model
from analysis.sentiment import get_sentiment_for_stock

# Initialize database
init_db()

app = FastAPI(title="EQAA Pro API", version="2.0.0",
              description="Explainable Quant AI Assistant - Production API")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Pydantic Models ─────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    ticker: str
    period: str = "1y"


class AnalyzeResponse(BaseModel):
    ticker: str
    stock_info: dict
    current_price: float
    rf_prediction: dict
    xgb_prediction: dict
    ensemble_prediction: dict
    explanation: dict
    risk: dict
    levels: dict
    sentiment: dict
    rf_accuracy: float
    xgb_accuracy: float


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"name": "EQAA Pro API", "version": "2.0.0", "status": "running"}


@app.get("/api/periods")
def get_periods():
    return PERIOD_MAP


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    ticker = req.ticker.upper().strip()
    period = req.period

    # Fetch & clean
    df = fetch_stock_data(ticker, period)
    if df.empty:
        raise HTTPException(404, f"No data for '{ticker}'. Check the ticker symbol.")

    info = get_stock_info(ticker)
    df = compute_all_indicators(df)
    price = float(df["Close"].iloc[-1])

    # Train models
    rf_model, rf_acc, _, rf_imps, *_ = train_random_forest(df)
    rf_pred = predict_rf(rf_model, df)

    xgb_model, xgb_acc, _, xgb_imps, *_ = train_xgboost(df) if xgb_available() else (None, 0, "", {}, None, None, None)
    xgb_pred = predict_xgb(xgb_model, df) if xgb_model else {"signal": "N/A", "confidence": 0, "probabilities": {"BUY": 0, "SELL": 0}}

    # Ensemble
    ens = ensemble_predict([rf_pred, xgb_pred], weights=[0.5, 0.5])

    # Explanation (use best model's importances)
    imps = rf_imps if rf_imps else xgb_imps
    expl = generate_explanation(ens["signal"], imps, df) if imps else {"summary": "N/A", "factors": [], "all_interpretations": []}

    # Risk & levels
    risk = classify_risk(df)
    levels = calculate_levels(price)

    # Sentiment
    sent = get_sentiment_for_stock(ticker)

    # Adjust confidence
    adj = sent["overall"]["confidence_adj"]
    ens["confidence"] = round(max(0, min(100, ens["confidence"] + adj)), 2)

    # Log to DB + check for alert
    try:
        db = SessionLocal()
        db.add(AnalysisLog(ticker=ticker, signal=ens["signal"], confidence=ens["confidence"],
                           risk_level=risk["level"], models_used="RF,XGB,ENS"))
        if ens["confidence"] > 70 and ens["signal"] in ("BUY", "SELL"):
            db.add(Alert(ticker=ticker, signal=ens["signal"], confidence=ens["confidence"],
                         message=f"Strong {ens['signal']} signal for {ticker} ({ens['confidence']}%)"))
        db.commit()
        db.close()
    except Exception:
        pass

    return AnalyzeResponse(
        ticker=ticker, stock_info=info, current_price=price,
        rf_prediction=rf_pred, xgb_prediction=xgb_pred, ensemble_prediction=ens,
        explanation=expl, risk=risk, levels=levels, sentiment=sent,
        rf_accuracy=round(rf_acc * 100, 2), xgb_accuracy=round(xgb_acc * 100, 2),
    )


@app.get("/api/backtest")
def run_backtest(ticker: str, period: str = "1y"):
    df = fetch_stock_data(ticker.upper(), period)
    if df.empty:
        raise HTTPException(404, "No data.")
    df = compute_all_indicators(df)
    model, *_ = train_random_forest(df)
    return backtest_model(model, df)


@app.get("/api/alerts")
def get_alerts(limit: int = Query(20, ge=1, le=100)):
    try:
        db = SessionLocal()
        alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(limit).all()
        db.close()
        return [{"id": a.id, "ticker": a.ticker, "signal": a.signal,
                 "confidence": a.confidence, "message": a.message,
                 "time": str(a.created_at)} for a in alerts]
    except Exception:
        return []


@app.get("/api/history")
def get_history(ticker: str = None, limit: int = Query(20, ge=1, le=100)):
    try:
        db = SessionLocal()
        q = db.query(AnalysisLog).order_by(AnalysisLog.created_at.desc())
        if ticker:
            q = q.filter(AnalysisLog.ticker == ticker.upper())
        rows = q.limit(limit).all()
        db.close()
        return [{"ticker": r.ticker, "signal": r.signal, "confidence": r.confidence,
                 "risk": r.risk_level, "time": str(r.created_at)} for r in rows]
    except Exception:
        return []
