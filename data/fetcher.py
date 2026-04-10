"""
Data Fetcher with Caching
---------------------------
Fetches OHLCV stock data from Yahoo Finance with a database-backed
cache layer. Handles missing values and outliers.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from database.db import SessionLocal
from database.models import StockCache

PERIOD_MAP = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
}

CACHE_TTL_MINUTES = 15


def fetch_stock_data(ticker: str, period: str = "1y", use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch OHLCV data with database-backed caching.

    Args:
        ticker: Stock symbol (e.g. AAPL, RELIANCE.NS)
        period: yfinance period string
        use_cache: Whether to check cache first

    Returns:
        Cleaned DataFrame with OHLCV columns, or empty DataFrame on failure.
    """
    if use_cache:
        cached = _get_from_cache(ticker, period)
        if cached is not None:
            return cached

    df = _fetch_from_yfinance(ticker, period)
    if df.empty:
        return df

    df = _clean_data(df)

    if use_cache and not df.empty:
        _save_to_cache(ticker, period, df)

    return df


def _fetch_from_yfinance(ticker: str, period: str) -> pd.DataFrame:
    """Fetch raw data from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            return pd.DataFrame()
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        return df
    except Exception:
        return pd.DataFrame()


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and outlier detection."""
    df = df.copy()
    # Forward-fill then back-fill small gaps
    df = df.ffill().bfill()
    # Drop rows still missing
    df = df.dropna()

    # Outlier capping: clip values beyond 5 rolling standard deviations
    for col in ["Open", "High", "Low", "Close"]:
        if col in df.columns:
            rolling_mean = df[col].rolling(20, min_periods=1).mean()
            rolling_std = df[col].rolling(20, min_periods=1).std().fillna(0)
            upper = rolling_mean + 5 * rolling_std
            lower = rolling_mean - 5 * rolling_std
            df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def _get_from_cache(ticker: str, period: str) -> pd.DataFrame | None:
    """Retrieve data from the SQLite cache if fresh enough."""
    try:
        db = SessionLocal()
        entry = (
            db.query(StockCache)
            .filter(StockCache.ticker == ticker, StockCache.period == period)
            .order_by(StockCache.fetched_at.desc())
            .first()
        )
        db.close()
        if entry and not entry.is_stale(CACHE_TTL_MINUTES):
            df = pd.read_json(entry.data_json, orient="split")
            df.index = pd.to_datetime(df.index)
            return df
    except Exception:
        pass
    return None


def _save_to_cache(ticker: str, period: str, df: pd.DataFrame):
    """Store fetched data in the SQLite cache."""
    try:
        db = SessionLocal()
        # Remove old cache entries for this ticker+period
        db.query(StockCache).filter(
            StockCache.ticker == ticker, StockCache.period == period
        ).delete()
        entry = StockCache(
            ticker=ticker,
            period=period,
            data_json=df.to_json(orient="split", date_format="iso"),
            fetched_at=datetime.now(timezone.utc),
        )
        db.add(entry)
        db.commit()
        db.close()
    except Exception:
        pass


def get_stock_info(ticker: str) -> dict:
    """Fetch basic info about a stock."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "name": info.get("shortName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
        }
    except Exception:
        return {"name": ticker, "currency": "USD"}


def fetch_multiple_stocks(tickers: list, period: str = "1y") -> dict:
    """Fetch data for multiple tickers."""
    results = {}
    for t in tickers:
        df = fetch_stock_data(t, period)
        if not df.empty:
            results[t] = df
    return results
