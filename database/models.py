"""
Database ORM Models
--------------------
Defines tables for caching stock data, logging analysis results,
and storing alert history.
"""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON
from database.db import Base


class StockCache(Base):
    """Cache for fetched stock OHLCV data to reduce API calls."""
    __tablename__ = "stock_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    period = Column(String(10), nullable=False)
    data_json = Column(Text, nullable=False)
    fetched_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def is_stale(self, max_age_minutes: int = 15) -> bool:
        if self.fetched_at is None:
            return True
        now = datetime.now(timezone.utc)
        fetched = self.fetched_at.replace(tzinfo=timezone.utc) if self.fetched_at.tzinfo is None else self.fetched_at
        age = (now - fetched).total_seconds() / 60
        return age > max_age_minutes


class AnalysisLog(Base):
    """Log of analysis runs for history tracking."""
    __tablename__ = "analysis_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    signal = Column(String(10))
    confidence = Column(Float)
    risk_level = Column(String(10))
    models_used = Column(String(100))
    details_json = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Alert(Base):
    """Stored alerts for strong signals."""
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    signal = Column(String(10), nullable=False)
    confidence = Column(Float)
    message = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    acknowledged = Column(Integer, default=0)
