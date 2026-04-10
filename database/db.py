"""
Database Engine & Session Management
--------------------------------------
SQLite database with SQLAlchemy ORM for persisting stock data,
model results, user preferences, and alerts.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "instance")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "eqaa.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def init_db():
    """Create all database tables."""
    from database.models import StockCache, AnalysisLog, Alert  # noqa: F401
    Base.metadata.create_all(bind=engine)


def get_db():
    """Yield a database session, auto-closing on exit."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
