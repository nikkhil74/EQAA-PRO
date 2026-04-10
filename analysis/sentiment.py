"""
Sentiment Analysis Engine
---------------------------
Financial news sentiment using VADER. Uses mock headlines
(replace with a real API in production).
"""

import random
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_TEMPLATES = {
    "positive": [
        "{t} reports strong quarterly earnings, beating analyst expectations",
        "{t} announces major expansion plans, stock surges",
        "Analysts upgrade {t} to 'Strong Buy' citing growth potential",
        "{t} secures major contract worth billions",
        "{t} launches innovative product line to strong market reception",
        "Institutional investors increase holdings in {t}",
        "{t} revenue growth exceeds market expectations",
        "{t} board approves increased dividend payout",
    ],
    "negative": [
        "{t} faces regulatory scrutiny, stock dips",
        "{t} misses quarterly revenue targets, shares fall",
        "Analysts downgrade {t} amid market concerns",
        "{t} announces layoffs amid restructuring",
        "{t} faces lawsuit over compliance issues",
        "Major investor reduces stake in {t}",
        "{t} warns of slowing growth in upcoming quarters",
        "{t} supply chain disruptions impact production",
    ],
    "neutral": [
        "{t} maintains steady performance in current quarter",
        "{t} CEO speaks at industry conference",
        "{t} announces board member changes",
        "{t} to present at upcoming investor day",
        "Market analysts maintain 'Hold' rating on {t}",
        "{t} releases annual sustainability report",
    ],
}


def get_mock_news(ticker: str, n: int = 8) -> list[dict]:
    all_hl = []
    for cat, tmpls in _TEMPLATES.items():
        for tmpl in tmpls:
            all_hl.append(tmpl.format(t=ticker))
    rng = random.Random(hash(ticker) % 2**31)
    chosen = rng.sample(all_hl, min(n, len(all_hl)))
    sources = ["Reuters", "Bloomberg", "CNBC", "MarketWatch", "Economic Times"]
    return [
        {"headline": h, "date": (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"),
         "source": rng.choice(sources)}
        for i, h in enumerate(chosen)
    ]


def analyze_sentiment(articles: list[dict]) -> list[dict]:
    analyzer = SentimentIntensityAnalyzer()
    out = []
    for a in articles:
        sc = analyzer.polarity_scores(a["headline"])
        comp = sc["compound"]
        label = "Positive" if comp >= 0.05 else ("Negative" if comp <= -0.05 else "Neutral")
        color = "green" if label == "Positive" else ("red" if label == "Negative" else "gray")
        out.append({**a, "compound": round(comp, 3), "sentiment": label, "color": color})
    return out


def get_overall_sentiment(results: list[dict]) -> dict:
    if not results:
        return {"score": 0, "label": "Neutral", "color": "gray",
                "pos": 0, "neg": 0, "neu": 0, "confidence_adj": 0}

    avg = sum(r["compound"] for r in results) / len(results)
    pos = sum(1 for r in results if r["sentiment"] == "Positive")
    neg = sum(1 for r in results if r["sentiment"] == "Negative")
    neu = sum(1 for r in results if r["sentiment"] == "Neutral")

    label = "Bullish" if avg >= 0.1 else ("Bearish" if avg <= -0.1 else "Neutral")
    color = "green" if label == "Bullish" else ("red" if label == "Bearish" else "gray")

    return {"score": round(avg, 3), "label": label, "color": color,
            "pos": pos, "neg": neg, "neu": neu, "confidence_adj": round(avg * 10, 2)}


def get_sentiment_for_stock(ticker: str) -> dict:
    articles = get_mock_news(ticker)
    analyzed = analyze_sentiment(articles)
    overall = get_overall_sentiment(analyzed)
    return {"articles": analyzed, "overall": overall}
