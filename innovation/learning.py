"""
Learning Mode
--------------
Educational module that explains indicators, model decisions,
and trading concepts in simple, beginner-friendly language.
"""


INDICATOR_LESSONS = {
    "RSI": {
        "full_name": "Relative Strength Index",
        "what": "RSI measures how fast and how much a stock's price has been rising or falling recently.",
        "range": "0 to 100",
        "how_to_read": (
            "**Below 30** -- the stock may be *oversold* (fallen too much, might bounce back).\n\n"
            "**Above 70** -- the stock may be *overbought* (risen too much, might pull back).\n\n"
            "**30-70** -- neutral territory."
        ),
        "analogy": "Think of RSI like a rubber band. The further it stretches (above 70 or below 30), the more likely it snaps back.",
    },
    "MACD": {
        "full_name": "Moving Average Convergence Divergence",
        "what": "MACD tracks the relationship between two moving averages to spot trend changes.",
        "range": "Can be positive or negative",
        "how_to_read": (
            "**MACD > Signal line** -- bullish (upward trend starting).\n\n"
            "**MACD < Signal line** -- bearish (downward trend starting).\n\n"
            "**Histogram** shows the gap between them -- bigger bars = stronger trend."
        ),
        "analogy": "MACD is like a traffic light for trends. Green (positive) means go, red (negative) means stop.",
    },
    "Moving Averages": {
        "full_name": "Simple Moving Average (MA10, MA50, MA200)",
        "what": "A moving average smooths out price data by averaging the last N days of closing prices.",
        "range": "Same scale as the stock price",
        "how_to_read": (
            "**Price above MA** -- stock is in an uptrend relative to that period.\n\n"
            "**Price below MA** -- stock is in a downtrend.\n\n"
            "**MA10 crosses above MA50** (Golden Cross) -- strong bullish signal.\n\n"
            "**MA10 crosses below MA50** (Death Cross) -- strong bearish signal."
        ),
        "analogy": "Moving averages are like the average temperature for a season. A single hot day doesn't mean summer, but a rising average does.",
    },
    "Bollinger Bands": {
        "full_name": "Bollinger Bands (BB)",
        "what": "Bollinger Bands create an envelope around the price based on volatility. When volatility increases, the bands widen.",
        "range": "Upper band, middle band (MA20), lower band",
        "how_to_read": (
            "**Price near upper band** -- stock might be overextended (consider selling).\n\n"
            "**Price near lower band** -- stock might be undervalued (consider buying).\n\n"
            "**Bands squeezing** -- low volatility, big move may be coming."
        ),
        "analogy": "Think of Bollinger Bands like highway lanes. The price usually stays within the lanes; when it hits the edge, it often drifts back.",
    },
    "ATR": {
        "full_name": "Average True Range",
        "what": "ATR measures how much a stock typically moves in a single day (volatility).",
        "range": "Always positive, in the stock's price units",
        "how_to_read": (
            "**High ATR** -- the stock makes big daily moves (risky but opportunity-rich).\n\n"
            "**Low ATR** -- the stock is calm, moves little day-to-day.\n\n"
            "Use ATR to set stop-losses: e.g., stop at 2x ATR below entry."
        ),
        "analogy": "ATR tells you how bumpy the road is. A higher ATR = bumpier ride.",
    },
    "Volume": {
        "full_name": "Trading Volume & Volume Ratio",
        "what": "Volume is the number of shares traded. Volume Ratio compares today's volume to the 20-day average.",
        "range": "Always positive",
        "how_to_read": (
            "**High volume on price rise** -- strong buying interest (bullish).\n\n"
            "**High volume on price drop** -- strong selling pressure (bearish).\n\n"
            "**Low volume** -- less conviction behind the move, may reverse."
        ),
        "analogy": "Volume is like crowd noise at a football match. Louder cheering (high volume) means more conviction in the direction.",
    },
    "Stochastic": {
        "full_name": "Stochastic Oscillator (%K, %D)",
        "what": "Stochastic compares the closing price to its range over N days, showing where the price sits relative to recent highs and lows.",
        "range": "0 to 100",
        "how_to_read": (
            "**Above 80** -- overbought, price is near the top of its recent range.\n\n"
            "**Below 20** -- oversold, price is near the bottom.\n\n"
            "**%K crossing above %D** -- potential buy signal."
        ),
        "analogy": "Imagine a ball bouncing between a floor and ceiling. Stochastic tells you how close the ball is to each.",
    },
    "Volatility": {
        "full_name": "Annualised Volatility",
        "what": "Measures how wildly a stock's price swings over a year, expressed as a percentage.",
        "range": "0% to 100%+ (higher = more volatile)",
        "how_to_read": (
            "**< 15%** -- low volatility, stable stock.\n\n"
            "**15-30%** -- moderate, typical for large-cap stocks.\n\n"
            "**> 30%** -- high volatility, risky but potentially rewarding."
        ),
        "analogy": "Volatility is like the turbulence during a flight. Low volatility = smooth; high = fasten your seatbelt.",
    },
}


CONCEPT_LESSONS = {
    "BUY / SELL / HOLD": {
        "what": "These are the three possible recommendations from the AI model.",
        "detail": (
            "**BUY** -- the model predicts the price will go UP tomorrow.\n\n"
            "**SELL** -- the model predicts the price will go DOWN.\n\n"
            "**HOLD** -- the model is not confident enough in either direction. Wait for a clearer signal."
        ),
    },
    "Confidence Score": {
        "what": "How sure the AI model is about its prediction, expressed as a percentage.",
        "detail": (
            "**> 70%** -- strong signal, higher chance of being correct.\n\n"
            "**50-70%** -- moderate signal, use with caution.\n\n"
            "**< 50%** -- weak signal, treated as HOLD."
        ),
    },
    "Stop-Loss": {
        "what": "A pre-set price level where you automatically sell to limit losses.",
        "detail": (
            "Example: You buy at $100 and set a stop-loss at $97 (3%).\n"
            "If the price drops to $97, you sell automatically -- losing 3% instead of potentially more.\n\n"
            "**Rule of thumb:** Never risk more than 2-5% per trade."
        ),
    },
    "Sharpe Ratio": {
        "what": "Measures return per unit of risk. Higher is better.",
        "detail": (
            "**> 1.0** -- good risk-adjusted returns.\n\n"
            "**> 2.0** -- excellent.\n\n"
            "**< 0** -- you're losing money on a risk-adjusted basis."
        ),
    },
    "Backtesting": {
        "what": "Testing a strategy on historical data to see how it would have performed.",
        "detail": (
            "If the AI said BUY on past dates, we check whether the price actually went up.\n"
            "This gives us accuracy, profit/loss, and confidence that the strategy works.\n\n"
            "**Warning:** Past performance does not guarantee future results."
        ),
    },
    "Ensemble Model": {
        "what": "Combining predictions from multiple AI models to get a more reliable answer.",
        "detail": (
            "Like asking 3 doctors for an opinion instead of 1.\n"
            "If Random Forest says BUY, XGBoost says BUY, and LSTM says HOLD,\n"
            "the ensemble weighs all three and gives a combined verdict."
        ),
    },
}


def get_indicator_lesson(name: str) -> dict | None:
    return INDICATOR_LESSONS.get(name)


def get_concept_lesson(name: str) -> dict | None:
    return CONCEPT_LESSONS.get(name)


def get_all_indicator_names() -> list[str]:
    return list(INDICATOR_LESSONS.keys())


def get_all_concept_names() -> list[str]:
    return list(CONCEPT_LESSONS.keys())
