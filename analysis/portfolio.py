"""
Portfolio Optimization (Modern Portfolio Theory)
--------------------------------------------------
Finds the efficient frontier and optimal allocation for a set
of stocks using mean-variance optimization.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize_portfolio(returns_dict: dict[str, pd.Series], budget: float = 100_000,
                       risk_free_rate: float = 0.02) -> dict:
    """
    Compute the optimal portfolio allocation using MPT.

    Args:
        returns_dict: {ticker: pd.Series of daily returns}
        budget: Total investment amount
        risk_free_rate: Annual risk-free rate

    Returns:
        Dict with weights, expected return, volatility, sharpe, and dollar allocation.
    """
    tickers = list(returns_dict.keys())
    if len(tickers) < 2:
        # With a single stock, 100% allocation
        if tickers:
            return {
                "weights": {tickers[0]: 1.0},
                "allocation": {tickers[0]: budget},
                "expected_return": 0, "volatility": 0, "sharpe": 0,
            }
        return {"weights": {}, "allocation": {}, "expected_return": 0, "volatility": 0, "sharpe": 0}

    # Align all return series to common dates
    df = pd.DataFrame(returns_dict).dropna()
    if len(df) < 30:
        equal = 1.0 / len(tickers)
        w = {t: round(equal, 4) for t in tickers}
        return {"weights": w, "allocation": {t: round(budget * equal, 2) for t in tickers},
                "expected_return": 0, "volatility": 0, "sharpe": 0}

    mean_ret = df.mean() * 252        # annualized
    cov = df.cov() * 252              # annualized

    n = len(tickers)

    def neg_sharpe(w):
        port_ret = np.dot(w, mean_ret)
        port_vol = np.sqrt(np.dot(w, np.dot(cov, w)))
        return -(port_ret - risk_free_rate) / port_vol if port_vol > 0 else 0

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0)] * n
    init = np.array([1.0 / n] * n)

    result = minimize(neg_sharpe, init, method="SLSQP", bounds=bounds, constraints=constraints)

    if not result.success:
        w_opt = init
    else:
        w_opt = result.x

    port_ret = float(np.dot(w_opt, mean_ret))
    port_vol = float(np.sqrt(np.dot(w_opt, np.dot(cov, w_opt))))
    sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 0 else 0

    weights = {t: round(float(w_opt[i]), 4) for i, t in enumerate(tickers)}
    allocation = {t: round(float(w_opt[i]) * budget, 2) for i, t in enumerate(tickers)}

    return {
        "weights": weights,
        "allocation": allocation,
        "expected_return": round(port_ret * 100, 2),
        "volatility": round(port_vol * 100, 2),
        "sharpe": round(sharpe, 2),
    }


def compute_efficient_frontier(returns_dict: dict[str, pd.Series], n_points: int = 50) -> dict:
    """
    Generate efficient frontier curve data.

    Returns:
        {"returns": [...], "volatilities": [...], "sharpe_ratios": [...]}
    """
    tickers = list(returns_dict.keys())
    if len(tickers) < 2:
        return {"returns": [], "volatilities": [], "sharpe_ratios": []}

    df = pd.DataFrame(returns_dict).dropna()
    if len(df) < 30:
        return {"returns": [], "volatilities": [], "sharpe_ratios": []}

    mean_ret = df.mean() * 252
    cov = df.cov() * 252
    n = len(tickers)

    frontier_ret, frontier_vol, frontier_sr = [], [], []

    for _ in range(n_points):
        w = np.random.dirichlet(np.ones(n))
        ret = np.dot(w, mean_ret)
        vol = np.sqrt(np.dot(w, np.dot(cov, w)))
        sr = ret / vol if vol > 0 else 0
        frontier_ret.append(round(ret * 100, 2))
        frontier_vol.append(round(vol * 100, 2))
        frontier_sr.append(round(sr, 2))

    return {"returns": frontier_ret, "volatilities": frontier_vol, "sharpe_ratios": frontier_sr}
