#!/usr/bin/env python3
# portfolio_opt.py — Markowitz Portfolio Optimization
import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

TRADING_DAYS = 252

@dataclass
class PortfolioResult:
    weights: np.ndarray
    mu_p: float
    sigma_p: float
    sharpe: float

def fetch_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data
    prices = prices.dropna(how='all')
    return prices

def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how='any')

def annualized_mu_cov(returns: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    mu_daily = returns.mean().values  # vector
    cov_daily = returns.cov().values  # matrix
    mu_annual = mu_daily * TRADING_DAYS
    cov_annual = cov_daily * TRADING_DAYS
    return mu_annual, cov_annual

def portfolio_metrics(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> Tuple[float, float, float]:
    mu_p = float(weights @ mu)
    var_p = float(weights @ cov @ weights)
    sigma_p = math.sqrt(max(var_p, 0.0))
    sharpe = (mu_p - rf) / sigma_p if sigma_p > 0 else -np.inf
    return mu_p, sigma_p, sharpe

def optimize_max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float, allow_short: bool) -> PortfolioResult:
    n = len(mu)
    x0 = np.ones(n) / n
    bounds = None if allow_short else [(0.0, 1.0)] * n

    def neg_sharpe(w):
        _, s, sh = portfolio_metrics(w, mu, cov, rf)
        return -sh

    cons = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
    )

    res = minimize(neg_sharpe, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 200})
    w = res.x
    mu_p, sigma_p, sh = portfolio_metrics(w, mu, cov, rf)
    return PortfolioResult(w, mu_p, sigma_p, sh)

def optimize_min_variance(mu: np.ndarray, cov: np.ndarray, allow_short: bool) -> PortfolioResult:
    n = len(mu)
    x0 = np.ones(n) / n
    bounds = None if allow_short else [(0.0, 1.0)] * n

    def variance(w):
        return float(w @ cov @ w)

    cons = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
    )

    res = minimize(variance, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 200})
    w = res.x
    mu_p = float(w @ mu)
    sigma_p = math.sqrt(max(float(w @ cov @ w), 0.0))
    sh = (mu_p) / sigma_p if sigma_p > 0 else -np.inf
    return PortfolioResult(w, mu_p, sigma_p, sh)

def efficient_frontier(mu: np.ndarray, cov: np.ndarray, allow_short: bool, points: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    n = len(mu)
    bounds = None if allow_short else [(0.0, 1.0)] * n
    target_returns = np.linspace(min(mu)*0.8, max(mu)*1.2, points)
    sigmas = []

    for target in target_returns:
        def objective(w):
            return float(w @ cov @ w)

        cons = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            {'type': 'eq', 'fun': lambda w, t=target: float(w @ mu) - t},
        )
        x0 = np.ones(n) / n
        res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 400})
        if not res.success:
            sigmas.append(np.nan)
        else:
            sigma = math.sqrt(max(float(res.x @ cov @ res.x), 0.0))
            sigmas.append(sigma)

    return target_returns, np.array(sigmas)

def plot_frontier(mu: np.ndarray, cov: np.ndarray, rf: float, ef_mu: np.ndarray, ef_sigma: np.ndarray, res_max: PortfolioResult, res_min: PortfolioResult, tickers: List[str], outpath: str):
    if plt is None:
        print("matplotlib yüklenemedi; grafik çizilmeyecek.")
        return

    fig = plt.figure(figsize=(8,6))
    # Varlıkların risk-getiri noktaları
    asset_sigma = np.sqrt(np.diag(cov))
    plt.scatter(asset_sigma, mu, label="Assets", alpha=0.7)

    # Etkin sınır
    plt.plot(ef_sigma, ef_mu, linewidth=2, label="Efficient Frontier")

    # Max Sharpe ve Min Variance noktaları
    plt.scatter([res_max.sigma_p], [res_max.mu_p], marker="*", s=200, label="Max Sharpe")
    plt.scatter([res_min.sigma_p], [res_min.mu_p], marker="D", s=100, label="Min Variance")

    # Risksiz faiz çizgisi (Capital Market Line)
    cml_x = np.linspace(0, max(ef_sigma[~np.isnan(ef_sigma)])*1.1, 50)
    cml_y = rf + res_max.sharpe * cml_x
    plt.plot(cml_x, cml_y, linestyle="--", label="CML")

    for i, t in enumerate(tickers):
        plt.annotate(t, (asset_sigma[i], mu[i]))

    plt.xlabel("Volatility (σ, annualized)")
    plt.ylabel("Expected Return (μ, annualized)")
    plt.title("Markowitz Efficient Frontier")
    plt.legend()
    plt.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)

def save_weights_csv(weights: np.ndarray, tickers: List[str], path: str):
    df = pd.DataFrame({"Ticker": tickers, "Weight": weights})
    df.to_csv(path, index=False)

def main():
    ap = argparse.ArgumentParser(description="Markowitz Portfolio Optimization")
    ap.add_argument("--tickers", nargs="+", required=True, help="Symbols separated by space")
    ap.add_argument("--start", type=str, required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", type=str, required=True, help="YYYY-MM-DD")
    ap.add_argument("--rf", type=float, default=0.02, help="Annual risk-free rate")
    ap.add_argument("--allow-short", action="store_true", help="Allow short selling")
    ap.add_argument("--plot", action="store_true", help="Draw efficient frontier")
    ap.add_argument("--save-returns", action="store_true", help="Save return series to CSV")
    args = ap.parse_args()

    os.makedirs("out", exist_ok=True)

    tickers = args.tickers
    print(f"Downloading prices for: {', '.join(tickers)}")
    prices = fetch_prices(tickers, args.start, args.end)
    if prices.isna().all().all():
        raise SystemExit("No price data downloaded. Check tickers and dates.")

    rets = daily_returns(prices)
    if args.save_returns:
        rets.to_csv("out/daily_returns.csv")

    mu, cov = annualized_mu_cov(rets)

    res_max = optimize_max_sharpe(mu, cov, args.rf, args.allow_short)
    res_min = optimize_min_variance(mu, cov, args.allow_short)

    # Efficient frontier
    ef_mu, ef_sigma = efficient_frontier(mu, cov, args.allow_short, points=60)

    # Save outputs
    save_weights_csv(res_max.weights, tickers, "out/weights_max_sharpe.csv")
    save_weights_csv(res_min.weights, tickers, "out/weights_min_variance.csv")

    summary = {
        "tickers": tickers,
        "start": args.start,
        "end": args.end,
        "risk_free_rate": args.rf,
        "max_sharpe": {
            "mu": res_max.mu_p,
            "sigma": res_max.sigma_p,
            "sharpe": res_max.sharpe,
        },
        "min_variance": {
            "mu": res_min.mu_p,
            "sigma": res_min.sigma_p,
            "sharpe": res_min.sharpe,
        },
    }
    with open("out/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if args.plot:
        plot_frontier(mu, cov, args.rf, ef_mu, ef_sigma, res_max, res_min, tickers, "out/efficient_frontier.png")

    print("Done. See out/ folder for results.")

if __name__ == "__main__":
    main()
