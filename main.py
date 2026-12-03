"""Run the Avellaneda–Lee-inspired research backtest from a CSV or demo."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_backtest
from config import StrategyConfig
from performance import summarize_backtest


def synthetic_prices(seed: int = 42, days: int = 360, assets: int = 12) -> pd.DataFrame:
    """Simulate a common factor and asset-specific mean-reverting log spreads."""
    rng = np.random.default_rng(seed)
    factor = np.cumsum(rng.normal(0.0, 0.008, size=days))
    beta = rng.uniform(0.7, 1.3, size=assets)
    spreads = np.zeros((days, assets))
    shocks = rng.normal(0.0, 0.004, size=spreads.shape)
    for t in range(1, days):
        spreads[t] = 0.85 * spreads[t - 1] + shocks[t]
    return pd.DataFrame(
        100.0 * np.exp(factor[:, None] * beta + spreads),
        index=pd.bdate_range("2020-01-01", periods=days, name="date"),
        columns=[f"asset_{i + 1:02d}" for i in range(assets)],
    )


def read_prices(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path, dtype={"date": "string"})
    if "date" not in prices:
        raise ValueError("CSV must have a 'date' column (YYYY-MM-DD)")
    dates = pd.to_datetime(prices.pop("date"), format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Dates must be present and unique")
    if prices.empty or prices.shape[1] < 2:
        raise ValueError("CSV needs at least two asset columns and non-empty rows")
    prices = prices.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(prices.to_numpy(dtype=float)).all() or (prices <= 0).any().any():
        raise ValueError("Prices must be finite and strictly positive; no missing values")
    prices.index = pd.DatetimeIndex(dates, name="date")
    return prices.sort_index()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use seeded synthetic prices")
    source.add_argument("--prices", type=Path, help="wide daily price CSV")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--factors", type=int, default=1, help="maximum PCA factors")
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--gross-sizing", choices=["natural", "target"], default="natural")
    args = parser.parse_args(argv)
    if not np.isfinite(args.slippage_bps) or args.slippage_bps < 0:
        parser.error("--slippage-bps must be finite and non-negative")

    try:
        prices = synthetic_prices() if args.demo else read_prices(args.prices)
        cfg = StrategyConfig(
            n_factors_fixed=args.factors,
            min_assets=2,
            slippage=args.slippage_bps / 10_000,
            gross_sizing_mode=args.gross_sizing,
        )
        result = run_backtest(prices, cfg)
        summary = summarize_backtest(
            result.equity_curve, result.daily_returns, result.turnover, result.total_trade_count
        )
        args.output.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output / "summary.csv", header=True, index_label="metric")
        pd.concat(
            [result.equity_curve.rename("equity"), result.daily_returns.rename("net_return")],
            axis=1,
        ).to_csv(args.output / "equity.csv", index_label="date")
        result.weights_history.to_csv(args.output / "weights.csv", index_label="decision_date")
        result.diagnostics.to_csv(args.output / "diagnostics.csv", index_label="decision_date")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Synthetic demo (not real-market results)" if args.demo else "Backtest on supplied prices")
    print(summary.to_string(float_format=lambda value: f"{value:.6g}"))
    print(f"CSV reports: {args.output}")


if __name__ == "__main__":
    main()
