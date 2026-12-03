import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_backtest
from config import StrategyConfig
from main import read_prices, synthetic_prices
from pca_factors import select_number_of_factors


class BacktestTest(unittest.TestCase):
    def config(self):
        return StrategyConfig(pca_window=45, regression_window=35, ou_window=20,
                              n_factors_fixed=2, min_assets=2, slippage=0.0005)

    def test_demo_cli_and_csv_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            replay = Path(tmp) / "replay"
            price_file = Path(tmp) / "prices.csv"
            synthetic_prices().to_csv(price_file)
            for args, dest in [(["--demo"], out), (["--prices", str(price_file)], replay)]:
                proc = subprocess.run(
                    [sys.executable, "main.py", *args, "--output", str(dest)],
                    check=True, capture_output=True, text=True,
                )
                self.assertIn("CSV reports", proc.stdout)
                self.assertEqual({p.name for p in dest.glob("*.csv")},
                                 {"summary.csv", "equity.csv", "weights.csv", "diagnostics.csv"})
            summary = pd.read_csv(out / "summary.csv", index_col="metric")["performance"]
            self.assertGreater(summary.loc["nb_trades"], 0)
            for file in ("summary.csv", "equity.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(out / file), pd.read_csv(replay / file))

    def test_next_day_returns_and_cost_accounting(self):
        prices = synthetic_prices(days=100)
        cfg = self.config()
        result = run_backtest(prices, cfg)
        self.assertGreater(result.total_trade_count, 0)
        dates = result.daily_returns.index
        self.assertTrue(result.weights_history.index.equals(dates.shift(-1, freq="B")))
        gross = (result.weights_history.to_numpy() * prices.pct_change().loc[dates].to_numpy()).sum(axis=1)
        np.testing.assert_allclose(result.daily_returns, gross - cfg.slippage * result.turnover)
        np.testing.assert_allclose(result.equity_curve.iloc[1:],
                                   cfg.initial_capital * (1 + result.daily_returns).cumprod())

    def test_future_prices_do_not_change_prior_weights(self):
        prices = synthetic_prices(days=95)
        cfg = self.config()
        changed = prices.copy()
        changed.iloc[75:, 0] *= 1.1
        original = run_backtest(prices, cfg)
        revised = run_backtest(changed, cfg)
        cutoff = prices.index[74]
        pd.testing.assert_frame_equal(original.weights_history.loc[:cutoff],
                                      revised.weights_history.loc[:cutoff])

    def test_constant_prices_leave_the_portfolio_flat(self):
        prices = synthetic_prices(days=60)
        prices.loc[:, :] = 100
        result = run_backtest(prices, self.config())
        self.assertTrue((result.daily_returns == 0).all())
        self.assertEqual(result.total_trade_count, 0)

    def test_pca_keeps_a_residual_direction(self):
        spectrum = np.array([3.0, 0.9, 0.1])
        self.assertEqual(select_number_of_factors(spectrum, n_factors_fixed=15), 2)
        self.assertEqual(select_number_of_factors(spectrum, mode="variance",
                                                 explained_variance_target=1.0), 2)

    def test_csv_rejects_missing_price(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prices.csv"
            path.write_text("date,A,B\n2020-01-01,100,\n")
            with self.assertRaisesRegex(ValueError, "no missing values"):
                read_prices(path)


if __name__ == "__main__":
    unittest.main()
