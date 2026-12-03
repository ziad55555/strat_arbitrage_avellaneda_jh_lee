# Avellaneda–Lee Statistical Arbitrage

A daily research backtest inspired by Avellaneda & Lee (2010), *Statistical Arbitrage in the U.S. Equities Market*. Rolling PCA estimates common factors, and an Ornstein–Uhlenbeck model scores mean reversion in cumulative regression residuals. The portfolio can hedge estimated factor exposure and deducts a configurable turnover cost.

## Run

Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv run --locked python main.py --demo
uv run --locked python main.py --prices prices.csv --output results
uv run --locked python -m unittest discover -s tests
```

The demo uses seeded synthetic data; its performance is not market evidence. For your own data, provide one row per trading date with a `date` column (YYYY-MM-DD) and at least two columns of positive, complete daily prices (e.g. `date,asset_a,asset_b`). The default warm-up requires at least 254 price rows. Use adjusted or otherwise consistently constructed prices.

The CLI writes `summary.csv`, `equity.csv`, `weights.csv` and `diagnostics.csv`. Weights use data through date *t* and are scored against the next close-to-close return. This assumes rebalancing at the signal close; it is not an execution model.

Compare sizing with `--gross-sizing natural` (variable exposure) and `--gross-sizing target` (rescale toward a gross target, subject to position caps). The [original sizing note](comment_on_project.md) describes the motivating experiment, not a result reproduced by the demo.
