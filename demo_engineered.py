"""Competition 5: Engineered-features baseline that passes the overfitting test.

This is a stronger starting point than `demo.py`. It differs in four ways:

  1. Engineered features: rolling means and std of selected raw features,
     plus cross-sectional ranks of Feature.1 at multiple windows. Cross-
     sectional ranks are the load-bearing piece — they capture cross-
     sectional structure that's stable on real data but doesn't transfer
     to randomized labels, so they lift real-signal Sharpe AND reduce the
     shuffled-distribution variance the overfitting test compares against.
  2. Standard regression objective (`reg:squarederror`) instead of the
     custom cross-sectional-correlation objective. The custom objective in
     `demo.py` has a constant gradient and does not actually boost — each
     round adds the same target estimate, so increasing `n_rounds` does not
     improve fit. `reg:squarederror` performs real gradient boosting on
     residuals.
  3. Strong regularization sized to the full training set: shallow trees
     (`max_depth=2`), high `min_child_weight=200`, and only `n_rounds=50`.
     Caps the model's ability to memorize shuffled noise across the
     ~1M-row training matrix.
  4. Validated at the production overfitting-test setting (N=100 permutations).
     On the latest period's training slice this configuration produces real
     Sharpe ~0.0138 vs shuffled-95th ~0.0085, p~0.02, and trains in ~7s.
     The margin is ~2.5σ — clearly passing but not stretched. You should
     beat it.

Run:
  python runner.py demo_engineered.py
  python runner.py demo_engineered.py --full
"""

# /// script
# dependencies = [
#   "xgboost>=3.2.0",
# ]
# ///

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from data_loader import list_periods, load_period
from predictor import Predictor
from walkforward import walkforward_backtest

warnings.filterwarnings("ignore") # don't ignore when debugging

DATA_DIR = "data/train"
UNIVERSE = "small"


class EngineeredXGBoostPredictor(Predictor): # interface defined in predictor.py
    """XGBoost on engineered features, regularized to pass the overfitting test.

    The key design choices:
      1. Full-history training. The model sees every cumulative row in the
         period file rather than a recent-window slice. More diverse signal
         to learn from, at the cost of needing stronger regularization.
      2. Standard MSE objective. `reg:squarederror` performs real gradient
         boosting; the custom cross-sectional objective in `demo.py` has a
         constant gradient and does not actually boost.
      3. Strong regularization sized to ~1M training rows: `max_depth=2`,
         `min_child_weight=200`, `n_rounds=50`. Each individual lever caps
         a different memorization path — shallow trees can't fit
         high-order interactions, large `min_child_weight` kills
         small-leaf noise-fitting, fewer rounds limits total capacity.

    Feature engineering:
      - Raw Feature.1–6
      - Rolling mean of Feature.1 at windows {5, 20, 60}
      - Rolling std of Feature.1 at window 20
      - Rolling mean of Feature.5 at window 20
      - Rolling mean of Feature.6 at window 20
      - Cross-sectional rank of Feature.1 (instant + 5/20/60-period moving
        averages of Feature.1's rank), normalized to [-1, 1]

    Try richer features: longer/shorter windows, interaction terms,
    percent-change-of-rolling-mean, cross-sectional ranks of other
    features.
    """

    def __init__(self):
        self.model = None #trained model
        self.trained = False # flag to check if model is trained
        self.params = {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.05,
            "subsample": 0.8, # fraction of rows to sample for each tree
            "colsample_bytree": 0.8,
            "min_child_weight": 200, # minimum sum of hessian for a child node to be created : prevents overfitting on small samples
            "tree_method": "hist",
            "verbosity": 0,
        } 
        self.n_rounds = 50

    def _engineer(self, features: pd.DataFrame) -> pd.DataFrame:
        """Add rolling-stat and cross-sectional rank features alongside the raw ones."""
        tickers = features.columns.get_level_values(1).unique().tolist()
        f1 = features["Feature.1"] # 2D DataFrame (n_timestamps, n_tickers)
        f5 = features["Feature.5"]
        f6 = features["Feature.6"]

        n_t = f1.shape[1] # number of tickers
        def csrank(df): # cross-sectional rank of each row, normalized to [-1, 1]
            r = df.rank(axis=1, method="average")
            return (r - 0.5 * (n_t + 1)) / (0.5 * (n_t - 1))

        blocks = {f"Feature.{i}": features[f"Feature.{i}"] for i in range(1, 7)}
        blocks["F1_ma5"] = f1.rolling(5, min_periods=1).mean() # rolling mean of Feature.1 over a window of 5 timestamps
        blocks["F1_ma20"] = f1.rolling(20, min_periods=1).mean()
        blocks["F1_ma60"] = f1.rolling(60, min_periods=1).mean()
        blocks["F1_sd20"] = f1.rolling(20, min_periods=2).std().fillna(0.0)
        blocks["F5_ma20"] = f5.rolling(20, min_periods=1).mean()
        blocks["F6_ma20"] = f6.rolling(20, min_periods=1).mean()

        # Cross-sectional ranks of Feature.1 (instant + rolling means)
        blocks["F1_rank"] = csrank(f1)
        blocks["F1_ma5_rank"] = csrank(blocks["F1_ma5"])
        blocks["F1_ma20_rank"] = csrank(blocks["F1_ma20"])
        blocks["F1_ma60_rank"] = csrank(blocks["F1_ma60"])

        out = []
        for fname, df in blocks.items():
            df2 = df.copy()
            df2.columns = pd.MultiIndex.from_product([[fname], tickers])
            out.append(df2)
        combined = pd.concat(out, axis=1).sort_index(axis=1) # resulting column MultiIndex is (feature_name, ticker) 
        return combined.replace([np.inf, -np.inf], np.nan).fillna(0.0) 

    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        feats = self._engineer(features)
        self._n_assets = target.shape[1]

        X = feats.stack(level=1)
        y = target.stack()
        mask = ~(y.isna() | np.isinf(y))
        X = X.loc[mask]
        y = y.loc[mask]
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        dtrain = xgb.DMatrix(X.values, label=y.values)
        self.model = xgb.train(self.params, dtrain, num_boost_round=self.n_rounds)
        self.trained = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        assert self.trained, "Must call train() before predict()"
        feats = self._engineer(features)
        tickers = feats.columns.get_level_values(1).unique().tolist()
        n_assets = len(tickers)
        index = feats.index

        X = feats.stack(level=1)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw_preds = self.model.predict(xgb.DMatrix(X.values))

        pred_matrix = pd.DataFrame(
            raw_preds.reshape(-1, n_assets), index=index, columns=tickers,
        )
        pred_matrix = pred_matrix.sub(pred_matrix.mean(axis=1), axis=0)
        return pred_matrix.fillna(0.0)


if __name__ == "__main__":
    periods = list_periods(DATA_DIR, UNIVERSE)
    print(f"Available training periods: {len(periods)}")
    print(f"  First: {periods[0]},  Last: {periods[-1]}")

    print("\n" + "=" * 60)
    print("VALIDATION (latest period)")
    print("=" * 60)

    results = walkforward_backtest(
        EngineeredXGBoostPredictor,
        data_dir=DATA_DIR,
        universe=UNIVERSE,
        verbose=True,
    )

    print(f"\nValidation Sharpe: {results['sharpe']:.4f}")
    print(f"De-mean check: {'PASS' if results['demean_check'] else 'FAIL'}")
