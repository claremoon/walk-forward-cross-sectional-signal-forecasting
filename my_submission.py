"""Competition 5: My Walk-Forward Cross-Sectional Signal

This is a template based on demo_engineered.py with improvements.
Modify the _engineer() method to add your own features.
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

from predictor import Predictor

warnings.filterwarnings("ignore")


class MyXGBoostPredictor(Predictor):
    """XGBoost predictor with engineered features.
    
    Start here and modify:
    1. _engineer() - add more/different features
    2. params - tune regularization
    3. n_rounds - number of boosting rounds
    """

    def __init__(self):
        self.model = None
        self.trained = False
        self.params = {
            "objective": "reg:squarederror",  # Standard MSE (NOT custom objective)
            "max_depth": 2,                    # Shallow to avoid overfitting
            "eta": 0.05,                       # Learning rate
            "subsample": 0.8,                  # Row subsampling
            "colsample_bytree": 0.8,           # Column subsampling
            "min_child_weight": 200,           # High = more regularization
            "tree_method": "hist",
            "verbosity": 0,
        }
        self.n_rounds = 50  # Boosting rounds

    def _engineer(self, features: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering: add rolling stats and cross-sectional ranks.
        
        INPUT: features shape (timestamps, (features, tickers))
        OUTPUT: engineered features with MultiIndex (feature_name, ticker)
        
        TODO: Add your own feature ideas here!
        """
        tickers = features.columns.get_level_values(1).unique().tolist()
        f1 = features["Feature.1"]
        f5 = features["Feature.5"]
        f6 = features["Feature.6"]
        
        n_t = f1.shape[1]
        def csrank(df):
            """Convert to cross-sectional rank [-1, 1]"""
            r = df.rank(axis=1, method="average")
            return (r - 0.5 * (n_t + 1)) / (0.5 * (n_t - 1))
        
        # Start with raw features
        blocks = {f"Feature.{i}": features[f"Feature.{i}"] for i in range(1, 7)}
        
        # Add rolling statistics on Feature.1
        blocks["F1_ma5"] = f1.rolling(5, min_periods=1).mean()
        blocks["F1_ma20"] = f1.rolling(20, min_periods=1).mean()
        blocks["F1_ma60"] = f1.rolling(60, min_periods=1).mean()
        blocks["F1_sd20"] = f1.rolling(20, min_periods=2).std().fillna(0.0)
        
        # Add rolling statistics on other features (try adding more!)
        blocks["F5_ma20"] = f5.rolling(20, min_periods=1).mean()
        blocks["F6_ma20"] = f6.rolling(20, min_periods=1).mean()
        
        # Add cross-sectional ranks (these are load-bearing for passing overfitting test)
        blocks["F1_rank"] = csrank(f1)
        blocks["F1_ma5_rank"] = csrank(blocks["F1_ma5"])
        blocks["F1_ma20_rank"] = csrank(blocks["F1_ma20"])
        blocks["F1_ma60_rank"] = csrank(blocks["F1_ma60"])
        
        # ===== YOUR FEATURE IDEAS HERE =====
        # Try adding:
        # - blocks["F1_ma10"] = f1.rolling(10, min_periods=1).mean()
        # - blocks["F5_rank"] = csrank(f5)
        # - blocks["momentum"] = (f1 - f1.rolling(5).mean()) / (f1.rolling(20).std() + 1e-6)
        # - etc.
        
        # Convert to MultiIndex format
        out = []
        for fname, df in blocks.items():
            df2 = df.copy()
            df2.columns = pd.MultiIndex.from_product([[fname], tickers])
            out.append(df2)
        
        combined = pd.concat(out, axis=1).sort_index(axis=1)
        return combined.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """Train XGBoost model on engineered features."""
        # Engineer the features
        feats = self._engineer(features)
        self._n_assets = target.shape[1]
        
        # Stack to (row, column) format for XGBoost
        X = feats.stack(level=1)
        y = target.stack()
        
        # Remove NaN/inf
        mask = ~(y.isna() | np.isinf(y))
        X = X.loc[mask]
        y = y.loc[mask]
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        
        # Train
        dtrain = xgb.DMatrix(X.values, label=y.values)
        self.model = xgb.train(self.params, dtrain, num_boost_round=self.n_rounds)
        self.trained = True
    
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict and return de-meaned signals.
        
        CRITICAL: predictions must sum to 0 across tickers for each timestamp.
        """
        assert self.trained, "Must call train() before predict()"
        
        # Engineer features
        feats = self._engineer(features)
        tickers = feats.columns.get_level_values(1).unique().tolist()
        n_assets = len(tickers)
        index = feats.index
        
        # Stack and predict
        X = feats.stack(level=1)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw_preds = self.model.predict(xgb.DMatrix(X.values))
        
        # Reshape to (timestamps, tickers)
        pred_matrix = pd.DataFrame(
            raw_preds.reshape(-1, n_assets), 
            index=index, 
            columns=tickers,
        )
        
        # DE-MEAN: subtract cross-sectional mean
        pred_matrix = pred_matrix.sub(pred_matrix.mean(axis=1), axis=0)
        
        return pred_matrix.fillna(0.0)
