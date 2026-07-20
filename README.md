<<<<<<< HEAD
<<<<<<< HEAD
# Competition 5: Walk-Forward Cross-Sectional Signal Forecasting

See [COMPETITION.md](COMPETITION.md) for full rules, prizes, and submission format.

---

## Setup

This package includes everything you need — training data (`data/train/`) and the published signal database (`signal_db/`) are bundled. No additional downloads required.

Create a Python 3.12 environment. The validation pipeline runs Python 3.12, so developing on the same version avoids surprises.

**Recommended: `uv`** (auto-installs Python 3.12 if missing — see [astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/) to install `uv` itself):
```bash
uv venv --python=3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Alternative: system Python 3.12** (if already installed):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start

Run the demo predictor to verify your setup:
```bash
python demo.py
```

Or explore interactively with the notebook:
```bash
jupyter lab demo.ipynb       # or: jupyter notebook demo.ipynb
```

For a stronger starting point — a baseline with engineered rolling features that passes the overfitting test — see `demo_engineered.py`:
```bash
python runner.py demo_engineered.py
```

Validate a submission:
```bash
# Quick check (latest period)
python runner.py demo.py

# Full walk-forward (all periods)
python runner.py demo.py --full

# Full walk-forward + city/novelty metrics
python runner.py demo.py --gauge-fix
```

---

## Writing Your Predictor

Inherit from `Predictor` and implement `train` and `predict`. See `demo.py` for an example.

```python
from predictor import Predictor

class MyPredictor(Predictor):
    def train(self, features, target):
        # features: DataFrame (T, 120) — 6 features x 20 tickers
        # target: DataFrame (T, 20) — de-meaned forward returns
        ...

    def predict(self, features):
        # Return predictions (T, 20), cross-sectionally de-meaned
        ...
```

Pre-installed packages: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `pyarrow`, `matplotlib`.

For additional dependencies, declare them via [PEP 723](https://peps.python.org/pep-0723/) at the top of your file:
```python
# /// script
# dependencies = ["catboost>=1.2"]
# ///
```

All logic must live inside the class — no helper functions outside it.

---

## Files

| File | Purpose |
|------|---------|
| `predictor.py` | Base class — inherit from this (do not modify) |
| `demo.py` | Example XGBoost predictor |
| `demo.ipynb` | Interactive walkthrough of the same example |
| `demo_engineered.py` | Stronger baseline: engineered rolling features + regularization, passes overfitting test |
| `runner.py` | CLI to validate your submission |
| `COMPETITION.md` | Competition rules, prizes, submission format |
| `data/train/` | Obfuscated training data (period-labeled) |
| `signal_db/` | Published signal database for novelty comparison |
=======
# walk-forward-cross-sectional-signal-forecasting
>>>>>>> origin/main
=======
# walk-forward-cross-sectional-signal-forecasting
>>>>>>> 21664620b10b484ada482035fff4f55ac42eae26
