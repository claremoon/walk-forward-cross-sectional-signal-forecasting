# Competition 5: Walk-Forward Cross-Sectional Signal Forecasting

## Timeline

- **Submission deadline:** 23:59 UTC on **July 31, 2026**. You may submit up to 10 entries.
- **Live simulation period:** August 1, 2026 – October 31, 2026 (23:59 UTC). During this window, all qualifying submissions are scored on live market data.
- **Winners announced:** Early November 2026.

## Prize

The total prize pot depends on the number of new users who register on the platform after the contest launches ($U$) and the number of quality signals submitted ($Q$):

$$\text{Prize}(U, Q) = \begin{cases} 0 & \text{if } Q = 0 \\ 2000 + 48000 \cdot (u \cdot q)^{0.75} & \text{if } Q > 0 \end{cases}$$

where $u = \min(U / 5000,\; 1)$ and $q = \min(Q / 250,\; 1)$.

The prize pot ranges from **\$0** (no quality signals) to **\$50,000 USD** (at saturation). Payment is by stablecoins or bank transfer.

### Quality signal selection

The number of quality signals Q is determined by a **greedy selection** process:

1. All signals with statistically significant positive Sharpe are ranked by Sharpe (highest first).
2. Starting from the top, each signal is added to the quality set only if its time-averaged cross-sectional correlation with **every** already-selected signal is below 0.5 in absolute value.
3. Signals that are too correlated with a better signal already in the set are skipped.

This means your signal only counts toward Q (and grows the prize pool for everyone) if it brings genuinely new, uncorrelated information — not just a marginal improvement on an existing approach.

### Prize allocation

Prizes are awarded to the **top 3 signals in the quality set**, ranked by Sharpe:

| Place | Share |
|-------|-------|
| 1st   | 60%   |
| 2nd   | 25%   |
| 3rd   | 15%   |

Because prize winners are drawn from the quality set, **you must be both high-Sharpe and sufficiently uncorrelated with all higher-ranked winners**. A signal that is highly correlated with a better one will not win a prize, regardless of its Sharpe.

## Profit Sharing Opportunity

A selection of top candidate signals will be eligible for performance fee sharing. Selection is based on a **correlation clustering** analysis — we seek to onboard the largest set of mutually uncorrelated signals. Details below.

---

## Objective

Develop a cross-sectional signal $P(i) = (P_1(i), \ldots, P_J(i))$ at each timestamp $i$ that forecasts the relative returns of $J$ assets. The signal must be **cross-sectionally de-meaned** at every timestamp:

$$\sum_{j=1}^{J} P_j(i) = 0$$

Note: unlike previous competitions, we require only de-meaning, not full z-scoring.

Performance is measured by the **Sharpe ratio** of the portfolio return $r(i) = \langle P(i-1),\, X(i) \rangle$:

$$U = \frac{\mathbb{E}[r(i)]}{\sqrt{\mathrm{Var}[r(i)]}}$$

## Walk-Forward Evaluation

This competition uses **walk-forward** evaluation. The data is organized into sequential periods, each independently obfuscated. Ticker identities are **not** consistent across periods — `ticker.1` in period 001 is unrelated to `ticker.1` in period 002. Your model must learn cross-sectional patterns, not ticker-specific ones.

During evaluation, for each period the model is trained on all prior periods and then predicts on the current period. The final score aggregates PnL across all test periods into a single Sharpe ratio.

---

## Competition Data

The data consists of:
- **Features:** 6 cross-sectional features for 20 assets per period, provided as a MultiIndex DataFrame `(feature_name, ticker)`.
- **Target:** Cross-sectionally de-meaned forward-looking values your `predict()` is trained to match.
- **Returns:** One-period returns the contest backtest multiplies your predictions against. Pass this to `evaluation.sharpe_ratio()` for a local Sharpe matching the contest's score.

Each period's data is independently obfuscated. You are free to derive new features from the ones provided — moving averages, rolling statistics, cross-sectional ranks, interaction terms, or any other transformation. The only requirements are:

1. **All feature-engineering logic must live inside your Predictor class** as additional methods.
2. **No data leakage** — derived features must not use future information. Any look-ahead will be detected and disqualified.

---

## Signal Cities and Novelty

Every signal, when compressed to unit norm on a lower-dimensional hyperplane, traces a path on a high-dimensional sphere. The time-average of this path defines a single point — the signal's **city**. The city is a compact geometric summary of what your signal "does on average."

We provide a tool (`--gauge-fix` flag) that lets you check how close your signal's city is to existing signals. We also provide the city coordinates of all existing signals in `data/signal_cities.parquet`. This matters because:

- If two cities are **far apart**, the underlying signals are very likely to be uncorrelated.
- If two cities are **close**, the signals *may or may not* be correlated (closeness is necessary but not sufficient for correlation).

Since the competition prize pool rewards the **number of distinct uncorrelated signals** (via correlation clustering with a pairwise correlation threshold of 0.5), submitting a signal whose city is far from all others gives you the best chance of being selected. **Aim for at least 60° of angular distance** from the nearest existing city.

### How to improve novelty

If your signal's city is too close to an existing one, try:

- **Different feature combinations** — signals built from different subsets of features tend to have different cities than those built from a single feature alone
- **Different lookback horizons** — a 5-period momentum signal occupies a very different region of the sphere than a 40-period mean-reversion signal
- **Feature engineering** — rolling z-scores, ratios, cross-asset interactions create prediction patterns that single-feature signals can't reach
- **Different model classes** — tree-based models and linear models produce structurally different cross-sectional predictions

Use the `--gauge-fix` flag iteratively: build a signal, check its city distance, adjust your approach, and repeat.

**Important:** City coordinates are provided for offline experimentation only. They must not be used as inputs to your predictor — cities describe properties of other signals, not future returns. Using them as features will not improve your predictions and may cause your submission to be flagged.

---

## Scoring and Overfitting

Submissions that AlphaNova determines to be overfit will be disqualified. We apply proprietary overfitting tests to each submission.

Non-overfit submissions are ranked by Sharpe ratio $U$ over a test period comprising hidden historical data and the live simulation window (August 1 – October 31, 2026).

For a baseline that is known to pass the overfitting test, see `demo_engineered.py` — it uses engineered rolling features and light regularization on top of a standard regression objective. `demo.py` itself is intentionally minimal and will not generally pass.

---

## Submission Format

Your submission should be either:
1. **A notebook** (`.ipynb`) with your Predictor implementation, or
2. **A `.py` file** containing your Predictor class with necessary imports.

Your implementation must:
- Inherit from the `Predictor` class defined in `predictor.py`
- Implement `train(features, target)` and `predict(features)`
- Contain all logic inside the class (no external helper functions)
- Declare additional dependencies via [PEP 723](https://peps.python.org/pep-0723/) at the top of your file

Pre-installed packages: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `pyarrow`.

### Local Validation

```bash
python runner.py your_submission.py           # quick (latest period)
python runner.py your_submission.py --full     # full walk-forward
python runner.py your_submission.py --gauge-fix # full + city/novelty metrics
```

---

## Computation Limits

- **No GPU.** Training must complete within **4 minutes** on a standard CPU.
- Prediction must complete within **60 seconds** per call.
- Memory usage must not exceed 8 GB.
- Processes that exceed time limits are **hard-killed** — your submission will be rejected immediately.

---

## Submission Validation Checks

When you submit, your code is automatically checked. Submissions that fail any check will be rejected with one of the following reasons:

| Result | What went wrong |
|--------|-----------------|
| **PEEK_THE_FUTURE** | Data leakage detected — your code uses future-looking operations like `shift(-n)`, `bfill`, or accesses the target during prediction. |
| **CODE_OUTSIDE_CLASS** | Functions or classes defined outside your Predictor subclass. All logic must live inside the class — no top-level helper functions or global state. Imports are fine. |
| **NOT_DEMEANED** | Your `predict()` output is not cross-sectionally de-meaned. Every row of predictions must sum to zero. Apply `pred.sub(pred.mean(axis=1), axis=0)` before returning. |
| **TRAINING_TOO_SLOW** | Your `train()` method exceeded the 4-minute time limit and was killed. |
| **PREDICTION_TOO_SLOW** | Your `predict()` method exceeded the 60-second time limit and was killed. |
| **OVERFITTING_FAILED** | Your signal was flagged as overfit by our proprietary overfitting tests. |
| **CANT_RUN** | Your code failed to load, raised an exception during train/predict, or encountered another runtime error. |

You can catch these locally before submitting:

```bash
python runner.py your_submission.py           # checks de-mean, runs train+predict
python runner.py your_submission.py --full     # full walk-forward (catches more edge cases)
```

This will detect **NOT_DEMEANED** and **CANT_RUN** issues. Leakage and code structure checks are run server-side. Overfitting is tested by proprietary methods after submission.

---

## Important

- Do not modify any `.py` files provided with the competition.
- Do not modify base class method signatures.
- All code must live inside your Predictor subclass.
- Submissions with unusually high Sharpe on validation or the historical portion of the test period may be flagged for data reverse-engineering and disqualified.
