# Walk-Forward Cross-Sectional Signal Forecasting Competition 

demo & submission predictor for the 5th alphanova competition. 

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
