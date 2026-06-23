# V4 Experiment Summary

Preliminary demonstration using the configured LOBSTER_Data universe with 14 tickers. Following Cucuringu et al., OOS R-squared is the headline metric; trading PnL is reported as a robustness check (economic significance), in per-notional basis points.

## Headline results (OOS R-squared)

- Highest locked-test pooled OOS R-squared: 0.0080 for 1d / clop / random (trade_l1|equal|pca).
- Best PREDICTIVE (forward) R-squared: 0.0080 for 1d / clop.
- Validation R-squared is generally negative; positive forward test cells are not by themselves evidence of broad predictability.

## Robustness: economic significance (PnL in basis points)

PnL is per-notional (return per unit notional) in basis points; it is a secondary, cost-sensitive check on the R-squared findings, not the headline.

| Method | Mean gross (bps) | Mean net (bps) |
|---|---:|---:|
| agent | 0.00 | 0.00 |
| grid | 13.03 | -3.68 |
| random | 6.08 | -2.24 |
| standard | 13.03 | -3.68 |

## Scope limitation

The reconstructed books contain ten visible levels. Trade is fixed to level 1; cancel/submit depths are weighted. See `run_manifest.json` for split dates, seeds, thresholds, cost grids, and frozen specifications.
