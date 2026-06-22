# V4 Experiment Summary

This is a small, preliminary demonstration using PSA and TFX in 2016.

## Headline results

- Highest locked-test pooled R-squared: 0.0452 for 1d / clcl / random (exponential|pca|pls).
- Highest baseline net PnL cell: $16.14 for 5min / tm_opcl / standard.
- Validation R-squared is generally negative; positive test cells are not evidence of broad predictability.
- Costs materially reduce gross PnL. Net performance is the relevant result.

## Aggregate locked-test PnL by search method

| Method | Gross PnL | Net PnL |
|---|---:|---:|
| agent | $47.34 | $-62.55 |
| grid | $94.70 | $-43.76 |
| random | $140.71 | $13.98 |
| standard | $102.78 | $-7.80 |

## Scope limitation

The source books contain ten levels, but trade OFI varies only at level 1 for both stocks. Trade-depth weighting is not identified in this sample.

See `run_manifest.json` for split dates, seeds, thresholds, cost grids, frozen specifications, and test-access timestamps.
