# Trade-Level Diagnostics

Scope: raw one-minute trade OFI for PSA and TFX through 2016-10-18, the end of the validation period. No later raw dates or test-result artifacts were accessed.

## PSA

- One-minute observations: 78,390.
- Trade-OFI matrix rank: **1**.
- Nonconstant levels: **[1]**.
- Levels 2-10 are all constant zero.

## TFX

- One-minute observations: 78,390.
- Trade-OFI matrix rank: **1**.
- Nonconstant levels: **[1]**.
- Levels 2-10 are all constant zero.

## Conclusion

Yes. The identical trade-only R-squared values are mathematically explained by rank-1, level-1-only trade features. Every weighting scheme produces a scalar multiple of the same level-1 series, and the downstream OLS absorbs that scalar.

The full per-level variances, nonzero rates, ranks, and correlations are in `trade_level_diagnostics.csv`.
