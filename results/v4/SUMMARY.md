# V4 Experiment Summary

This is a preliminary demonstration using the configured LOBSTER_Data universe with 2 tickers.

Headline target: ret_fwd_60s. Additional multi-bucket forward targets are ret_fwd_5m and ret_fwd_10m. ret_same_60s is a contemporaneous positive-control diagnostic. Daily targets are persistence/null comparisons.
All 1-minute short-horizon targets use the common row intersection required by ret_fwd_10m, so target comparisons share the same rows.

## Headline results

- Highest locked-test pooled R-squared: 0.0083 for 1d / clop / agent (trade_l1|ridge|pls).
- Highest baseline net PnL cell: $29.54 for 5min / clop / random. Bootstrap net-PnL CI: [-7.89, 63.10].
- Validation R-squared is generally negative; positive test cells are not evidence of broad predictability.
- Costs materially reduce gross PnL. Net performance is the relevant result.
- Short-horizon PnL inactivity: 16/16 cells (100.0%) had zero locked-test trades after frozen cost-aware thresholding.

## Aggregate locked-test PnL by search method

| Method | Gross PnL | Net PnL |
|---|---:|---:|
| agent | $96.92 | $-437.37 |
| grid | $106.56 | $-440.73 |
| random | $185.90 | $-309.73 |
| standard | $107.48 | $-440.20 |

## Scope limitation

The reconstructed books contain ten visible levels. Depth-weighted cancel/submit OFI interpretation depends on reconstruction sanity, liquidity, and level occupancy diagnostics. Trade is fixed to level 1.

See `run_manifest.json` for split dates, seeds, thresholds, cost grids, frozen specifications, and test-access timestamps.
