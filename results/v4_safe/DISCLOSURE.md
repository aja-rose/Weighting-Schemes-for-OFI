# V4 Scope and Trade-Depth Disclosure

This experiment is preliminary evidence from the configured LOBSTER_Data
universe. It does not establish generality beyond the stocks, dates, and market
regimes in the current run. The asset universe was not broadened in this
implementation.

Trade OFI is fixed to level 1 with weights [1, 0, ..., 0]. Cancel and submit
OFI may use depth-weighted schemes across the ten visible levels. The
standardized_trade_depth_diagnostics output is a standardized OFI diagnostic,
not raw physical depth mass. The trade_depth_raw_audit output is a diagnostic
warning table computed from raw bucket OFI before standardization; non-level-1
trade OFI is not admitted as a weighting candidate.

All model and threshold selection used validation data. Only frozen winners
were evaluated on the locked test set. No post-test candidate revision,
re-ranking, or threshold adjustment is permitted. Bootstrap, Diebold-Mariano,
the one-standard-error pooled-loss band (a descriptive summary, not the
Hansen-Lunde-Nason model confidence set), and FDR summaries are post-freeze
inference only.

PnL uses execution_model=marketable_full_entry_exit_spread, fill assumption
"immediate full fill", and queue assumption "not modeled".

Contemporaneous targets (opcl_same, ret_same_60s, ret_same_5m, ret_same_30m)
pair OFI measured over an interval with the price change over that SAME interval.
Their OOS R-squared is explanatory/descriptive and is
NOT a tradeable forecast; only the forward targets carry a
predictability interpretation.

All PnL is reported as per-notional return in basis points (PnL divided by the
sum of active entry notionals, times 1e4). Dollar one-share PnL is retained in
the raw result tables for reference but is not the reported unit.
