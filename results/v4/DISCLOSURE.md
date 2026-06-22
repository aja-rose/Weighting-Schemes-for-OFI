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
model confidence set, and FDR summaries are post-freeze inference only.

PnL uses execution_model=marketable_full_entry_exit_spread, fill assumption
"immediate full fill", and queue assumption "not modeled".
