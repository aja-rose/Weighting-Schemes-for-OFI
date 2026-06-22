# Hours 1-2.5: Targeted Diagnostics and Minimal Corrections

## Files changed

- `src/schemes/tier1.py`
- `src/schemes/tier_d.py`
- `src/eval/approach_a.py`
- `src/eval/expanding_window.py`
- `src/eval/estimation_specs.py`
- `src/eval/pnl.py`
- `tests/test_targeted_corrections.py`
- `presentation_prep/trade_level_diagnostics.py`
- `presentation_prep/trade_level_diagnostics.csv`
- `presentation_prep/trade_diagnostics_summary.md`
- `presentation_prep/hour_1_2_5_report.md`

No existing result file was modified. The full-year pipeline was not run.

## Exact bugs corrected

### Tier-1 temporal tuning

`PowerLawDecay.fit()` and `ExponentialDecay.fit()` previously fitted an OLS on
the candidate's training subsection, calculated held-out predictions, and then
discarded them. Candidate R-squared was instead computed by fitting a fresh OLS
directly on the tuning subsection.

Both schemes now:

1. fit candidate OLS coefficients only on the temporal training subsection;
2. predict the held-out tuning subsection with those fixed coefficients; and
3. select alpha or lambda from the R-squared of those held-out predictions.

The validation-refitting helper and dead prediction calculation were removed.

### Transform consistency

Several evaluation paths fitted a scheme and then bypassed its `transform()`
method with `z @ weights`. This changed the fitted model whenever transform
behavior contained more than a static weight-vector multiplication.

The following paths now use `transform()`:

- Approach A Stage-2 signal construction;
- best-combination signal construction;
- PnL signal construction;
- expanding-window prediction;
- hierarchical estimation, where pooled and individual scalar transforms are
  blended rather than treating every fitted scheme as a raw vector.

Equal-weight and other ordinary linear weighting schemes retain the same
behavior because their base transform remains `z @ weights`.

### PLS scalar contract

Multi-component PLS cannot be represented scientifically by silently taking
its first latent component. Under the existing Approach A contract, the
smallest coherent scalar signal is the fitted PLS return prediction.

`PLSWeighting.transform()` now always returns the fitted model prediction.
`get_weights()` reports the normalized fitted PLS regression coefficient
direction, not the first component loading. Thus multi-component PLS remains a
single aggregate signal compatible with Approach A while representing the full
fitted model.

## Trade diagnostic findings

Diagnostics use raw one-minute trade OFI for PSA and TFX through October 18,
2016, the end of validation. Later raw dates and test-result artifacts were not
accessed.

| Ticker | Observations | Level-1 nonzero | Level-1 nonzero % | Matrix rank | Nonconstant levels |
|---|---:|---:|---:|---:|---|
| PSA | 78,390 | 50,988 | 65.0440% | 1 | 1 |
| TFX | 78,390 | 30,097 | 38.3939% | 1 | 1 |

For both tickers, levels 2-10 have zero nonzero count and zero variance.
Because level 1 is the only nonconstant column, its self-correlation is 1 and
there are no other nonconstant columns for pairwise correlation.

The identical trade-only R-squared values are therefore mathematically
explained. Every scheme's trade signal is a scalar multiple of the same
level-1 series, and downstream OLS absorbs that scalar.

## Tests

Focused tests:

```text
4 passed in 1.47s
```

They prove:

- Tier-1 tuning performs one training fit per candidate and selects from fixed
  held-out predictions;
- `evaluate_approach_a()` uses a scheme's nonstandard `transform()`;
- multi-component PLS transform and reported predictive direction are
  internally consistent;
- equal-weight coefficients and predictions are unchanged.

Full suite:

```text
139 passed, 7 skipped in 3.45s
```

Compilation checks also passed.

## Rerun status

The corrected implementation is ready for a validation-only one-minute rerun
from a software-consistency perspective. However, the frozen scope explicitly
requires stopping before a headline rerun when trade-feature rank is 1 or
levels 2-10 have zero variance. That stop condition is met for both PSA and
TFX, so a headline five-scheme rerun should not proceed yet.

The remaining blocker is scientific identification of trade-level weighting:
the current decomposition produces no deeper-level trade variation. Cancel,
submit, and combined signals can still be evaluated after the experiment scope
is revised or the trade construction is justified, but trade weighting schemes
cannot be compared with these features.

No PnL-cost, agentic, stratification, or unrelated issue was changed.
