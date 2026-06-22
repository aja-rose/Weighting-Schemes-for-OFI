# Hour 0-1: Frozen Scope and Evidence Audit

**Presentation status:** preliminary mid-project research update. The course guidelines explicitly allow preliminary sections, but require final, preliminary, and in-progress results to be distinguished.

## 1. Frozen presentation scope

### Exact research question

For multi-level order flow imbalance (OFI), **how should the top 10 limit-order-book levels be aggregated, separately for trade, cancellation, and submission OFI, to explain contemporaneous one-minute returns?**

Secondary question, only if the primary pipeline survives validation: do the conclusions change for one-step-forward intraday returns or daily markouts?

### Primary dataset and sample

- LOBSTER-format event and 10-level order-book files for **PSA and TFX**, **January 4-December 30, 2016**.
- `universe.csv` lists PSA (Real Estate) and TFX (Health Care), so they are **not a same-sector cross-impact sample**.
- Each ticker has **252 trading days** and **504 files** (252 message/order-book pairs).
- Current chronological split: **151 training days through August 8**, **50 validation days from August 9-October 18**, and **51 test days from October 19-December 30**.
- Primary frequency: **1 minute**; 390 nominal buckets per trading day.
- Primary features: 10 levels x 3 event types (trade, cancel, submit), with the current 5-day trailing standardisation.

### Primary analysis

1. Approach A: estimate a separate 10-level weight vector for each event type.
2. Combine the three weighted signals in a second-stage OLS.
3. Compare at most five schemes on one-minute contemporaneous Campbell-Thompson OOS R-squared:
   `equal_weight`, `exponential_decay`, `volume_proportional`, `pls_weighting`, and `ridge_weighting`.
4. Report PSA and TFX separately. Do not describe PSA-only `horse_race_*.csv` files as pooled PSA/TFX evidence.

### Explicit exclusions

- No claim of generality beyond two 2016 stocks.
- No cross-impact claim: PSA and TFX are in different GICS sectors and no `cross_impact.csv` exists.
- No 2021-2025 LOBSTER2 evidence.
- No claim that the present test set is locked or untouched.
- No statistical-significance claim unless regenerated test files and DM/MCS outputs are audited.
- No economic-value claim from current PnL outputs.
- No weight-stability claim from current `weight_stability.csv`.
- No claim that the agentic run used a live LLM; current proposals match `DRY_RUN_PROPOSALS`.
- The five-ticker, three-day sample is excluded from primary evidence. No corresponding result artifact was found; it may appear only as future exploratory robustness work.

### Definition of "preliminary result"

A preliminary result is a number reproduced from a named repository artifact, with its segment and ticker identified, but **not yet cleared for a final scientific claim** because one or more of implementation correctness, leakage control, test locking, cost modeling, or independent rerun remains unresolved.

## 2. Claim ledger

| Proposed presentation claim | Exact supporting file | Exact supporting metric | Confidence | Caveat or validation still required |
|---|---|---:|---|---|
| The current PSA one-minute equal-weight baseline has positive contemporaneous explanatory power. | `results/psa_tfx_1yr/PSA_results.json` | Combined validation OOS R2 = **0.1261419359** | defensible | Phrase as "in the current PSA output"; decomposition and split still need a targeted audit. |
| The current TFX one-minute equal-weight baseline is weaker than PSA. | `results/psa_tfx_1yr/TFX_results.json` | TFX = **0.0723459146** versus PSA = **0.1261419359** | preliminary | Confirm both JSON files were generated with identical code/configuration and represent validation, not test. |
| Exponential decay is the best standard PSA scheme at one minute. | `results/psa_tfx_1yr/horse_race_1min.csv` | Validation combined OOS R2 = **0.3347787420**, equal weight = **0.1261419359** | preliminary | Tier-1 tuning scores candidates with an in-sample regression on the tuning slice; rerun after correction. |
| Exponential decay also leads the current PSA test table. | `results/psa_tfx_1yr/test_horse_race_1min.csv` | Test combined OOS R2 = **0.3551101307**, equal weight = **0.1684115122** | do not use | Every scheme is evaluated on test during the normal pipeline, so the test set is not locked. |
| Results differ sharply by stock. | `results/psa_tfx_1yr/PSA_results.json`; `results/psa_tfx_1yr/TFX_results.json` | PSA exponential = **0.3347787420**; TFX exponential = **0.0597824141**. TFX best listed scheme is PLS = **0.0850723056** | preliminary | TFX does not have matching full horizon/test artifacts; PLS multi-component transform is mishandled in Approach A. |
| Forward-looking intraday predictability is very small in current outputs. | `results/psa_tfx_1yr/horse_race_1min.csv` | Best one-minute forward combined OOS R2 = **0.0039089608** (`volume_proportional`) | defensible | PSA validation artifact only; describe as a negative preliminary result, not proof of no predictability. |
| Daily markouts are mixed: overnight positive, full next-day and next-day intraday negative. | `results/psa_tfx_1yr/horse_race_1d.csv` | Equal-weight CLOP = **0.0852205737**; CLCL = **-0.0290908649**; tm_OPCL = **-0.0596750151** | preliminary | Only about 50 validation days; daily `forward` rows are blank and markout alignment needs audit. |
| The current dry-run proposal marginally beats the standard exponential scheme. | `results/psa_tfx_1yr/agentic_rankings.csv` | `exp_decay_steep` = **0.351620** versus exponential = **0.334779** | do not use | Proposals are hard-coded dry-run schemes, repeated in rounds 2 and 3; not evidence of LLM hypothesis generation. |
| Grid search outperforms the dry-run agentic result. | `results/psa_tfx_1yr/ablation.csv`; `results/psa_tfx_1yr/agentic_rankings.csv` | Grid validation = **0.3609828419**; agentic = **0.351620** | preliminary | Budgets are not matched: grid evaluates **120**, dry-run agentic evaluates 16 rows/13 unique schemes; Bayesian row is absent. |
| Current gross one-minute PnL is overwhelmed by modeled costs. | `results/psa_tfx_1yr/pnl_1min.csv` | Exponential gross Sharpe = **54.41730621**, net Sharpe = **-85.86440212**, gross PnL = **8.14495597**, net PnL = **-2647.66138554** | do not use | Fee conversion is incorrect and PnL is unitless return accumulation, not dollar PnL; turnover/fill assumptions are unrealistic. |
| Standardisation choice materially changes the ranking and magnitude. | `results/psa_tfx_1yr/standardisation_robustness.csv` | Exponential: 5d = **0.3347787420**, 20d = **0.3978517414**, raw = **0.3688794122**; raw volume = **0.4039946933** | preliminary | Same tuning/evaluation issues remain; sensitivity is too large to call the result robust. |
| Learned weights are perfectly stable. | `results/psa_tfx_1yr/weight_stability.csv` | PLS and elastic net mean cosine similarity = **1.0**, mean L2 = **0.0**, 9 windows | do not use | Implausible exact equality; likely default/effectively identical fitted weights or a stability-pipeline failure. |

## 3. Result inventory

### One-minute contemporaneous

- PSA validation: equal **0.1261419359**; exponential **0.3347787420**; power law **0.3036787959**; PLS **0.1780098333**; ridge **0.1687415473**.
- PSA test table: exponential **0.3551101307**; power law **0.3254647805**; PLS **0.2320240638**; equal **0.1684115122**. Treat as contaminated development evidence.
- TFX validation JSON: equal **0.0723459146**; exponential **0.0597824141**; PLS **0.0850723056**; ridge **0.0830955975**.

### Differences between PSA and TFX

- PSA favors steep top-of-book decay in current output; TFX favors supervised schemes by a small margin.
- Equal-weight combined R2: PSA **0.1261419359**, TFX **0.0723459146**.
- Exponential combined R2: PSA **0.3347787420**, TFX **0.0597824141**.
- PLS combined R2: PSA **0.1780098333**, TFX **0.0850723056**.
- These are separate ticker files, not a pooled estimate.

### Forward-looking

Current PSA validation best combined OOS R2 by horizon:

| Horizon | Best scheme | R2 |
|---|---|---:|
| 1 minute | volume proportional | **0.0039089608** |
| 5 minutes | queue proportional | **0.0018293669** |
| 10 minutes | queue proportional | **0.0020948635** |
| 15 minutes | power law | **0.0001102787** |
| 30 minutes | queue proportional | **0.0015133474** |

These are economically and statistically unestablished, but useful as an informative negative result.

### Daily

- Daily contemporaneous validation R2 is negative for every scheme; best is PCA at **-0.1029433100**.
- Daily CLCL best is power law at **-0.0083462745**.
- Daily CLOP best is **0.0852205737**, tied exactly for equal weight, elastic net, and lasso in the file.
- Daily tm_OPCL best is equal weight at **-0.0596750151**.
- Test daily contemporaneous best is ridge at **0.0397015488**, but the test table is not locked.

### Agentic versus baseline

- The run is a **dry run**, not a live LLM run.
- `exp_decay_steep` validation R2 = **0.351620** and reported test R2 = **0.3895**.
- Grid search validation R2 = **0.3609828419**, test R2 = **0.3886351064**, 120 evaluations.
- Random search validation R2 = **0.1454477980**, test R2 = **0.2027690526**, 50 evaluations.
- No Bayesian-search row exists. The ablation is incomplete and compute budgets are unmatched.

### PnL

- All listed gross Sharpes are extreme (**41.22-54.42**) and all net Sharpes are extreme negative (**-61.41 to -87.35**).
- Exponential has 9,398 trades, hit rate **0.7710097885**, average daily turnover **368.5294118**, and net PnL **-2647.6613855**.
- These numbers are not presentation-safe because the code uses `fee_per_share * fractional_spread` instead of converting `$0.003/share` by mid-price, and labels accumulated fractional returns as PnL.

### Robustness

- 20-day and raw standardisation results exist, but they change both magnitude and winner; this is sensitivity evidence, not robustness confirmation.
- Stratified files exist, but quartile thresholds are computed from the segment being tagged, and many close-of-day R2 values are sharply negative. Do not headline strata.
- Best-combination files contain 1,000 combinations per horizon, but many combinations tie exactly because several fitted trade signals are scalar-equivalent.
- No five-ticker, three-day result artifact was found.

## 4. Red flags and contradictions

1. **Identical trade-only R2 across weighting schemes.** In `horse_race_1min.csv`, every scheme has trade R2 approximately **0.1131260751**; the same exact-equality pattern appears at every horizon and in test files. Because a downstream OLS absorbs scalar rescaling, this strongly suggests trade OFI is effectively one-dimensional (for example, only level 1 varies) or scheme weights collapse to proportional signals. Validate nonzero counts, rank, and correlations for all 10 trade columns before interpreting weighting.

2. **Weight stability equals exactly 1.0.** `weight_stability.csv` reports PLS and elastic net cosine similarity **1.0**, L2 **0.0**, over 9 windows. This is not credible as an empirical finding without inspecting each stored weight vector. The summary file does not retain those vectors.

3. **Validation and test are labeled but not operationally locked.** `horse_race_*.csv` and `test_horse_race_*.csv` are separated, and `unified_results.csv` labels `val` versus `test`. However, `src/run_pipeline.py` evaluates **all schemes on test on every full run**, then computes test DM/MCS. The test set therefore functions as another visible development set.

4. **Agentic test exposure.** The orchestrator itself evaluates only the converged best scheme on test, but the surrounding pipeline exposes full test tables and ablation test scores in the same run. A developer or agent can observe test performance while iterating. Current agentic proposals are hard-coded dry-run proposals, not live LLM output.

5. **PnL and costs are unreliable.** In `src/eval/pnl.py`, the `$0.003/share` fee is multiplied by fractional spread rather than divided by price. Gross/net PnL are sums of fractional returns with unit positions, not dollars. There is no bid/ask execution path, queue position, latency, market impact, or calibrated threshold. Do not report Sharpe or net profitability.

6. **Proposal versus implemented dataset mismatch.** Proposal: LOBSTER2, 2021-2025, 10-15 medium/low-liquidity Nasdaq stocks with same-sector pairs. Implemented evidence: LOBSTER-format 2016 PSA and TFX only, two different sectors. `v3_implementation.md` also alternates between saying PLS/elastic net are complete and labeling them stubs, so it is not a reliable completion record.

7. **Tier-1 tuning bug.** `src/schemes/tier1.py` fits an OLS on the training subsection, but candidate selection calls `_ols_r2(signal_val, r_val)`, which fits a new regression directly on validation data and ignores `preds_val`. This overstates tuning quality.

8. **PLS transform inconsistency.** `PLSWeighting.transform()` uses the fitted multi-component model when `d > 1`, but `evaluate_approach_a`, best-combo, PnL, and expanding-window paths replace it with `z @ first-component weights`. Reported PLS results may not evaluate the fitted PLS model.

9. **Standardisation wording mismatch.** The proposal says rolling moments are computed strictly within training. The implementation freezes the last training-window moments for all validation/test dates rather than continuing a strictly trailing, pre-origin rolling update. This may be acceptable as a fixed scaler, but it is not the stated method.

10. **Result-directory naming is misleading.** `horse_race_*.csv` exactly matches PSA metrics, while TFX appears separately in `TFX_results.json`. Do not call the main tables "PSA/TFX pooled results."

## 5. Presentation-safe headline findings

1. **Currently defensible:** "In the current full-year 2016 outputs, a simple equal-weight decomposed OFI model has positive one-minute contemporaneous OOS R2 for both PSA (**0.1261**) and TFX (**0.0723**), with substantial cross-stock heterogeneity."

2. **Conditional on a corrected rerun:** "For PSA, top-of-book decay appears materially stronger than equal weighting at one minute: exponential decay reports validation R2 **0.3348** versus **0.1261**. This ranking must be rerun after fixing temporal tuning and transform inconsistencies."

3. **Currently defensible as a negative preliminary result:** "The current forward-looking intraday results are close to zero: the best reported combined OOS R2 is **0.0039** at one minute and at most **0.0021** at the longer intraday horizons."

## 6. Do not claim tomorrow

- That exponential decay is definitively optimal.
- That test R2 values are locked, untouched, or final.
- That the method generalizes across stocks, sectors, years, or market regimes.
- That the agentic system beat grid/Bayesian/random search or used a live LLM.
- That PLS is a validated project contribution.
- That learned weights are perfectly stable.
- That the strategy is profitable before or after costs.
- That daily OFI predicts next-day returns reliably.
- That cross-impact was tested.
- That the implemented sample matches the 2021-2025 proposal.
- That the five-ticker, three-day sample is primary evidence.

## 7. Locked experiment list for the next four hours

### Schemes: maximum five

1. `equal_weight`
2. `exponential_decay`
3. `volume_proportional`
4. `pls_weighting`
5. `ridge_weighting`

### Core figures: maximum three

1. **Figure 1:** one-minute contemporaneous validation R2 by scheme, PSA versus TFX.
2. **Figure 2:** one-minute contemporaneous validation versus genuinely locked test R2, only if the lock protocol is restored before rerun.
3. **Figure 3:** forward-looking combined R2 by horizon, shown around zero; no PnL figure.

### Exact results to regenerate

Write to a new directory, `results/presentation_locked/`, preserving existing artifacts:

- `PSA_1min_validation.csv`
- `TFX_1min_validation.csv`
- `PSA_1min_locked_test.csv` and `TFX_1min_locked_test.csv` only after scheme/menu freeze
- `PSA_forward_horizons.csv` and `TFX_forward_horizons.csv`
- `trade_level_diagnostics.csv` with per ticker/level nonzero count, variance, matrix rank, and pairwise signal correlations
- `fitted_weights_by_window.csv` with actual PLS/ridge vectors for each stability window
- `run_manifest.json` containing dates, split boundaries, code hash if available, scheme menu, standardisation rule, and whether test was accessed

Do **not** regenerate agentic, ablation, PnL, best-combination, stratification, or cross-impact outputs in the four-hour core run.

### Stop conditions

- Stop before any headline rerun if trade-feature rank is 1 or if levels 2-10 have zero/near-zero variance.
- Stop if candidate tuning uses validation outcomes to refit the candidate regression.
- Stop if PLS evaluation does not use the same transform that was fitted.
- Stop if any test result is produced before the scheme menu and figure specification are frozen.
- Stop if PSA and TFX cannot be run under identical configuration and split dates.
- Stop if regenerated equal-weight PSA differs materially from **0.1261419359** without an explained correction.
- If a stop condition triggers, present only the equal-weight baseline and the implementation audit as the mid-project result.
