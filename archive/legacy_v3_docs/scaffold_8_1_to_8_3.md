# Implementation Scaffold: Sections 8.1, 8.2, 8.3

**Data context:** 2 stocks (PSA, TFX), full-year 2016, 252 trading days each. Extracted CSVs in `LOBSTER_Sample/`. Both use LOBSTER1 flat-file format.

---

## 8.1 — Wire Implemented Modules into `run_pipeline.py`

Four modules are fully implemented but never called from the pipeline: cross-impact, estimation specs, multi-stock runner, and best-combo search.

### 8.1.1 Create `universe.csv`

**File:** `universe.csv` (project root)

```csv
ticker,gics_sector,data_dir
PSA,Real Estate,LOBSTER_Sample/_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10
TFX,Health Care,LOBSTER_Sample/_data_dwn_32_321__TFX_2016-01-01_2016-12-31_10
```

**Note:** PSA and TFX are in different GICS sectors. Cross-impact analysis requires >=2 stocks in the same sector, so it will produce no results with this pair. When the 14 LOBSTER2 stocks are added later, group sector-mates together. For now, cross-impact runs but gracefully returns an empty DataFrame.

### 8.1.2 Modify `run_pipeline.py` — Add Multi-Stock Mode

**New imports at top of `run_pipeline.py`:**
```python
from .multi.universe import load_universe, build_sector_map, build_liquidity_groups
from .multi.runner import run_single_stock
from .multi.aggregate import generate_results_tables
from .eval.cross_impact import run_cross_impact_analysis
from .eval.estimation_specs import compare_estimation_specs
from .eval.approach_a import run_horse_race_best_combo
```

**New CLI arguments in `if __name__ == "__main__"` block:**
```python
parser.add_argument("--universe", type=str, default=None,
                    help="Path to universe.csv for multi-stock mode")
parser.add_argument("--n-jobs", type=int, default=1,
                    help="Parallel workers for multi-stock")
```

**New `main()` parameters:**
```python
def main(
    ...,
    universe_csv: str = None,   # NEW
    n_jobs: int = 1,            # NEW
) -> dict:
```

**New results keys:**
```python
results = {
    ...,
    "best_combo": {},       # NEW — per bucket_size
    "multi_stock": None,    # NEW — generate_results_tables output
    "cross_impact": None,   # NEW
    "estimation_specs": None,  # NEW
}
```

### 8.1.3 New Function: `_run_best_combo`

**Location:** `src/run_pipeline.py`, new helper function

```python
def _run_best_combo(
    split: DataSplit,
    schemes: list[WeightingScheme],
    bucket_size: str,
    verbose: bool,
) -> pd.DataFrame:
```

**Implementation details:**
- Call `run_horse_race_best_combo(split, schemes, return_type="contemp")`
- With 10 schemes and 3 signal types, this evaluates 10^3 = 1000 combinations
- Print top-5 combinations and whether the best combo uses the same scheme for all 3 types or different ones
- Log the winning combination: `scheme_trade`, `scheme_cancel`, `scheme_submit`, `oos_r2_combined`
- Compare best-combo R^2 vs best same-scheme R^2 (from horse_race results) to quantify the benefit of signal-type-specific schemes

**Where to call it:** Inside the per-bucket loop, after `_run_horse_race_for_bucket`, before stratification:
```python
# 2b. Best-combination search (Approach A payoff)
_section(f"2b. BEST COMBO — {bs}")
best_combo_df = _run_best_combo(split, schemes, bs, verbose)
results["best_combo"][bs] = best_combo_df
```

### 8.1.4 New Function: `_run_multi_stock`

**Location:** `src/run_pipeline.py`, new helper function

```python
def _run_multi_stock(
    universe_csv: str,
    bucket_size: str,
    output_dir: str,
    schemes: list[WeightingScheme],
    n_jobs: int,
    verbose: bool,
) -> dict:
```

**Implementation details:**

This is the most complex integration. The challenge is that cross-impact and estimation_specs need **aligned temporal splits** across stocks — all stocks must share the same train/val/test date boundaries. The current `run_single_stock` does per-stock ratio-based splitting, which produces different boundaries per stock.

**Step-by-step:**

1. **Load universe:**
   ```python
   universe = load_universe(universe_csv)
   sector_map = build_sector_map(universe)
   liquidity_groups = build_liquidity_groups(universe)
   ```

2. **Run per-stock data pipeline (load → decompose → bucket → standardize):**

   Rather than calling `run_single_stock` (which splits internally), build the data pipeline up to `StandardizedFeatures` for each stock, then apply a shared split.

   New helper inside `_run_multi_stock`:
   ```python
   def _build_features_for_stock(stock: StockMeta, bucket_size: str) -> StandardizedFeatures:
       # Reuse logic from run_single_stock but stop before splitting
       # Returns StandardizedFeatures (or None on failure)
   ```

   For each stock: `load_lobster_day` → `decompose_day` → `bucket_all_days` → `compute_intraday_returns` → `rolling_zscore` → `StandardizedFeatures`.

3. **Compute shared split boundaries:**

   With 2 stocks of the same year, the date sets are nearly identical. Compute the union of all dates across stocks, then apply a single 60/20/20 ratio split to get `(train_end_date, val_end_date)`:
   ```python
   all_dates = sorted(set(d for features in stock_features.values() for d in features.dates))
   n = len(all_dates)
   train_end = all_dates[int(n * 0.6) - 1]
   val_end = all_dates[int(n * 0.8) - 1]
   ```

   Then call `temporal_split(features, split_dates=(train_end, val_end))` for each stock.

   **Important:** `temporal_split` already accepts `split_dates` as an alternative to `split_ratios`. Use it.

4. **Build `stock_splits: dict[str, DataSplit]`:**
   ```python
   stock_splits = {}
   for ticker, features in stock_features.items():
       stock_splits[ticker] = temporal_split(features, split_dates=(train_end, val_end))
   ```

5. **Run per-stock horse races** (for individual results):
   ```python
   for ticker, split in stock_splits.items():
       hr_df = run_horse_race(split, schemes, bucket_size)
       # save to output_dir/{ticker}_results.json
   ```

6. **Run cross-impact analysis:**
   ```python
   cross_df = run_cross_impact_analysis(stock_splits, best_scheme_obj, sector_map, return_type="contemp")
   ```
   - Pick the best scheme from the per-stock horse race (e.g., the scheme with highest average R^2 across stocks)
   - With PSA/TFX in different sectors, `cross_df` will be empty (need >=2 peers in same sector). Log a warning.
   - When the 14 LOBSTER2 stocks are added, this will produce real results if any sector has >=2 stocks.

7. **Run estimation specifications:**
   ```python
   top_schemes = [schemes[i] for i in top_3_indices]  # top 3 from pooled horse race
   for scheme in top_schemes:
       spec_df = compare_estimation_specs(stock_splits, scheme, liquidity_groups)
   ```
   - `evaluate_pooled`: works with 2 stocks (concatenates data, fits one model)
   - `evaluate_by_liquidity_group`: with 2 stocks, both get assigned `liquidity_quartile=1` (see `_assign_liquidity_quartiles` — fewer than 4 stocks → all get Q1). This means by-group reduces to pooled. Fine for now; meaningful with 4+ stocks.
   - `evaluate_hierarchical`: works with 2 stocks. Each stock gets shrunk toward the pooled estimate. Tests whether stock-specific weights improve on pooled.

8. **Generate summary tables:**
   ```python
   tables = generate_results_tables(output_dir, universe)
   ```

**Where to call it:** After the single-stock loop completes, add a new section:
```python
if universe_csv is not None:
    _section("9. MULTI-STOCK ANALYSIS")
    multi_results = _run_multi_stock(
        universe_csv, "1min", output_dir, schemes, n_jobs, verbose
    )
    results["multi_stock"] = multi_results["tables"]
    results["cross_impact"] = multi_results["cross_impact"]
    results["estimation_specs"] = multi_results["estimation_specs"]
```

### 8.1.5 Saving Multi-Stock Results

In `_run_multi_stock`, after all analyses complete:

```python
if output_dir:
    # Per-stock horse races already saved above
    if not cross_df.empty:
        cross_df.to_csv(out / "cross_impact.csv", index=False)
    for scheme_name, spec_df in estimation_spec_results.items():
        spec_df.to_csv(out / f"estimation_specs_{scheme_name}.csv", index=False)
    for name, df in tables.items():
        if not df.empty:
            df.to_csv(out / f"multi_{name}.csv", index=False)
```

### 8.1.6 Summary of Changes for 8.1

| File | Change | Lines affected |
|------|--------|---------------|
| `run_pipeline.py` | Add imports for multi/cross_impact/estimation_specs/best_combo | ~6 new import lines |
| `run_pipeline.py` | Add `_run_best_combo()` helper | ~30 new lines |
| `run_pipeline.py` | Add `_run_multi_stock()` helper | ~120 new lines |
| `run_pipeline.py` | Wire best_combo into per-bucket loop | ~5 lines in main() |
| `run_pipeline.py` | Wire multi-stock into main() | ~15 lines in main() |
| `run_pipeline.py` | Add CLI args `--universe`, `--n-jobs` | ~4 lines |
| `universe.csv` | New file — 2-stock universe | 3 lines |

**No changes needed to:** `multi/universe.py`, `multi/runner.py`, `multi/aggregate.py`, `eval/cross_impact.py`, `eval/estimation_specs.py`, `eval/approach_a.py` — all already implemented correctly.

---

## 8.2 — Missing Implementations (Caps)

### 8.2.1 Standardisation Robustness

**Problem:** Config defines `ZSCORE_WINDOW_ROBUST = 20` but the pipeline only runs the 5-day default. Proposal requires 3 variants: 5d z-score, 20d z-score, and raw (unnormalised).

**File:** `src/run_pipeline.py`

**New function:**
```python
def _run_standardisation_robustness(
    decomposed: list,
    bucket_size: str,
    schemes: list[WeightingScheme],
    verbose: bool,
) -> pd.DataFrame:
```

**Implementation:**
1. For each variant in `[(5, "zscore_5d"), (20, "zscore_20d"), (None, "raw")]`:
   - Bucket the decomposed days (same bucketing for all variants)
   - Compute returns (same for all)
   - If `window is None`: build `StandardizedFeatures` with `z_ofi = raw_ofi` (skip z-scoring). Concretely, pass `window_days=0` or add a `raw=True` flag to `rolling_zscore`.
   - If `window is not None`: call `rolling_zscore(bucketed, contemp, fwd, window_days=window)`
   - Split with same ratios
   - Run `run_horse_race` with all schemes
2. Merge results into a single DataFrame with a `standardisation` column
3. Compare R^2 across variants per scheme

**Required change to `rolling_zscore`:** Currently it always z-scores. Add a `raw` parameter:
```python
def rolling_zscore(
    bucketed_days, contemp_ret, fwd_ret,
    window_days: int = 5, min_periods: int = 3,
    markout=None,
    raw: bool = False,  # NEW — if True, z_ofi = raw_ofi (no standardisation)
) -> StandardizedFeatures:
```

When `raw=True`, set `z_ofi = raw_ofi` (just stack the 3 signal types without z-scoring).

**Where to call:** After the per-bucket loop, add a new section:
```python
_section("STANDARDISATION ROBUSTNESS")
rob_df = _run_standardisation_robustness(decomposed, "1min", schemes, verbose)
results["standardisation_robustness"] = rob_df
```

### 8.2.2 Forward Returns for Intraday

**Problem:** `compute_intraday_returns` produces `forward_returns` but the pipeline only evaluates `"contemp"` for intraday buckets.

**File:** `src/run_pipeline.py`

**Change:** In `_run_horse_race_for_bucket`, add `"forward"` to intraday return types:
```python
def _run_horse_race_for_bucket(...):
    is_daily = BUCKET_MINUTES[bucket_size] is None
    return_types = ["contemp", "forward"]   # was: ["contemp"]
    if is_daily and split.train.clcl is not None:
        return_types.extend(["clcl", "clop", "tm_opcl"])
```

That's it. `run_horse_race` already handles the `"forward"` return_type. `_get_returns` already maps it to `forward_returns`.

### 8.2.3 Agent 4 — Evaluation Agent (Stratified Feedback)

**Problem:** The orchestrator computes overall R^2 but never feeds stratified R^2 patterns (by time-of-day, liquidity, volatility) back to the hypothesis agent. Proposal says Agent 4 does this to help Agent 1 propose more targeted schemes.

**Files:** `src/agents/orchestrator.py`, `src/agents/hypothesis_agent.py`

**New function in `orchestrator.py`:**
```python
def _compute_stratified_feedback(
    split: DataSplit,
    results: list[ApproachAResult],
    verbose: bool,
) -> dict[str, pd.DataFrame]:
```

**Implementation:**
1. Import `tag_strata, stratified_oos_r2` from `eval.stratification`
2. Call `tag_strata(split.val)` to get the strata DataFrame
3. For each result in `results` (top 3 by combined R^2):
   - Call `stratified_oos_r2(result, strata_df, "time_of_day")`
   - Call `stratified_oos_r2(result, strata_df, "liquidity_q")`
   - Call `stratified_oos_r2(result, strata_df, "volatility_q")`
4. Return `{stratum_col: DataFrame of per-scheme per-stratum R^2}`

**New function in `orchestrator.py`:**
```python
def _format_stratified_patterns(
    strat_feedback: dict[str, pd.DataFrame],
) -> str:
```

Format into a text block for the hypothesis prompt:
```
Stratified OOS R² patterns (top schemes):
  Time of day: {scheme_name} — open: 0.12, midday: 0.08, close: 0.15
  Liquidity: {scheme_name} — Q1: 0.09, Q2: 0.11, Q3: 0.14, Q4: 0.18
  ...
```

**Change to `run_orchestrator` loop (round 2+):**
After evaluating results in each round, compute stratified feedback:
```python
strat_feedback = _compute_stratified_feedback(split, all_results[:3], verbose)
strat_text = _format_stratified_patterns(strat_feedback)
```

**Change to `build_hypothesis_prompt` in `hypothesis_agent.py`:**
Add an optional `stratified_patterns: str = None` parameter. When provided, append it to the prompt after the current rankings section. This tells Agent 1 things like "exponential decay performs well at close but poorly at open" — guiding it toward time-conditional or regime-aware proposals.

```python
def build_hypothesis_prompt(
    round_results, round_num, rejected=None,
    stratified_patterns: str = None,  # NEW
) -> str:
```

**In the orchestrator, pass it:**
```python
prompt = build_hypothesis_prompt(
    round_results, round_num,
    rejected=all_rejected,
    stratified_patterns=strat_text,  # NEW
)
```

### 8.2.4 Weight Stability Analysis

**Problem:** No code tracks how PLS/elastic-net weights change as the training window expands.

**New file:** `src/eval/weight_stability.py`

**Functions:**

```python
def compute_weight_stability(
    features: StandardizedFeatures,
    scheme: WeightingScheme,
    signal_type: str = "trade",
    step_days: int = 21,        # ~1 month increments
    min_train_days: int = 63,   # ~3 months minimum
) -> pd.DataFrame:
```

**Implementation:**
1. Get unique dates from `features.dates`
2. Starting from `min_train_days`, expand the training window by `step_days` at each step
3. At each step:
   - Extract z_ofi for the signal type up to the current date boundary
   - Extract corresponding returns
   - `deepcopy` the scheme, call `fit()`, call `get_weights()`
   - Store the weight vector
4. Compute between consecutive weight snapshots:
   - Cosine similarity: `cos_sim = (w_prev @ w_curr) / (||w_prev|| * ||w_curr||)`
   - L2 distance: `||w_curr - w_prev||_2`
   - Max absolute weight change: `max(|w_curr - w_prev|)`
5. Return DataFrame with columns: `window_end_date, weights, cosine_sim, l2_dist, max_change`

```python
def summarize_stability(
    stability_df: pd.DataFrame,
) -> dict:
```

Returns `{mean_cosine_sim, std_cosine_sim, mean_l2, n_windows}`.

**Integration into `run_pipeline.py`:**

New helper:
```python
def _run_weight_stability(
    decomposed: list,
    bucket_size: str,
    verbose: bool,
) -> pd.DataFrame:
```

- Build features (full, unsplit) for the stock
- Run `compute_weight_stability` for PLS and ElasticNet (Tier d and Tier K schemes)
- Also run for EqualWeight as a trivial baseline (stability = 1.0)
- Return summary table

**Where to call:** After stratification, new section:
```python
_section("WEIGHT STABILITY")
stability_df = _run_weight_stability(decomposed, "1min", verbose)
results["weight_stability"] = stability_df
```

### 8.2.5 Plotting / Figure Generation

**New file:** `src/viz.py` (single file, not a package — keeps it simple)

**Functions:**

```python
def plot_r2_heatmap(
    horse_race_results: dict[str, pd.DataFrame],
    output_path: str,
) -> None:
```
- Input: `{bucket_size: horse_race_df}` from the pipeline
- Rows: schemes, Columns: bucket sizes
- Cell values: `oos_r2_combined` for `contemp` return type
- Uses `matplotlib.pyplot.imshow` or `seaborn.heatmap`
- Saves to `{output_path}/r2_heatmap.pdf`

```python
def plot_weight_profiles(
    horse_race_results: dict[str, pd.DataFrame],
    split: DataSplit,
    schemes: list[WeightingScheme],
    output_path: str,
) -> None:
```
- For top 3 schemes, plot fitted w_k vs level k for each signal type (3 subplots: trade, cancel, submit)
- Shows whether decay shapes differ across signal types
- Saves to `{output_path}/weight_profiles.pdf`

```python
def plot_pnl_cumulative(
    pnl_results: dict,
    output_path: str,
) -> None:
```
- Daily cumulative net PnL for top 3-5 schemes
- Uses `daily_pnl_timeseries` from `eval.pnl`
- Saves to `{output_path}/pnl_cumulative.pdf`

```python
def plot_stratification_breakdown(
    strata_results: dict[str, pd.DataFrame],
    output_path: str,
) -> None:
```
- Grouped bar charts: R^2 by time-of-day / liquidity_q / volatility_q for top schemes
- One figure per stratum type
- Saves to `{output_path}/strata_{col}.pdf`

```python
def plot_agentic_vs_ablation(
    agentic_results: dict,
    ablation_df: pd.DataFrame,
    output_path: str,
) -> None:
```
- Bar chart: best R^2 by method (agentic, random, grid, Bayesian)
- Saves to `{output_path}/agentic_vs_ablation.pdf`

```python
def plot_cross_impact(
    cross_df: pd.DataFrame,
    output_path: str,
) -> None:
```
- Per-stock bar chart: own-only R^2 vs own+cross R^2
- Saves to `{output_path}/cross_impact.pdf`

```python
def plot_weight_stability(
    stability_df: pd.DataFrame,
    output_path: str,
) -> None:
```
- Cosine similarity over time for PLS/elastic-net
- Line plot with one line per scheme
- Saves to `{output_path}/weight_stability.pdf`

```python
def generate_all_figures(
    results: dict,
    output_path: str,
) -> None:
```
- Master function: calls all the above, skipping any where input is None/empty
- Called from `main()` at the end if `output_dir` is provided

**Integration into `run_pipeline.py`:**
```python
if output_dir is not None:
    from .viz import generate_all_figures
    generate_all_figures(results, output_dir)
```

### 8.2 Summary of Changes

| Gap | File(s) | New code | Estimated lines |
|-----|---------|----------|-----------------|
| Standardisation robustness | `run_pipeline.py`, `data/standardize.py` | `_run_standardisation_robustness()`, `raw` param | ~50 |
| Forward returns | `run_pipeline.py` | One line change in `_run_horse_race_for_bucket` | 1 |
| Agent 4 | `agents/orchestrator.py`, `agents/hypothesis_agent.py` | `_compute_stratified_feedback()`, `_format_stratified_patterns()`, prompt param | ~80 |
| Weight stability | `eval/weight_stability.py` (new), `run_pipeline.py` | `compute_weight_stability()`, `summarize_stability()`, `_run_weight_stability()` | ~100 |
| Plotting | `viz.py` (new) | 7 plot functions + `generate_all_figures()` | ~250 |

---

## 8.3 — Fix Custom Scheme Test-Set Evaluation Bug

**Location:** `src/agents/orchestrator.py:229-244`

**The bug:**

When the agentic loop converges and the winning scheme is an LLM-proposed `CustomScheme`, `_find_scheme_by_name` tries to look it up in `SCHEME_REGISTRY`. Custom schemes are never registered there (they're built dynamically by `data_agent.build_custom_scheme`), so it returns `None`, and test-set evaluation is silently skipped.

```python
# Current broken code (line 229-244):
def _find_scheme_by_name(name, all_results, split, return_type):
    from ..schemes.base import SCHEME_REGISTRY
    if name in SCHEME_REGISTRY:
        return SCHEME_REGISTRY[name]()
    return None  # <-- CustomScheme always hits this
```

**The fix — two parts:**

### Part A: Store CustomScheme objects alongside results

**Change `RoundResult` dataclass** (line 8-12):

Add a new field to store the actual scheme objects:
```python
@dataclass
class RoundResult:
    round_num: int
    proposals: list[dict] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    results: list[ApproachAResult] = field(default_factory=list)
    custom_schemes: dict[str, WeightingScheme] = field(default_factory=dict)  # NEW
    rankings: pd.DataFrame = field(default_factory=pd.DataFrame)
    top_scheme: str = ""
```

**In the round 2+ branch of `run_orchestrator`** (after line 168):

After `evaluate_custom_schemes` returns, capture the built scheme objects:
```python
new_results = evaluate_custom_schemes(split, accepted, return_type=return_type)
rr.results = new_results

# Store the custom scheme objects for later test-set evaluation
for proposal in accepted:
    try:
        scheme = build_custom_scheme(proposal)
        rr.custom_schemes[proposal["name"]] = scheme
    except Exception:
        continue
```

Actually, `evaluate_custom_schemes` already builds the scheme internally. To avoid building twice, modify `evaluate_custom_schemes` to also return the scheme objects:

**Change in `data_agent.py`:**
```python
def evaluate_custom_schemes(
    split: DataSplit,
    proposals: list[dict],
    return_type: str = "contemp",
) -> tuple[list[ApproachAResult], dict[str, CustomScheme]]:  # CHANGED return type
    results = []
    scheme_map = {}
    for proposal in proposals:
        try:
            scheme = build_custom_scheme(proposal)
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
            scheme_map[proposal["name"]] = scheme
        except Exception:
            continue
    return results, scheme_map
```

**Update call site in `orchestrator.py`:**
```python
new_results, new_schemes = evaluate_custom_schemes(split, accepted, return_type=return_type)
rr.results = new_results
rr.custom_schemes = new_schemes
```

### Part B: Fix `_find_scheme_by_name` to check stored custom schemes

**Replace `_find_scheme_by_name`** (lines 229-244):

```python
def _find_scheme_by_name(
    name: str,
    round_results: list[RoundResult],
) -> WeightingScheme | None:
    """Find a scheme by name — checks registry first, then stored custom schemes."""
    from ..schemes.base import SCHEME_REGISTRY

    # Standard schemes
    if name in SCHEME_REGISTRY:
        return SCHEME_REGISTRY[name]()

    # Custom schemes stored during the agentic loop
    for rr in reversed(round_results):
        if name in rr.custom_schemes:
            return rr.custom_schemes[name]

    return None
```

**Update the call site** (around line 211):

```python
best_scheme_obj = _find_scheme_by_name(best_name, round_results)  # pass round_results, not all_results
```

### Part C: Update `merge_results` callers

No changes needed — `merge_results` only uses `ApproachAResult` objects (not scheme objects), so it continues to work as-is.

### Summary of Changes for 8.3

| File | Change | Lines |
|------|--------|-------|
| `agents/orchestrator.py` | Add `custom_schemes` field to `RoundResult` | 1 line |
| `agents/orchestrator.py` | Update `_find_scheme_by_name` to search `round_results` | Replace 15 lines |
| `agents/orchestrator.py` | Update call site to pass `round_results` | 1 line |
| `agents/orchestrator.py` | Capture `new_schemes` from `evaluate_custom_schemes` | 2 lines |
| `agents/data_agent.py` | Return `scheme_map` from `evaluate_custom_schemes` | ~5 lines |

**Verification:** Run orchestrator in dry-run mode. The 3 hardcoded proposals include schemes not in `SCHEME_REGISTRY`. If one of them wins (becomes top-ranked for 2 rounds), test-set evaluation should now succeed instead of being silently skipped. Check that `test_result` is not `None` in the returned dict.

---

## Dependency Order

```
8.3 (bug fix)           — independent, do first
8.2.2 (forward returns) — one-line change, do early
8.2.1 (std robustness)  — needs small change to standardize.py
8.1.3 (best combo)      — simple wiring, no deps
8.1.4 (multi-stock)     — largest piece, needs universe.csv
8.2.3 (Agent 4)         — after 8.3 since both touch orchestrator.py
8.2.4 (weight stability)— new file, independent
8.2.5 (plotting)        — do last, needs results from above
```
