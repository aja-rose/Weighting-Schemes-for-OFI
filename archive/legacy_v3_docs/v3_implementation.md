# V3 Pipeline: Implementation Plan & Scaffold

---

## 1. Plan Summary

The OFI weighting schemes project has evolved through 3 proposal versions. The existing code (Phase 0–4) was built for v1. V3 adds: OFI signal decomposition (trade/cancel/submit), multiple bucket sizes, markout returns, Approach A two-stage evaluation, PLS, power-law decay, and a degrees-of-freedom ladder. This document defines the full `src/` pipeline architecture.

**Phase 1 (complete):** Data layer + core evaluation framework (config, data/*, schemes/*, eval/*, run_pipeline).  
**Phase 2 (complete):** Scheme stubs filled, stratification, PnL, cross-impact, estimation specs, agentic system, ablation, multi-stock — all implemented.

---

## 2. Directory Structure

```
src/
├── __init__.py
├── config.py                          ✅ implemented
│
├── data/                              ✅ all implemented
│   ├── __init__.py
│   ├── loader.py
│   ├── decompose.py
│   ├── bucket.py
│   ├── returns.py
│   ├── standardize.py
│   └── split.py
│
├── schemes/                           ✅ all implemented
│   ├── __init__.py
│   ├── base.py
│   ├── tier0.py
│   ├── tier1.py
│   ├── tier_d.py                      ✅ PLS implemented
│   └── tier_k.py                      ✅ elastic net / ridge / lasso implemented
│
├── eval/                              ✅ all implemented
│   ├── __init__.py
│   ├── ols.py                         ✅ implemented
│   ├── metrics.py                     ✅ implemented
│   ├── approach_a.py                  ✅ implemented
│   ├── statistical_tests.py           ✅ implemented
│   ├── stratification.py              ✅ implemented
│   ├── cross_impact.py                ✅ implemented
│   ├── estimation_specs.py            ✅ implemented
│   └── pnl.py                         ✅ implemented
│
├── agents/                            ✅ all implemented
│   ├── __init__.py
│   ├── orchestrator.py                ✅ implemented — main agentic loop
│   ├── hypothesis_agent.py            ✅ implemented — LLM scheme proposer
│   ├── code_validator.py              ✅ implemented — sandbox validator
│   ├── data_agent.py                  ✅ implemented — compute weights + signals
│   └── ablation.py                    ✅ implemented — random/grid/Bayesian baselines
│
├── multi/                             ✅ all implemented
│   ├── __init__.py
│   ├── universe.py                    ✅ implemented — stock universe + GICS metadata
│   ├── runner.py                      ✅ implemented — per-stock pipeline + Hoffman2 jobs
│   └── aggregate.py                   ✅ implemented — cross-stock result aggregation
│
└── run_pipeline.py                    ✅ implemented
```

---

## 3. File-by-File Scaffold

---

### `src/__init__.py`

Empty. Makes `src` a package.

---

### `src/config.py`

**Purpose:** Central constants and defaults used across all modules.

**Contents:**

| Name | Type | Value / Description |
|------|------|---------------------|
| `N_LEVELS` | int | `10` — order book depth |
| `SIGNAL_TYPES` | list[str] | `["trade", "cancel", "submit"]` |
| `SIGNAL_IDX` | dict | `{"trade": 0, "cancel": 1, "submit": 2}` |
| `BUCKET_SIZES` | list[str] | `["1min", "5min", "10min", "15min", "30min", "1d"]` |
| `BUCKET_MINUTES` | dict | `{"1min": 1, "5min": 5, ..., "1d": None}` |
| `MARKET_OPEN_SEC` | int | `34200` (9:30 AM) |
| `MARKET_CLOSE_SEC` | int | `57600` (4:00 PM) |
| `OPEN_END_SEC` | int | `37800` (10:30 AM — end of "open" window) |
| `CLOSE_START_SEC` | int | `54000` (3:00 PM — start of "close" window) |
| `EVENT_SUBMISSION` | int | `1` |
| `EVENT_CANCEL_PARTIAL` | int | `2` |
| `EVENT_CANCEL_FULL` | int | `3` |
| `EVENT_EXEC_VISIBLE` | int | `4` |
| `EVENT_EXEC_HIDDEN` | int | `5` |
| `TRADE_EVENTS` | tuple | `(4, 5)` |
| `CANCEL_EVENTS` | tuple | `(2, 3)` |
| `SUBMIT_EVENTS` | tuple | `(1,)` |
| `ZSCORE_WINDOW_DEFAULT` | int | `5` (trading days) |
| `ZSCORE_WINDOW_ROBUST` | int | `20` |
| `SPLIT_TRAIN_END` | str | `"2023-06-30"` (Option A default) |
| `SPLIT_VAL_END` | str | `"2024-03-31"` |
| `SPLIT_RATIOS` | tuple | `(0.6, 0.2, 0.2)` (fallback for small samples) |

---

### `src/data/__init__.py`

Empty.

---

### `src/data/loader.py`

**Purpose:** Load raw LOBSTER message + orderbook file pairs into a structured dataclass.

**Dataclass:**

```
RawDay
    date: str                      # "2016-01-28"
    ticker: str                    # "PSA"
    timestamps: ndarray            # (n_events,) float — seconds after midnight
    event_types: ndarray           # (n_events,) int — 1,2,3,4,5
    order_ids: ndarray             # (n_events,) int
    sizes: ndarray                 # (n_events,) int — order size in shares
    prices: ndarray                # (n_events,) int — price * 10000
    directions: ndarray            # (n_events,) int — 1 (bid/buy side) or -1 (ask/sell side)
    ask_prices: ndarray            # (n_events, K) int — post-event ask prices at levels 1..K
    ask_sizes: ndarray             # (n_events, K) int
    bid_prices: ndarray            # (n_events, K) int
    bid_sizes: ndarray             # (n_events, K) int
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `load_lobster_day` | `(msg_path: str, book_path: str, n_levels: int = 10) -> RawDay` | Parse one message+orderbook CSV pair. Extracts all columns, computes bid/ask arrays from interleaved orderbook format. |
| `discover_trading_days` | `(data_dir: str, ticker: str = None) -> list[tuple[str, str, str]]` | Scan directory for `{TICKER}_{DATE}_*_message_*.csv` / `orderbook_*.csv` pairs. Returns sorted list of `(date_str, msg_path, book_path)`. Auto-detects ticker from filenames if not provided. |
| `load_all_days` | `(data_dir: str, ticker: str = None, n_levels: int = 10) -> list[RawDay]` | Convenience: discover + load all days. |

---

### `src/data/decompose.py`

**Purpose:** Decompose raw events into 3 signal types (trade, cancel, submit) at each of K levels. This is the core novel piece — converting event-level data into the 3 × K feature matrix per time step.

**Dataclass:**

```
DecomposedDay
    date: str
    ticker: str
    timestamps: ndarray            # (n_events,) — RTH events only
    trade_ofi: ndarray             # (n_events, K) — signed trade flow per level
    cancel_ofi: ndarray            # (n_events, K) — signed cancel flow per level
    submit_ofi: ndarray            # (n_events, K) — signed submit flow per level
    bid_sizes: ndarray             # (n_events, K) — post-event book state
    ask_sizes: ndarray             # (n_events, K)
    mid_price: ndarray             # (n_events,) — (best_bid + best_ask) / 2 in dollars
    spread: ndarray                # (n_events,) — best_ask - best_bid in dollars
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `decompose_day` | `(raw: RawDay) -> DecomposedDay` | Main entry point. Filters to RTH, maps each event to signal type + level, assigns signed OFI contribution. Returns DecomposedDay with 3 sparse OFI matrices. |
| `_map_price_to_level` | `(price: int, book_prices: ndarray, n_levels: int) -> int` | Find which level k (0-indexed, 0..K-1) a price corresponds to in a set of book prices. Returns -1 if not found within top K. |
| `_compute_ofi_arrays` | `(raw: RawDay, rth_mask: ndarray) -> tuple[ndarray, ndarray, ndarray]` | Vectorized core: for each RTH event, populate trade_ofi, cancel_ofi, submit_ofi. |

**Level-mapping logic (empirically verified on PSA sample):**

| Event type | Direction=1 (bid side) | Direction=-1 (ask side) |
|-----------|----------------------|------------------------|
| Submit (1) | Match price in POST-event bid_prices → +size at level k | Match price in POST-event ask_prices → -size at level k |
| Cancel (2,3) | Match price in PRE-event bid_prices → -size at level k | Match price in PRE-event ask_prices → +size at level k |
| Trade (4,5) | Sell aggressor hits bid → match PRE-event bid_prices → -size at level k | Buy aggressor hits ask → match PRE-event ask_prices → +size at level k |

**Sign convention:** positive = buy pressure (good for price).

---

### `src/data/bucket.py`

**Purpose:** Aggregate event-level decomposed OFI into fixed-frequency time buckets.

**Dataclass:**

```
BucketedDay
    date: str
    ticker: str
    bucket_size: str               # "1min", "5min", ..., "1d"
    n_buckets: int
    bucket_start_sec: ndarray      # (n_buckets,) — start time of each bucket
    trade_ofi: ndarray             # (n_buckets, K) — summed within bucket
    cancel_ofi: ndarray            # (n_buckets, K)
    submit_ofi: ndarray            # (n_buckets, K)
    avg_bid_sizes: ndarray         # (n_buckets, K) — mean book state within bucket
    avg_ask_sizes: ndarray         # (n_buckets, K)
    open_price: ndarray            # (n_buckets,) — first mid-price in bucket
    close_price: ndarray           # (n_buckets,) — last mid-price in bucket
    spread_avg: ndarray            # (n_buckets,) — mean spread in bucket
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `bucket_day` | `(decomposed: DecomposedDay, bucket_size_min: int) -> BucketedDay` | Assign each event to a time bin, SUM signed OFI per signal type per level within each bin. Compute open/close prices and mean book sizes. |
| `bucket_day_daily` | `(decomposed: DecomposedDay) -> BucketedDay` | Full-day single bucket (n_buckets=1). |
| `bucket_all_days` | `(days: list[DecomposedDay], bucket_size: str) -> list[BucketedDay]` | Convenience: process all days at a given bucket size. Dispatches to `bucket_day` or `bucket_day_daily`. |

**Expected bucket counts per day (6.5hr trading session):**
- 1min → 390, 5min → 78, 10min → 39, 15min → 26, 30min → 13, 1d → 1

---

### `src/data/returns.py`

**Purpose:** Compute returns aligned with bucketed OFI features — both contemporaneous (within-bucket) and forward-looking (markout).

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `compute_intraday_returns` | `(bucketed_days: list[BucketedDay]) -> tuple[ndarray, ndarray]` | For intraday buckets: contemporaneous return = (close - open) / open within bucket; forward return = next bucket's close vs this bucket's close. Returns `(contemp, forward)` each shape `(total_buckets,)`. Cross-day boundaries → NaN. |
| `compute_markout_returns` | `(daily_buckets: list[BucketedDay]) -> tuple[ndarray, ndarray, ndarray]` | For daily buckets only. `CLCL[t]` = (close_{t+1} - close_t) / close_t. `CLOP[t]` = (open_{t+1} - close_t) / close_t. `tm_OPCL[t]` = (close_{t+1} - open_{t+1}) / open_{t+1}. Last day → NaN. Returns `(clcl, clop, tm_opcl)` each shape `(n_days,)`. |

---

### `src/data/standardize.py`

**Purpose:** Rolling z-score standardisation per signal type, per level, using a trailing window of trading days.

**Dataclass:**

```
StandardizedFeatures
    dates: list[str]               # date label per row
    bucket_indices: ndarray        # (T,) — bucket index within its day
    z_ofi: ndarray                 # (T, 3, K) — standardised features. Axis 1 = [trade, cancel, submit]
    raw_ofi: ndarray               # (T, 3, K) — unstandardised (for robustness checks)
    contemp_returns: ndarray       # (T,)
    forward_returns: ndarray       # (T,)
    clcl: ndarray or None          # (T,) — only for daily bucket
    clop: ndarray or None
    tm_opcl: ndarray or None
    avg_bid_sizes: ndarray         # (T, K) — for data-dependent schemes
    avg_ask_sizes: ndarray         # (T, K)
    spread_avg: ndarray            # (T,) — for PnL transaction costs
    bucket_size: str
    zscore_window: int
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `rolling_zscore` | `(bucketed_days: list[BucketedDay], contemp_ret: ndarray, fwd_ret: ndarray, window_days: int = 5, min_periods: int = 3, markout: tuple = None) -> StandardizedFeatures` | For each bucket at time t: `z_{t,j,k} = (OFI_{t,j,k} - mu) / sigma` where mu, sigma are computed over all buckets in the trailing `window_days` trading days. Strictly trailing (no look-ahead). First `min_periods` days get NaN z-scores. Near-zero sigma → z-score set to 0. |

---

### `src/data/split.py`

**Purpose:** Partition data into train / validation / test segments by date.

**Dataclass:**

```
DataSplit
    train: StandardizedFeatures
    val: StandardizedFeatures
    test: StandardizedFeatures
    train_dates: list[str]
    val_dates: list[str]
    test_dates: list[str]
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `temporal_split` | `(features: StandardizedFeatures, split_dates: tuple[str, str] = None, split_ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> DataSplit` | Split by date. If `split_dates=(train_end, val_end)` given, use those cutoffs. Otherwise apply ratios to unique dates. Returns DataSplit with 3 subsets. |

---

### `src/schemes/__init__.py`

**Purpose:** Re-export all scheme classes and a `get_all_schemes()` convenience function.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `get_all_schemes` | `() -> list[WeightingScheme]` | Return instances of all implemented schemes. |
| `get_schemes_by_tier` | `(tier: int) -> list[WeightingScheme]` | Filter by DoF tier. |

---

### `src/schemes/base.py`

**Purpose:** Abstract base class defining the interface all weighting schemes must satisfy.

**Class: `WeightingScheme` (ABC)**

| Attribute/Method | Type/Signature | Purpose |
|----------|-----------|---------|
| `name` | str (class attr) | Human-readable scheme name |
| `tier` | int (class attr) | DoF tier: 0, 1, or 10 (K) |
| `n_params` | int (class attr) | Number of free parameters |
| `fit` | `(z_ofi_j: ndarray, returns: ndarray = None, bid_sizes: ndarray = None, ask_sizes: ndarray = None) -> None` | Fit weights from training data. `z_ofi_j` is `(T_train, K)` for ONE signal type. |
| `get_weights` | `() -> ndarray` | Return weight vector `w` of shape `(K,)`. |
| `transform` | `(z_ofi_j: ndarray) -> ndarray` | Apply weights: `(T, K) @ (K,) -> (T,)`. Default implementation: `z_ofi_j @ self.get_weights()`. |

**Registry dict:** `SCHEME_REGISTRY: dict[str, type[WeightingScheme]]` — auto-populated by subclasses.

---

### `src/schemes/tier0.py`

**Purpose:** Zero-parameter unsupervised schemes.

**Classes:**

| Class | `n_params` | Description |
|-------|-----------|-------------|
| `EqualWeight` | 0 | `w_k = 1/K`. No fitting needed. |
| `PCAIntegrated` | 0 | Fit PCA on training OFI, extract PC1 loadings as weights. Optional queue-depth normalization following Cont et al. (2023). Sign convention: flip if majority of loadings negative. |

**PCAIntegrated.fit details:** Takes `z_ofi_j (T, K)` and optionally `bid_sizes`, `ask_sizes` for queue-depth normalization. Fits `sklearn.decomposition.PCA(n_components=1)`. Stores explained variance ratio for reporting.

---

### `src/schemes/tier1.py`

**Purpose:** One-parameter parametric decay schemes and zero-tuning data-dependent schemes.

**Classes:**

| Class | `n_params` | Description |
|-------|-----------|-------------|
| `PowerLawDecay` | 1 | `w_k ∝ k^(-α)`, tune `α > 0` via temporal validation. **NEW** — not in old codebase. Special case α=1 is inverse-level. |
| `ExponentialDecay` | 1 | `w_k ∝ exp(-λk)`, tune `λ > 0` via temporal validation. Adapted from Phase 1. |
| `VolumeProportional` | 0* | `w_k = V_k / ΣV_j` where `V_k = mean(\|OFI_k\|)` over training window. Data-dependent but no free tuning parameter. |
| `QueueProportional` | 0* | `w_k = Q_k / ΣQ_j` where `Q_k = mean(bid_size_k + ask_size_k)` over training window. |

**Hyperparameter tuning (PowerLawDecay, ExponentialDecay):** Within `fit()`, hold out the most recent 20% of the training data as a temporal validation fold. Grid-search over candidate values. Select the value maximizing validation R² from a simple OLS regression.

---

### `src/schemes/tier_d.py` (STUB)

**Purpose:** PLS — Partial Least Squares retaining `d ∈ {1, 2, 3}` components. Supervised dimension reduction.

**Classes:**

| Class | `n_params` | Description |
|-------|-----------|-------------|
| `PLSWeighting` | d | `sklearn.cross_decomposition.PLSRegression(n_components=d)`. Maximizes covariance between level OFIs and returns. **Not yet implemented** — `fit()` raises `NotImplementedError`. |

---

### `src/schemes/tier_k.py` (STUB)

**Purpose:** Fully supervised K-parameter schemes.

**Classes:**

| Class | `n_params` | Description |
|-------|-----------|-------------|
| `ElasticNetWeighting` | K | Elastic net on all K levels, with LASSO and Ridge as robustness checks. Adapted from Phase 1's `elastic_net_learned`. **Not yet implemented** — `fit()` raises `NotImplementedError`. |

---

### `src/eval/__init__.py`

Empty.

---

### `src/eval/ols.py`

**Purpose:** OLS regression helpers for both single-variable and multi-variable cases.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `ols_fit` | `(X: ndarray, y: ndarray) -> tuple[float, float]` | Univariate OLS: `y = alpha + beta * X`. Returns `(alpha, beta)`. Adapted from Phase 2. |
| `ols_predict` | `(X: ndarray, alpha: float, beta: float) -> ndarray` | Univariate prediction: `alpha + beta * X`. |
| `ols_fit_multi` | `(X: ndarray, y: ndarray) -> ndarray` | Multivariate OLS: `y = X_aug @ beta` where `X_aug` has prepended intercept column. `X` shape `(n, p)`. Returns `beta` shape `(p+1,)`. **NEW** — needed for Approach A second stage (p=3). |
| `ols_predict_multi` | `(X: ndarray, beta: ndarray) -> ndarray` | Multivariate prediction: prepend ones column, compute `X_aug @ beta`. |

---

### `src/eval/metrics.py`

**Purpose:** Out-of-sample forecast evaluation metrics.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `campbell_thompson_oos_r2` | `(actuals: ndarray, predictions: ndarray, historical_means: ndarray) -> float` | Campbell-Thompson (2008) OOS R²: `1 - SS_model / SS_null` where SS_null uses expanding historical mean, not ex-post sample mean. Adapted from Phase 2. |
| `in_sample_r2` | `(actuals: ndarray, predictions: ndarray) -> float` | Standard R²: `1 - SS_res / SS_tot`. For contemporaneous evaluation sanity checks. |

---

### `src/eval/approach_a.py`

**Purpose:** The Approach A two-stage evaluation framework — the core evaluation engine.

**Stage 1:** For each signal type (trade, cancel, submit), run the weighting scheme horse race independently. Each scheme produces a scalar aggregate signal.

**Stage 2:** Combine the 3 best aggregate signals via multivariate OLS:
`r_{t+h} = α + β₁·OFI_trade + β₂·OFI_cancel + β₃·OFI_submit + ε`

**Dataclass:**

```
ApproachAResult
    scheme_name: str               # scheme used (same for all 3 types in basic mode)
    weights_trade: ndarray         # (K,)
    weights_cancel: ndarray        # (K,)
    weights_submit: ndarray        # (K,)
    beta: ndarray                  # (4,) — [intercept, β_trade, β_cancel, β_submit]
    oos_r2_combined: float         # Second-stage OOS R²
    oos_r2_per_type: dict          # {"trade": float, "cancel": float, "submit": float}
    n_obs_train: int
    n_obs_eval: int
    actuals: ndarray               # For downstream DM tests
    predictions: ndarray
    historical_means: ndarray
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `evaluate_scheme_single_type` | `(scheme: WeightingScheme, z_ofi_j_train: ndarray, ret_train: ndarray, z_ofi_j_eval: ndarray, ret_eval: ndarray, bid_train: ndarray = None, ask_train: ndarray = None) -> tuple[ndarray, float, ndarray, ndarray, ndarray]` | Fit one scheme on one signal type. Returns `(weights, oos_r2, actuals, preds, hist_means)`. |
| `evaluate_approach_a` | `(split: DataSplit, scheme: WeightingScheme, return_type: str = "contemp", eval_segment: str = "val") -> ApproachAResult` | Full Approach A for one scheme: fit on all 3 signal types using training data, combine via second-stage OLS, evaluate on val (or test) segment. |
| `run_horse_race` | `(split: DataSplit, schemes: list[WeightingScheme], bucket_size: str, return_types: list[str] = None) -> pd.DataFrame` | Run every scheme across all signal types and return types. Returns a results table with columns: `scheme, return_type, oos_r2_trade, oos_r2_cancel, oos_r2_submit, oos_r2_combined, beta_trade, beta_cancel, beta_submit`. |
| `run_horse_race_best_combo` | `(split: DataSplit, schemes: list[WeightingScheme], return_type: str = "contemp") -> pd.DataFrame` | Advanced: try all combinations of (scheme_trade, scheme_cancel, scheme_submit) and report which combination maximizes combined OOS R². |

---

### `src/eval/statistical_tests.py`

**Purpose:** Statistical significance testing for scheme comparisons. Adapted from Phase 4.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `newey_west_variance` | `(d: ndarray, max_lag: int) -> float` | HAC variance estimator with Bartlett kernel. |
| `diebold_mariano` | `(errors_a: ndarray, errors_b: ndarray, horizon: int = 1) -> tuple[float, float]` | DM test for equal predictive accuracy. Returns `(dm_stat, p_value)`. |
| `pairwise_dm_tests` | `(results: list[ApproachAResult], alpha: float = 0.05) -> pd.DataFrame` | All pairwise DM tests with Bonferroni correction. |
| `model_confidence_set` | `(results: list[ApproachAResult], alpha: float = 0.10, n_bootstrap: int = 1000) -> dict` | Hansen-Lunde-Nason (2011) MCS. Returns `{mcs_members, p_values, elimination_order}`. |

---

### `src/run_pipeline.py`

**Purpose:** End-to-end pipeline runner. Demonstrates the full flow on the PSA 2016 sample data.

**Flow:**
1. Load all trading days from LOBSTER sample directory
2. Decompose each day → DecomposedDay
3. Bucket at 1-minute frequency → BucketedDay list
4. Compute intraday returns (contemporaneous + forward)
5. Rolling z-score standardisation (5-day window)
6. Three-way temporal split (60/20/20 by date)
7. Instantiate all Tier 0 + Tier 1 schemes
8. Run Approach A horse race on validation set
9. Print results table: scheme × signal type × OOS R²
10. (Optional) Run on test set with locked best scheme

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `main` | `(data_dir: str = None, bucket_size: str = "1min", verbose: bool = True) -> pd.DataFrame` | Run the full pipeline. Returns results DataFrame. |

**CLI usage:** `python3 src/run_pipeline.py --data-dir /path/to/LOBSTER --bucket-size 1min`

---

## 4. Data Flow Diagram

```
LOBSTER Files (message + orderbook CSVs)
        │
        ▼
  ┌─────────────┐
  │  loader.py   │  → RawDay (timestamps, event_types, sizes, prices, directions, book state)
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │ decompose.py │  → DecomposedDay (trade_ofi, cancel_ofi, submit_ofi — each (n_events, K))
  └──────┬───────┘
         │
         ▼
  ┌─────────────┐
  │  bucket.py   │  → BucketedDay (trade/cancel/submit_ofi at (n_buckets, K), prices, spread)
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │  returns.py  │  → contemp_returns, forward_returns, [clcl, clop, tm_opcl]
  └──────┬───────┘
         │
         ▼
  ┌────────────────┐
  │ standardize.py │  → StandardizedFeatures (z_ofi: (T, 3, K), returns, metadata)
  └──────┬─────────┘
         │
         ▼
  ┌─────────────┐
  │   split.py   │  → DataSplit (train / val / test StandardizedFeatures)
  └──────┬───────┘
         │
         ▼
  ┌──────────────────┐
  │  schemes/*.py     │  For each signal type j: scheme.fit(z_ofi[:, j, :]) → w_j of shape (K,)
  └──────┬────────────┘
         │
         ▼
  ┌──────────────────┐
  │  approach_a.py    │  Stage 1: OFI_j = z_ofi[:, j, :] @ w_j  (scalar per type)
  │                   │  Stage 2: r = α + β₁·OFI_trade + β₂·OFI_cancel + β₃·OFI_submit
  │                   │  → OOS R² on validation set
  └──────┬────────────┘
         │
         ▼
  ┌────────────────────┐
  │ statistical_tests  │  DM tests, Model Confidence Set → significance of scheme differences
  └────────────────────┘
```

---

## 5. Key Design Decisions

1. **OFI sign convention:** Positive = buy pressure throughout. Buy trade → +size, sell trade → -size. Bid submit → +size, ask submit → -size. Ask cancel → +size, bid cancel → -size.

2. **Aggregation within buckets:** SUM (not mean) of signed OFI. Captures total net flow, not average intensity.

3. **Standardisation:** Per signal-type, per level, trailing window only. Near-zero sigma → z-score = 0 (not Inf).

4. **Weight normalization:** Sum-to-unity is a display convention only. Since each weighted OFI feeds a regression that re-estimates β, only the direction of w matters (any positive rescaling is identical).

5. **Level mapping uses pre-event book for cancels/trades, post-event book for submissions.** Verified empirically: 100% match rate within top 10 levels on PSA sample.

6. **PSA sample compatibility:** The pipeline targets LOBSTER2 (2021–2025) but is built and tested on the existing LOBSTER1 PSA sample (2016). Same file format; only the date range and ticker differ.

---

## 6. Phase 2 Scaffold — Remaining Modules

Everything below has a file created but is empty or stubbed. This section specifies what goes inside each.

---

### `src/schemes/tier_d.py` — fill PLS stub

**Purpose:** Partial Least Squares retaining d ∈ {1, 2, 3} components. Supervised dimension reduction maximising covariance between level OFIs and returns. The natural supervised counterpart to PCA. Key novelty of the project.

**Class: `PLSWeighting(WeightingScheme)`**

| Attribute/Method | Type/Signature | Purpose |
|----------|-----------|---------|
| `name` | `"pls_weighting"` | |
| `tier` | 2 | |
| `n_params` | d (set at init) | |
| `_n_components` | int | Number of PLS components (1, 2, or 3) |
| `fit` | `(z_ofi_j, returns, ...)` | Use `sklearn.cross_decomposition.PLSRegression(n_components=d)`. Fit on training OFI (T, K) vs returns (T,). Extract x_weights from the fitted model as the level-weight vector. For d > 1, project OFI through all d components — the transform method must return a scalar, so store the full PLS model and use its predict method internally. |
| `get_weights` | `() -> ndarray` | For d=1: return the (K,) x_weights vector (normalised). For d > 1: return the x_weights of the first component as a representative summary; the actual transform uses the full PLS model. |
| `transform` | `(z_ofi_j) -> ndarray` | Override base: for d=1 use `z_ofi_j @ w`. For d > 1, use the fitted PLS model's `predict()` to map (T, K) → (T, 1) → (T,). |

**Hyperparameter selection:** Within `fit()`, select d ∈ {1, 2, 3} via temporal validation (hold out last 20% of training data, pick d maximising validation R²). Store `self.best_d_`.

---

### `src/schemes/tier_k.py` — fill elastic net stub

**Purpose:** Fully supervised K-parameter schemes. Elastic net on all K levels, with Ridge and LASSO as special cases.

**Class: `ElasticNetWeighting(WeightingScheme)`**

| Attribute/Method | Type/Signature | Purpose |
|----------|-----------|---------|
| `name` | `"elastic_net"` | |
| `tier` | 10 | |
| `n_params` | K = 10 | |
| `_alpha_grid` | ndarray | Regularisation strengths to search over |
| `_l1_ratio_grid` | ndarray | Mixing parameter: 0=Ridge, 1=LASSO, 0<x<1=elastic net |
| `fit` | `(z_ofi_j, returns, ...)` | Use `sklearn.linear_model.ElasticNetCV` or manual grid over (alpha, l1_ratio). Fit OFI levels (T, K) → returns (T,). The fitted regression coefficients become the weight vector. Temporal validation fold for hyperparameter selection (last 20% of training). |
| `get_weights` | `() -> ndarray` | Return the (K,) coefficient vector from the fitted elastic net, normalised to sum to 1 (absolute values). |

**Convenience subclasses (optional, same file):**

| Class | `l1_ratio` | Description |
|-------|-----------|-------------|
| `RidgeWeighting` | 0.0 | Pure L2 — shrinks toward equal contribution. Equivalent to multivariate MLOFI regression from Xu et al. (2019). |
| `LASSOWeighting` | 1.0 | Pure L1 — sparse level selection. |

---

### `src/eval/stratification.py` (new)

**Purpose:** Tag each observation with stratum labels (liquidity quartile, time of day, volatility regime) and compute stratified evaluation metrics. References proposal §3.12.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `classify_time_of_day` | `(bucket_start_sec: float) -> str` | Returns `"open"` (first 30 min), `"midday"`, or `"close"` (last 30 min) using `OPEN_END_SEC`, `CLOSE_START_SEC` from config. |
| `compute_liquidity_quartiles` | `(spread_avg: ndarray, window_buckets: int = 30) -> ndarray` | For each observation, compute average spread over trailing `window_buckets` (30 min at 1-min frequency), then quartile against full sample. Returns integer array in {1, 2, 3, 4}. |
| `compute_volatility_regime` | `(contemp_returns: ndarray, dates: list[str], trailing_days: int = 20) -> ndarray` | For each day, compute prior-day realised volatility (std of 1-min returns), quartile against trailing 20-day distribution. Returns integer array in {1, 2, 3, 4}. |
| `tag_strata` | `(features: StandardizedFeatures) -> pd.DataFrame` | Build a DataFrame with columns: `date, bucket_idx, time_of_day, liquidity_q, volatility_q`. One row per observation, aligned with z_ofi rows. |
| `stratified_oos_r2` | `(result: ApproachAResult, strata_df: pd.DataFrame, stratum_col: str) -> dict[str, float]` | Compute OOS R² within each stratum group. Returns `{stratum_label: oos_r2}`. |
| `run_stratified_horse_race` | `(split: DataSplit, schemes: list[WeightingScheme], stratum_col: str, return_type: str = "contemp") -> pd.DataFrame` | Horse race with per-stratum OOS R² columns. |

---

### `src/eval/cross_impact.py` (new)

**Purpose:** Cross-impact analysis — test whether stock i's OFI predicts stock j's return. References proposal §3.7. Requires multi-stock data.

**Dataclass:**

```
CrossImpactResult
    target_ticker: str
    source_tickers: list[str]
    sector: str
    oos_r2_own: float              # own-stock OFI only
    oos_r2_cross: float            # sector-average OFI only
    oos_r2_combined: float         # own + cross together
    beta_own: float
    beta_cross: float
    n_obs: int
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `compute_sector_avg_ofi` | `(stock_signals: dict[str, ndarray], sector_map: dict[str, str], exclude_ticker: str) -> ndarray` | For a given target stock, compute the equal-weighted average OFI signal across all other stocks in the same sector. `stock_signals` maps ticker → (T,) weighted OFI. Returns (T,) sector-average signal, or NaN where fewer than 2 peers available. |
| `evaluate_cross_impact` | `(target_split: DataSplit, own_signal_train: ndarray, own_signal_eval: ndarray, cross_signal_train: ndarray, cross_signal_eval: ndarray, ret_train: ndarray, ret_eval: ndarray) -> CrossImpactResult` | Fit 3 models: own-only, cross-only, combined. Compute OOS R² for each. Returns CrossImpactResult. |
| `run_cross_impact_analysis` | `(stock_splits: dict[str, DataSplit], scheme: WeightingScheme, sector_map: dict[str, str], return_type: str = "contemp") -> pd.DataFrame` | Full cross-impact analysis across all stocks. For each stock: fit scheme on own OFI, compute sector-average cross-signal, evaluate incremental R². Returns results table. |

**Two settings per the proposal:**
1. Contemporaneous: within-bucket cross-impact.
2. Forward-looking: daily OFI → next-day markout.

---

### `src/eval/estimation_specs.py` (new)

**Purpose:** Three estimation specifications from proposal §3.13 — pooled, by-liquidity-group, and hierarchical shrinkage.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `evaluate_pooled` | `(stock_splits: dict[str, DataSplit], scheme: WeightingScheme, return_type: str = "contemp") -> ApproachAResult` | Pool OFI and returns across all stocks, fit one set of weights jointly. This is the default single-stock behaviour applied to concatenated multi-stock data. |
| `evaluate_by_liquidity_group` | `(stock_splits: dict[str, DataSplit], scheme: WeightingScheme, liquidity_groups: dict[str, int], return_type: str = "contemp") -> dict[int, ApproachAResult]` | Fit weights separately per liquidity quartile. `liquidity_groups` maps ticker → quartile (1–4). Returns one ApproachAResult per group. |
| `evaluate_hierarchical` | `(stock_splits: dict[str, DataSplit], scheme: WeightingScheme, shrinkage: float = 0.5, return_type: str = "contemp") -> dict[str, ApproachAResult]` | For each stock: fit stock-level weights, then shrink toward the pooled estimate. `w_stock = shrinkage * w_pooled + (1 - shrinkage) * w_individual`. Returns one ApproachAResult per stock. Shrinkage parameter selected via validation R². |
| `compare_estimation_specs` | `(stock_splits: dict[str, DataSplit], scheme: WeightingScheme, liquidity_groups: dict[str, int]) -> pd.DataFrame` | Run all 3 specs, return comparison table with columns: `spec, scheme, ticker_or_group, oos_r2_combined`. |

---

### `src/eval/pnl.py` (new)

**Purpose:** Signal-based PnL simulation with explicit transaction costs. References proposal §3.10.

**Dataclass:**

```
PnLResult
    scheme_name: str
    return_type: str
    n_trades: int
    gross_sharpe: float
    net_sharpe: float
    gross_pnl: float               # cumulative
    net_pnl: float                 # cumulative
    avg_daily_turnover: float
    breakeven_spread: float        # spread at which net Sharpe = 0
    daily_pnl: ndarray             # (n_days,) net daily PnL series
    hit_rate: float
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `simulate_pnl` | `(signal: ndarray, returns: ndarray, spread: ndarray, threshold: float = 0.0, fee_per_share: float = 0.003) -> PnLResult` | Core PnL engine. Position = +1 if signal > threshold, −1 if signal < −threshold, 0 otherwise. Gross PnL = position × return. Cost per trade = half-spread at entry + half-spread at exit + fee_per_share (converted to return units using mid-price). Net PnL = gross − cost. Computes Sharpe on daily-aggregated net PnL. |
| `compute_breakeven_spread` | `(signal: ndarray, returns: ndarray, threshold: float = 0.0) -> float` | Binary-search for the spread at which net Sharpe = 0. Returns spread in dollars. |
| `run_pnl_analysis` | `(split: DataSplit, schemes: list[WeightingScheme], return_type: str = "contemp", threshold: float = 0.0) -> pd.DataFrame` | Run PnL for all schemes. Fit each scheme on training data, compute signal on test data, simulate PnL. Returns table with columns: `scheme, n_trades, gross_sharpe, net_sharpe, breakeven_spread, hit_rate`. |
| `daily_pnl_timeseries` | `(result: PnLResult) -> pd.DataFrame` | Convert PnLResult.daily_pnl into a DataFrame with columns: `date, daily_net_pnl, cumulative_pnl`. For plotting. |

**Transaction cost model (per the proposal):**
- Half-spread at entry and exit using contemporaneous quoted spread from LOBSTER.
- $0.003/share Nasdaq liquidity-taking fee.
- Immediate fills at quoted prices assumed.

---

### `src/agents/__init__.py` (new)

Empty. Makes `agents` a package.

---

### `src/agents/orchestrator.py` (new)

**Purpose:** Main agentic loop managing the hypothesis–evaluation cycle. Adapts Phase 3 orchestrator for v3's Approach A and signal decomposition. References proposal §3.8.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `run_orchestrator` | `(split: DataSplit, max_rounds: int = 5, dry_run: bool = False, model: str = "claude-sonnet-4-6", output_dir: str = None, verbose: bool = True) -> dict` | Main loop. Round 1: evaluates the standard scheme menu (Tier 0, 1, d, K) via Approach A. Subsequent rounds: calls hypothesis agent with prior results, validates proposals, evaluates new schemes, checks convergence. Returns `{rounds: list[RoundResult], final_rankings: DataFrame, converged: bool}`. |
| `check_convergence` | `(round_results: list[dict], n_stable: int = 2) -> bool` | Top-ranked scheme (by combined validation R²) is the same for `n_stable` consecutive rounds. |
| `freeze_and_evaluate_test` | `(split: DataSplit, best_scheme: WeightingScheme, return_type: str = "contemp") -> ApproachAResult` | After convergence: lock the best scheme, evaluate exactly once on the test set. Returns the pre-registered test result. |

**Dataclass:**

```
RoundResult
    round_num: int
    proposals: list[dict]          # from hypothesis agent
    accepted: list[str]            # scheme names that passed validation
    rejected: list[dict]           # {name, reason} for failed proposals
    results: list[ApproachAResult]
    rankings: pd.DataFrame         # sorted by oos_r2_combined
    top_scheme: str
```

**Loop structure:**
1. If round 1: instantiate standard schemes from `get_all_schemes()`, evaluate via `evaluate_approach_a`.
2. If round 2+: call hypothesis agent → code validator → data agent → evaluate.
3. Merge new results into cumulative rankings.
4. Check convergence. If stable for 2 rounds, freeze and evaluate test set.
5. If max_rounds reached without convergence, take current best.

---

### `src/agents/hypothesis_agent.py` (new)

**Purpose:** LLM-based scheme proposer. Reads prior evaluation results and proposes 1–3 refined or conditional schemes. Adapted from Phase 3 for v3's signal decomposition. References proposal §3.8 (Agent 1).

**Constants:**

| Name | Purpose |
|------|---------|
| `SYSTEM_PROMPT` | Instructs the LLM: expert in market microstructure, proposes weighting schemes as JSON. Updated for v3: mentions signal decomposition (trade/cancel/submit), Approach A two-stage structure, and that weights are per-signal-type. |

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `build_hypothesis_prompt` | `(round_results: list[RoundResult], round_num: int, rejected: list[dict] = None) -> str` | Build the user-message prompt. Includes: current rankings table (per-signal-type R² and combined R²), weight vectors of top schemes, patterns across signal types (e.g. "trade OFI favours exponential decay but cancel OFI favours equal weight"), and any rejected proposals with reasons. |
| `call_hypothesis_agent` | `(prompt: str, model: str = "claude-sonnet-4-6") -> str` | Call the Anthropic API with system + user prompt. Returns raw response text. |
| `parse_proposals` | `(response: str) -> list[dict]` | Extract JSON array of proposals from LLM response. Each proposal has keys: `name`, `description`, `code`, `basis`. Handles markdown code fences and partial JSON gracefully. |

**Proposal format (v3 update):** Each proposal's `code` field defines `compute_weights(n_levels, *, ofi_train=None, returns_train=None, bid_sizes_train=None, ask_sizes_train=None)` returning a (K,) weight vector. The same function is applied independently to each signal type by the data agent.

**Dry-run proposals:** 3 hardcoded test proposals (inverse_level_squared, exp_decay_steep, top3_equal) for testing without API calls.

---

### `src/agents/code_validator.py` (new)

**Purpose:** Validates LLM-proposed scheme code for safety and correctness before execution. Adapted from Phase 3. References proposal §3.8 (Agent 2).

**Constants:**

| Name | Purpose |
|------|---------|
| `ALLOWED_BUILTINS` | Whitelist: `abs, all, any, bool, float, int, len, list, map, max, min, pow, range, round, sorted, sum, tuple, zip, True, False, None` |
| `BLOCKED_NAMES` | `__import__, eval, exec, compile, open, globals, locals, getattr, setattr, ...` |
| `BLOCKED_MODULES` | `os, sys, subprocess, shutil, socket, http, pickle, ...` |
| `EXEC_TIMEOUT_SEC` | 5 seconds |
| `WEIGHT_SUM_TOLERANCE` | 1e-6 |

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `check_ast_safety` | `(code: str) -> str or None` | Static AST analysis: reject code with forbidden imports, builtins, or attribute access patterns. Returns error message or None if safe. |
| `validate_single` | `(proposal: dict, n_levels: int = 10) -> tuple[bool, str]` | Full validation pipeline: (1) parse syntax, (2) AST safety check, (3) execute in sandbox with timeout, (4) verify output shape (K,), (5) verify non-negative weights, (6) verify sum-to-one within tolerance, (7) no NaN/Inf. Returns `(passed: bool, error_or_ok: str)`. |
| `validate_proposals` | `(proposals: list[dict], n_levels: int = 10) -> tuple[list[dict], list[dict]]` | Validate all proposals. Returns `(accepted, rejected)` where rejected includes the error reason for feedback to the hypothesis agent. |
| `build_sandbox` | `(n_levels: int, ofi_train: ndarray = None, ...) -> dict` | Construct the restricted execution namespace: numpy, math, and optional training data. |

---

### `src/agents/data_agent.py` (new)

**Purpose:** Executes validated scheme proposals — computes weight vectors and constructs weighted OFI signals. Adapted from Phase 3 for v3's Approach A. References proposal §3.8 (Agent 3).

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `make_weight_fn` | `(code: str) -> Callable` | Compile validated code into a callable `(n_levels, **kwargs) -> ndarray`. Executes in sandboxed namespace. |
| `build_custom_scheme` | `(proposal: dict) -> WeightingScheme` | Wrap an LLM-proposed compute_weights function in the WeightingScheme interface so it can plug directly into `evaluate_approach_a`. Returns a `CustomScheme` instance. |
| `evaluate_custom_schemes` | `(split: DataSplit, proposals: list[dict], return_type: str = "contemp") -> list[ApproachAResult]` | For each accepted proposal: build a CustomScheme, run full Approach A evaluation (all 3 signal types + second-stage OLS). Returns list of ApproachAResult. |
| `merge_results` | `(baseline: list[ApproachAResult], new: list[ApproachAResult]) -> list[ApproachAResult]` | Combine baseline and new results, deduplicate by scheme name (keep latest), sort by combined OOS R². |

**Class: `CustomScheme(WeightingScheme)`**

| Attribute/Method | Purpose |
|----------|---------|
| `name` | From proposal's `"name"` field |
| `tier` | Set to 99 (custom) |
| `_weight_fn` | The compiled callable from `make_weight_fn` |
| `fit` | Execute `_weight_fn` with training data kwargs, store result |
| `get_weights` | Return stored weight vector |

---

### `src/agents/ablation.py` (new)

**Purpose:** Three non-agentic baselines run with the same compute budget as the agentic loop, for ablation comparison. References proposal §3.9.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `random_search` | `(split: DataSplit, n_samples: int = 50, return_type: str = "contemp", seed: int = 42) -> list[ApproachAResult]` | Draw `n_samples` random weight vectors from a Dirichlet(1, ..., 1) distribution. For each: wrap as a CustomScheme, run Approach A. Returns sorted list of results. |
| `grid_search` | `(split: DataSplit, return_type: str = "contemp") -> list[ApproachAResult]` | Evaluate: (a) all standard schemes from `get_all_schemes()`, (b) power-law with α on a fine grid (0.1, 0.2, ..., 5.0), (c) exponential with λ on a fine grid (0.05, 0.1, ..., 3.0). Returns sorted list. |
| `bayesian_search` | `(split: DataSplit, n_trials: int = 50, return_type: str = "contemp", seed: int = 42) -> list[ApproachAResult]` | Use Optuna to optimise a parametric weight function. Search space: decay type (power-law vs exponential) × decay parameter × optional top-K truncation. Objective: validation OOS R². Returns sorted list. |
| `run_ablation` | `(split: DataSplit, n_budget: int = 50, return_type: str = "contemp") -> pd.DataFrame` | Run all 3 baselines with matched compute budget. Returns comparison table: `method, best_scheme, best_oos_r2, n_evaluated, wall_time_sec`. |
| `compare_agentic_vs_ablation` | `(agentic_results: dict, ablation_df: pd.DataFrame) -> pd.DataFrame` | Side-by-side comparison: agentic best R² vs each baseline's best R², plus columns for interpretability score (number of parameters, closed-form vs learned). |

---

### `src/multi/__init__.py` (new)

Empty. Makes `multi` a package.

---

### `src/multi/universe.py` (new)

**Purpose:** Define the stock universe, GICS sector mapping, and liquidity classification. References proposal §2.

**Constants:**

| Name | Purpose |
|------|---------|
| `DEFAULT_TICKERS` | Placeholder list of 10–15 tickers (to be filled when LOBSTER2 access is arranged) |

**Dataclass:**

```
StockMeta
    ticker: str
    gics_sector: str
    avg_daily_volume: float        # USD
    avg_spread: float              # dollars
    liquidity_quartile: int        # 1 (most liquid) – 4 (least liquid)
    data_dir: str                  # path to LOBSTER directory for this stock
```

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `load_universe` | `(csv_path: str) -> list[StockMeta]` | Load stock universe from a CSV with columns: `ticker, gics_sector, data_dir`. Computes avg_spread and liquidity_quartile from the data. |
| `build_sector_map` | `(universe: list[StockMeta]) -> dict[str, str]` | Returns `{ticker: gics_sector}` for cross-impact analysis. |
| `build_liquidity_groups` | `(universe: list[StockMeta]) -> dict[str, int]` | Returns `{ticker: liquidity_quartile}` for estimation_specs. |

---

### `src/multi/runner.py` (new)

**Purpose:** Run the full pipeline across multiple stocks — locally or as Hoffman2 array jobs. References proposal §5 (Days 5–6).

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `run_single_stock` | `(stock: StockMeta, bucket_size: str = "1min", output_dir: str = None) -> dict` | Full pipeline for one stock: load → decompose → bucket → returns → standardise → split → horse race. Saves results JSON + pickle to output_dir. Returns summary dict. |
| `run_all_stocks` | `(universe: list[StockMeta], bucket_size: str = "1min", output_dir: str = "results", n_jobs: int = 1) -> dict[str, dict]` | Loop (or multiprocessing pool) over all stocks. Returns `{ticker: summary_dict}`. |
| `generate_hoffman2_script` | `(universe: list[StockMeta], bucket_size: str = "1min", output_dir: str = "results") -> str` | Generate a SLURM/SGE array job script for Hoffman2. One job per stock. Returns the script as a string and writes to `hoffman2_array.sh`. |

---

### `src/multi/aggregate.py` (new)

**Purpose:** Aggregate per-stock results into pooled summaries and cross-stock comparison tables. Adapted from v2's `aggregate_results.py`. References proposal §4, §3.13.

**Functions:**

| Function | Signature | Purpose |
|----------|-----------|---------|
| `load_stock_results` | `(results_dir: str) -> dict[str, pd.DataFrame]` | Scan results directory for per-stock JSONs. Returns `{ticker: results_df}`. |
| `pooled_oos_r2` | `(stock_results: dict[str, pd.DataFrame]) -> pd.DataFrame` | Average OOS R² across stocks for each scheme. Returns table: `scheme, return_type, mean_r2, std_r2, n_stocks`. |
| `by_liquidity_summary` | `(stock_results: dict[str, pd.DataFrame], liquidity_groups: dict[str, int]) -> pd.DataFrame` | Group stocks by liquidity quartile, compute mean OOS R² per group × scheme. |
| `generate_results_tables` | `(results_dir: str, universe: list[StockMeta]) -> dict[str, pd.DataFrame]` | Master function: load all results, compute pooled, by-liquidity, and per-stock tables. Returns `{pooled: df, by_liquidity: df, per_stock: df}`. |

---

## 7. Verification Plan

### Phase 1 (complete)

1. ✅ **After loader + decompose:** Count events per type, verify against `awk` baseline (PSA Jan 28: 35551 submissions, 33436 cancels, 2101 trades)
2. ✅ **After bucket:** Verify 390 bins for 1-min, check mid-price continuity
3. ✅ **After standardize:** Verify z-scores have mean ~0, std ~1 within each window
4. ✅ **After full pipeline:** Run `python3 -m src.run_pipeline` end-to-end, get OOS R² table
5. ✅ **Sanity check:** Contemporaneous R² meaningfully positive (~11% trade OFI, ~36% combined with exponential decay); MCS correctly selects {power_law, exponential} as confidence set

### Phase 2

6. **After PLS:** PLS with d=1 should produce weights resembling PCA but supervised. OOS R² ≥ PCA for contemp returns (expected, since PLS maximises covariance with target).
7. **After elastic net:** Ridge (l1_ratio=0) should approximately match the unconstrained multivariate OLS. LASSO should produce sparse weights (some levels zeroed out).
8. **After stratification:** Verify that open/midday/close labels partition 390 bins correctly (30+300+60). Liquidity and volatility quartiles should each contain ~25% of observations.
9. **After PnL:** Gross Sharpe should be positive for top schemes. Net Sharpe should decrease as transaction costs increase. Breakeven spread should be plausible (order of magnitude of actual quoted spread).
10. **After cross-impact:** Own-stock R² should dominate cross-impact R². Combined model should add small incremental R² for within-sector pairs.
11. **After agentic system:** Dry-run mode (hardcoded proposals) should complete the full loop without API calls. Convergence should trigger within 2–3 rounds on the dry-run proposals.
12. **After ablation:** Random search R² should be worse than grid search. Bayesian optimisation should match or beat grid search. Compare all against agentic best.
13. **After multi-stock:** Pooled results across 10+ stocks should show cross-stock consistency for top schemes. By-liquidity-group results should show stronger OFI signal for less liquid stocks.

---

## 8. Audit: Proposal vs Codebase Gaps (2026-06-11)

Full audit of `ofi_proposal_v3.md` against every file in `src/`. Items are categorised by severity.

### 8.1 Implemented modules NOT integrated into `run_pipeline.py`

| Gap | Module | Proposal ref | Why it matters |
|-----|--------|-------------|----------------|
| **Cross-impact analysis** | `eval/cross_impact.py` | §3.7 | Core research question — requires multi-stock data (now available: 14 stocks) |
| **Estimation specifications** | `eval/estimation_specs.py` | §3.13 | Pooled, by-liquidity-group, hierarchical shrinkage — requires multi-stock data |
| **Multi-stock pipeline** | `multi/runner.py`, `multi/aggregate.py`, `multi/universe.py` | §2, §5 | No entry point; universe CSV not yet created for 14 stocks |
| **Best-combination search** | `run_horse_race_best_combo` in `eval/approach_a.py` | §3.3 | Key Approach A payoff — tests whether trade/cancel/submit each prefer different schemes. Imported but never called |

### 8.2 Specified in proposal but NOT implemented

| Gap | Proposal ref | Severity | Description |
|-----|-------------|----------|-------------|
| **Standardisation robustness** | §3.4 | Medium | 20-day window (`ZSCORE_WINDOW_ROBUST=20`) defined in config but never used. Unnormalised variant never run. Proposal recommends: "5d default, 20d and unnormalised as robustness checks" |
| **Agent 4 — Evaluation agent** | §3.8 | Medium | Orchestrator only computes overall R² per scheme. Proposal specifies Agent 4 produces stratified R² (by liquidity, time-of-day, volatility) within the agentic loop, feeding patterns back to the hypothesis agent |
| **Weight vector stability** | §4 | Low | "Weight vector stability across rolling windows for PLS and elastic net" — no code to track how fitted weights change as the training window expands |
| **Plotting / figure generation** | Day 7 | Medium | Zero visualisation code. Proposal specifies: R² heatmaps (scheme × bucket × markout), agentic vs ablation comparison figures, PnL cumulative charts |
| **Forward returns for intraday** | §3.6 | Low | `compute_intraday_returns` produces `fwd_ret` but pipeline only evaluates `"contemp"` for intraday buckets. `"forward"` return type is supported but never invoked |

### 8.3 Known bugs

| Bug | Location | Impact |
|-----|----------|--------|
| **Custom scheme test-set evaluation broken** | `agents/orchestrator.py:229-244` | `_find_scheme_by_name` returns `None` for LLM-proposed `CustomScheme` instances (not in `SCHEME_REGISTRY`). Test-set evaluation silently skipped when an LLM scheme wins |

### 8.4 Minor / deferred items

| Item | Status | Notes |
|------|--------|-------|
| AlphaMark tooling (§3.10) | Deferred | Listed as open question (§6). Git repo currently being uploaded — integrate once available |
| Optuna dependency | Partial | `bayesian_search` gracefully returns `[]` if Optuna not installed; needs `pip install optuna` for full ablation |
| py7zr dependency | Not installed | Needed for LOBSTER data extraction |
| Split date constants unused | Minor | `SPLIT_TRAIN_END` / `SPLIT_VAL_END` in config; `temporal_split` uses ratio-based splitting instead. Fine for single-stock; may want date-based for multi-stock consistency |
| Ablation test-set R² | Missing | `run_ablation` only reports validation R²; no locked test evaluation for ablation winners |
| `compare_agentic_vs_ablation` interpretability column | Stub | Column exists but never populated with actual parameter counts |

---

## 9. Execution Plan — Closing All Gaps

**Context:** 14 medium-to-low liquidity Nasdaq stocks downloaded from LOBSTER. Data loader partially modified to accept the LOBSTER format on disk. `py7zr` not yet installed. AlphaMark git repo upload in progress.

---

### Phase 5A: Data & infrastructure (prerequisite for everything else)

| Step | Task | Details |
|------|------|---------|
| 5A.1 | **Install dependencies** | `pip install py7zr optuna` |
| 5A.2 | **Finish LOBSTER format adaptation** | Verify `loader.py` handles the 14-stock data format (file naming, column layout, compression). Run `load_lobster_day` + `decompose_day` on one day of each stock as smoke test |
| 5A.3 | **Create universe CSV** | Build `universe.csv` with columns `ticker, gics_sector, data_dir` for all 14 stocks. GICS sectors must include at least one pair per sector for cross-impact to work |
| 5A.4 | **Validate data pipeline per stock** | Run `run_single_stock` on 2–3 pilot stocks at 1min. Confirm bucket counts, return magnitudes, z-score distributions match expectations |
| 5A.5 | **Integrate AlphaMark** | Once the git repo is available: inspect its API, determine how it maps to existing `eval/pnl.py` functionality, and wire it into PnL reporting |

**Verification:** Each stock produces a non-empty results JSON with positive contemporaneous R² for at least one scheme.

---

### Phase 5B: Multi-stock pipeline integration

| Step | Task | Details |
|------|------|---------|
| 5B.1 | **Wire `multi/` into `run_pipeline.py`** | Add `--universe` CLI flag. When provided, load universe CSV → `run_all_stocks` → `generate_results_tables`. Keep single-stock mode as default |
| 5B.2 | **Cross-impact analysis** | Call `run_cross_impact_analysis` in the pipeline when universe has ≥2 stocks in a sector. Run both contemporaneous and forward-looking (daily markout) settings |
| 5B.3 | **Estimation specifications** | Call `compare_estimation_specs` for each top-performing scheme. Report pooled vs by-liquidity-group vs hierarchical |
| 5B.4 | **Date-based splitting for multi-stock** | Switch from ratio-based to date-based `temporal_split` when processing a universe, ensuring all stocks share the same train/val/test boundaries |

**Verification:** Cross-impact: own-stock R² dominates cross-impact. Estimation specs: less-liquid stocks show stronger signal. Hierarchical shrinkage improves on individual fits.

---

### Phase 5C: Missing single-stock analyses

| Step | Task | Details |
|------|------|---------|
| 5C.1 | **Best-combination search** | Call `run_horse_race_best_combo` in pipeline per bucket size. This answers the central Approach A question: does each signal type benefit from a different scheme? |
| 5C.2 | **Standardisation robustness** | Run pipeline with 3 standardisation variants: 5d z-score (default), 20d z-score, raw (unnormalised). Compare R² across variants to confirm sensitivity |
| 5C.3 | **Forward returns for intraday** | Add `"forward"` to `return_types` for intraday buckets in `_run_horse_race_for_bucket`. Evaluate one-step-ahead predictability at each granularity |
| 5C.4 | **Agent 4 — Evaluation agent** | Add stratified evaluation within the orchestrator loop: after each round, compute stratified R² (time-of-day, liquidity, volatility) and include patterns in the hypothesis prompt. Feed divergence signals to Agent 1 |
| 5C.5 | **Fix custom scheme test-set evaluation** | Store winning `CustomScheme` objects in `RoundResult` so `freeze_and_evaluate_test` can reuse them directly instead of trying to reconstruct from name |

**Verification:** Best-combo search finds at least one combination where different schemes per signal type beats same-scheme. Standardisation robustness: 5d and 20d should differ by <5% R² for most schemes.

---

### Phase 5D: Weight stability analysis

| Step | Task | Details |
|------|------|---------|
| 5D.1 | **Implement rolling weight tracker** | New function in `eval/` (e.g. `weight_stability.py`): for PLS and elastic net, fit on expanding training windows (e.g. monthly increments), record weight vectors at each step. Compute cosine similarity and L2 distance between consecutive weight snapshots |
| 5D.2 | **Integrate into pipeline** | Run weight stability for top Tier-d and Tier-K schemes. Report mean and std of cosine similarity across windows |

**Verification:** PLS weights should be more stable than unconstrained elastic net. Equal weight has stability = 1.0 by definition (trivial baseline).

---

### Phase 5E: Visualisation

| Step | Task | Details |
|------|------|---------|
| 5E.1 | **R² heatmaps** | Scheme × bucket size heatmap for contemporaneous R². Scheme × markout type heatmap for daily bucket |
| 5E.2 | **Weight decay profiles** | Plot fitted weight vectors (w_k vs level k) for top schemes, per signal type. Shows whether trade/cancel/submit have different decay shapes |
| 5E.3 | **Agentic vs ablation** | Bar chart: best R² by method (agentic, random, grid, Bayesian). Scatter: R² vs compute cost |
| 5E.4 | **PnL cumulative charts** | Daily cumulative net PnL for top 3–5 schemes. Uses existing `daily_pnl_timeseries` |
| 5E.5 | **Stratification breakdowns** | Grouped bar charts: R² by time-of-day, liquidity quartile, volatility regime for top schemes |
| 5E.6 | **Cross-impact incremental R²** | Bar chart per stock: own-only vs own+cross R², showing incremental cross-impact contribution |
| 5E.7 | **Weight stability plots** | Cosine similarity over time for PLS/elastic net weights |

**Verification:** All plots saved as PDF/PNG to `--output-dir`. Visual inspection for correctness.

---

### Phase 5F: Full run & results compilation

| Step | Task | Details |
|------|------|---------|
| 5F.1 | **Full 14-stock run** | Run complete pipeline across all 14 stocks, all 6 bucket sizes. Use Hoffman2 array jobs if local compute is insufficient |
| 5F.2 | **Results tables** | Generate tables matching proposal §7: R² by scheme × bucket × markout × stratum, cross-stock pooled, by-liquidity-group |
| 5F.3 | **Agentic live run** | Run orchestrator with `--live` on 2–3 representative stocks. Compare LLM-proposed schemes against ablation baselines |
| 5F.4 | **Write-up materials** | Compile findings for advisor meeting: which schemes dominate, does signal-type-specific decay matter, does cross-impact add value, agentic vs brute-force |

---

### Dependency graph

```
5A (data + infra)
 ├── 5B (multi-stock) ── requires universe CSV + verified per-stock pipeline
 ├── 5C (single-stock gaps) ── can run in parallel with 5B
 │    └── 5C.4, 5C.5 (agent fixes) ── independent of multi-stock
 ├── 5D (weight stability) ── after 5C.2 (needs standardisation variants)
 └── 5E (visualisation) ── after 5B + 5C + 5D (needs results to plot)
      └── 5F (full run) ── after everything else
```

### Priority order (critical path)

1. **5A** — unblocks everything; finish data format adaptation first
2. **5C.1** (best-combo) + **5C.5** (custom scheme fix) — highest research value, no dependencies beyond 5A
3. **5B** — multi-stock pipeline; requires universe CSV
4. **5C.2–5C.4** — robustness + agent improvements
5. **5D** — weight stability
6. **5E** — visualisation (can start as soon as any results exist)
7. **5F** — full run + compilation
