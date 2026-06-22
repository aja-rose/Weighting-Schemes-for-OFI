# Issues — Alternative Weighting Schemes for OFI

A critical review of the project as specified in `project ideas.pdf` and the
current pipeline (`weighting_schemes.py`, `data_agent.py`, `evaluation.py`,
`hypothesis_agent.py`, `mock_data.py`, `orchestrator.py`). Written from the
combined perspective of a microstructure practitioner and an empirical
finance researcher. Issues are ordered by severity. Items marked **[blocking]**
must be resolved before any result from this pipeline is interpretable.

---

## 1. Definition of OFI itself is not pinned down [blocking]

The notes correctly distinguish OBI (queue-imbalance, a *state*) from OFI
(activity-imbalance, a *flow*), but neither the project document nor the code
commits to a precise definition of level-`k` OFI. This is the single most
consequential design choice in the project — every comparison across schemes
is conditional on it.

Concrete options:

- **Cont–Kukanov–Stoikov (2014)** "best-level" OFI: a signed increment based on
  whether the best bid/ask price moved or the size at the touch changed.
  Extended to deeper levels by Cont–Cucuringu–Xu (2023) by tracking changes in
  queue sizes *at each price level* conditional on whether the level still
  exists.
- A naive "ΔQ_bid − ΔQ_ask" at each level (which is *not* the same thing
  — it ignores price-level transitions and creates spurious flow when a level
  is created/destroyed).
- An event-based OFI built from message-level data (Lu/Reinert/Cucuringu 2024),
  decomposed into limit-order arrivals, cancellations, and executions.

`weighting_schemes.py` operates on an `ofi` matrix that arrives pre-computed
from `mock_data.py`. Whatever the real pipeline ingests, the OFI construction
step (currently invisible) is where most of the methodological burden lives.

**Action:** Write a short OFI spec (one page) that fixes (a) the precise
formula for `OFI_{t,k}`, (b) how level-creation/destruction events are handled,
(c) the time-aggregation convention (see §3), and (d) the sign convention.
Cite the exact paper/definition. Until this is fixed, "equal weight" and
"inverse-level" mean different things.

---

## 2. Scale of OFI_k differs across k — current "equal weighting" is not equal [blocking]

The raw magnitude of `OFI_k` falls with depth: Level 1 sees more activity than
Level 10. If you weight raw `OFI_k` series with `w_k = 1/K`, you are *not*
giving levels equal informational influence — you are letting Level 1 dominate
by sheer scale.

Cont–Cucuringu–Xu (2023) handles this by standardizing each `OFI_k` by an
estimate of average market depth (or by `std(OFI_k)`) *before* aggregation;
the resulting "Integrated OFI" is the first PC of the standardized matrix.

In the current code this normalization is absent. Concretely:

- `equal_weights`, `inverse_level_weights`, and `exponential_decay_weights`
  are applied directly to raw `ofi @ w`. (`weighting_schemes.py:14, 20, 26`).
- Volume-proportional weighting *re-introduces* the scale problem: deeper
  levels have *more* resting volume, so `volume_proportional_weights`
  (`weighting_schemes.py:36`) up-weights the levels whose `OFI_k` is already
  smaller-in-flow but larger-in-resting-depth. That conflates two different
  meanings of "volume".

**Action:** Decide on a normalization (per-level z-score using a *training*
window, or division by average depth) and apply it once, upstream of the
weighting layer. Document why. Then every scheme operates on a comparable
input and the "weight" cleanly reflects relative information weight.

---

## 3. Time / event aggregation convention is undecided [blocking]

OFI is naturally an event-time quantity (one increment per LOB message).
Returns are naturally a calendar-time quantity (price changes per second /
minute). The notes flag this as an open question; the code silently assumes
one row of `ofi` corresponds to one row of `forward_returns`.

This matters more than it looks:

- Different weighting schemes can produce signals with different effective
  sampling frequencies if the underlying aggregation is event-based
  (e.g., volume-proportional weights change tick-by-tick, equal weights are
  static).
- Forward-return horizons (`r_1, r_5, r_10`) are referred to as "1-min, 5-min,
  10-min" in the notes but in code are just step counts — there is no
  guarantee these correspond to minutes.
- If OFI is summed within a 1-minute bucket and the return is measured over
  the *same* 1 minute, you are not predicting — you are explaining
  contemporaneously (see §5).

**Action:** Pick one of: (a) aggregate everything to a fixed calendar-time
grid (1s or 1min bins), or (b) operate in event time and forecast event-time
returns. Document which. Make sure the index of `ofi[t]` and
`forward_returns[t]` is rigorously defined.

---

## 4. Multicollinearity makes "learned weights" via OLS unstable [blocking for the learned scheme]

`OFI_1, …, OFI_K` are highly correlated, especially at high frequency. An
OLS regression of forward return on the full vector of `OFI_k` will produce
coefficients with large variance and frequently with sign flips deep in the
book (a known empirical finding — see Cont–Cucuringu–Xu Fig. 4). Treating
those raw coefficients as "weights" (`learned_weights` in
`weighting_schemes.py:60`, where `np.abs` is taken to force positivity) loses
the interpretability the project wants and amplifies overfitting.

The standard response, and the comparison this project *must* include:

- **PCA-based Integrated OFI** (Cont–Cucuringu–Xu 2023): standardize, take
  PC1, project. `pca_integrated_weights` (`weighting_schemes.py:74`) attempts
  this but (a) operates on raw, non-standardized OFI, (b) takes
  `np.abs(pc1)` which destroys sign and is *not* what the paper does (PC1
  loadings are typically all-positive after standardization without an `abs`),
  and (c) re-normalizes to sum to 1, which is again not the paper's
  convention.
- **Ridge / Lasso** for the learned scheme: shrinks toward equal-weight (ridge)
  or toward a sparse selection (lasso). Either is a defensible "learned"
  baseline; neither is in the codebase.
- **Non-negative constrained regression** with `sum(w)=1` — this is the
  optimization mentioned in the notes but never actually implemented.

**Action:** Replace `learned_weights` (currently a placeholder that returns
equal weights in round 1, see `weighting_schemes.py:66-71`) with a real
ridge/lasso/NNLS fit on the *training fold only*. Fix `pca_integrated_weights`
to standardize first and drop the `abs`. Add ridge and lasso as named schemes
in their own right.

---

## 5. Look-ahead and contemporaneity risk

Three distinct leakage risks deserve audit:

1. **OFI vs. return overlap.** If `OFI_t` is computed over `[t, t+Δ]` and the
   forward return is `r_{t→t+Δ}`, you are explaining, not predicting. Forward
   returns must start *after* the OFI observation window closes. This is not
   visible in the current evaluation code.
2. **Data-dependent weights computed on the full sample.** `volume_proportional`,
   `queue_proportional`, and `pca_integrated` all currently compute weights
   from the full `ofi`/LOB array passed in (see `weighting_schemes.py:36-44`,
   `74-88` and the per-snapshot loop in `compute_weighted_ofi`). For PCA, this
   uses test data to fit weights — a textbook OOS contamination. For
   volume/queue weights, the notes correctly say to use "yesterday's profile",
   but the code does not enforce a lagged window.
3. **In `out_of_sample_r_squared`** (`evaluation.py:42`), the expanding-window
   loop trains on `[0..t]` and predicts `t+1`. That part is fine. But the
   *features* fed in (`x`) were potentially computed using whole-sample
   statistics (see point 2). Expanding-window evaluation does not save you
   from feature-level leakage.

**Action:** For every data-dependent scheme, weights at time `t` must be
computed using only data strictly before `t`. Refactor
`compute_weighted_ofi` so the context for snapshot `t` is `ofi[:t_lag]`,
`bid_volumes[:t_lag]`, etc., with a documented lag (e.g., one trading day).

---

## 6. Stratified analysis uses *in-sample* R² and over-cuts the data

`stratified_evaluation` (`evaluation.py:94`) computes OOS R² for the overall
result but **in-sample** `ols_r_squared` for every stratum (liquidity × ToD ×
vol regime). With three strata × three regimes × ten levels of conditioning,
this is exactly the data-snooping risk the project explicitly says it wants
to avoid.

Two consequences:

- The stratified numbers are not comparable to the overall numbers (one is
  OOS, the others are IS).
- Reporting "scheme X wins for liquidity quartile 1 at the open" from
  in-sample R² is precisely how you spurious-discover patterns and then
  generate an LLM hypothesis to "explain" them in `hypothesis_agent.py`. The
  Hypothesis Agent is then operating on contaminated signal.

**Action:** Run expanding-window OOS R² *within each stratum* (subject to
minimum-cell-size requirements — see §10). Drop strata with insufficient
observations rather than reporting noisy IS R² there.

---

## 7. The DM test / multiple-testing framework is mentioned but not implemented

The notes commit to Diebold–Mariano pairwise tests and to Bonferroni / BH
correction, but the code reports no significance tests — just point estimates
of OOS R². For a paper-quality result you need:

- **Diebold–Mariano with HAC variance** (Newey–West with lag = `h-1` at a
  minimum, since `h`-step forecasts have overlap-induced autocorrelation in
  the loss differential).
- **Model Confidence Set (Hansen–Lunde–Nason, 2011)** or **SPA
  (Hansen, 2005)** as the *primary* multiple-comparison framework. Pairwise
  DM + Bonferroni is conservative and underpowered when comparing many
  schemes. The MCS gives you the set of schemes statistically
  indistinguishable from the best — much more useful than a ranked list.
- **Pre-registered** stratifications and horizons. Don't report
  `r_1, r_5, r_10` × 4 liquidity quartiles × 3 ToD buckets × 3 vol regimes ×
  K schemes as independent findings.

**Action:** Add a `diebold_mariano.py` with HAC variance and an MCS
implementation. Decide ex ante on the primary horizon and primary
stratification; everything else is "exploratory".

---

## 8. OOS R² baseline is implicit and possibly wrong

`out_of_sample_r_squared` (`evaluation.py:84`) computes
`1 - SS_res / SS_tot` where `SS_tot` is around `oos_actuals.mean()`. This is
the in-sample mean of the OOS *targets* — i.e., it uses future information to
center the baseline. The standard Campbell–Thompson (2008) OOS R² uses an
**expanding-window historical mean** as the benchmark forecast, computed only
from the training data available at each step. The current implementation
overstates R² when the OOS mean differs from zero.

**Action:** Implement Campbell–Thompson OOS R² with the recursive historical
mean (or, for return prediction, often a zero-mean benchmark) as the
no-skill forecast. Document the choice.

---

## 9. The Hypothesis Agent's "LLM proposes new schemes" loop has no inflation control

The agentic novelty here is that the LLM looks at round-1 results and proposes
refined schemes for round 2. This is a feature, but it is also a multiple-
testing factory:

- Each refined scheme is *conditioned on* round-1 results, so any apparent
  improvement is partly fitting noise the LLM observed.
- There is no held-out test set that the Hypothesis Agent never sees. Without
  one, "round 2 scheme beats round 1 scheme" is a within-sample comparison no
  matter how clean the per-scheme OOS R² is.

**Action:** Carve the data into three temporal blocks: **train** (per-scheme
fitting), **dev** (Hypothesis Agent sees these results to propose round 2),
and **test** (a strict hold-out — only final winning scheme(s) ever
evaluated here, once). Pre-commit to the test split before any run.

---

## 10. Stratification cells become too small to be informative

With (4 liquidity quartiles) × (3 ToD buckets) × (3 vol regimes) = 36 cells,
even a year of 1-minute LOB data per stock yields a few hundred observations
per cell after filtering. OOS R² estimates at that sample size have
confidence intervals that span the full plausible effect range.

`mock_data.py` is presumably generating a small synthetic sample
(`n_obs ≈ 100`, judging from `min_train=20` in `out_of_sample_r_squared`),
which means every current result is dominated by sampling noise — useful for
debugging the pipeline, useless for any conclusion.

**Action:** (a) Add a minimum-cell-size guard (≥ ~2000 observations or some
defensible threshold) and skip cells that don't meet it. (b) Plan
data-volume requirements explicitly: how many stock-days × stocks do you
need to detect a 0.5% R² difference at 95% power? Without that calculation
the whole experiment may be underpowered.

---

## 11. The signal–return mapping is treated as linear; HF microstructure isn't

`evaluation.py` uses simple OLS to map weighted OFI to forward returns. This
gives a clean R², but:

- OFI's relationship with future return is well-known to be non-linear at
  extremes (large OFI spikes don't push price proportionally because the
  book has finite depth).
- Returns at high frequency contain bid-ask bounce; using mid-price avoids
  the worst of it but transaction-price returns would be contaminated.
  Microprice or pre-averaged returns are cleaner targets.
- Standard errors from `ols_r_squared` are not computed at all (`evaluation.py:13`
  reports only point estimates). HAC errors are needed; clustering by
  stock-day for panel data.

**Action:** At minimum, report Newey–West standard errors. Consider
microprice as the return target. The non-linearity question can be deferred
to an extension, but at least acknowledge it.

---

## 12. PnL evaluation is mentioned but unspecified

The project promises "PnL with strategy" and "Sharpe ratio" but the code has
no PnL routine. Translating an R² gain into a PnL gain requires:

- A position-sizing rule (constant size? sized by signal magnitude? Kelly?
  signal-to-threshold?).
- A trading-cost model (half-spread at minimum; more realistically
  spread + queue-position-adjusted fill probability + temporary impact).
- A holding-period convention matched to the forecast horizon.
- Accounting for the fact that signals at deeper levels may be slower to
  arrive (cancellation events at L5 may correlate with already-stale
  information).

Without these, "PnL improvement" is unfalsifiable.

**Action:** Define a single, simple, fully-specified strategy (e.g.,
sign-of-signal positions held for `h` minutes, half-spread cost on every
flip, equal capital per trade) and report PnL only under that strategy.
Anything else is a robustness check, not a primary result.

---

## 13. Per-stock vs. pooled estimation is undecided

The notes mention "panel regressions with stock fixed effects" as one way to
deal with asset-specificity, but the code operates on a single OFI array
with no stock dimension. Critical question: is the "optimal weight" the
project seeks meant to be **universal** (one weight vector across all
stocks) or **per-stock** (each ticker gets its own)?

These are very different research questions with different implications:

- Universal weights are more publishable (structural claim about market
  microstructure) but probably perform worse OOS than per-stock fits.
- Per-stock weights have many more parameters to estimate and overfit badly
  on illiquid names — exactly the names where the multi-level structure
  might matter most.

**Action:** Commit to a default: I would recommend **stratified pooling** —
pool within liquidity tier / tick-size regime, fit one weight vector per
tier. This balances power against heterogeneity and connects naturally to
the tick-size and liquidity stratification already planned.

---

## 14. Hyperparameter tuning has no protocol

`exponential_decay` has λ, volume-proportional weights have a lookback
window, learned weights have a regularization strength. The code hard-codes
λ=0.3 (`weighting_schemes.py:27`) and the lookback is implicit. No nested
CV, no train/dev/test split for hyperparameters.

If you tune λ to maximize OOS R² on the same data you report OOS R² on, the
reported number is biased upward.

**Action:** Use nested CV. The outer loop produces OOS R² for the scheme
*family* (e.g., "exponential decay, λ chosen by inner CV"); the inner loop
picks λ on each outer training fold.

---

## 15. `queue_proportional_weights` is mislabeled / mis-specified

`weighting_schemes.py:47` defines queue-proportional weights as
`w_k ∝ |bid_vol_k − ask_vol_k|` — i.e., the *imbalance magnitude*, not the
queue size. The notes (and the literature) define queue-proportional weights
as `w_k = Q_k / Σ Q_j` where `Q_k` is queue *size* (typically
`bid_vol_k + ask_vol_k`, or one side, but not the absolute imbalance).

This isn't just a naming bug: weighting by imbalance magnitude double-counts
the signal (large imbalance → larger weight → larger contribution to weighted
OFI), which is closer to a non-linear scheme than to "queue-proportional".

**Action:** Rename the current function to something like
`imbalance_magnitude_weighted` and add a true queue-proportional scheme that
uses `bid_vol + ask_vol`.

---

## 16. Survivorship and tick-size confounds in universe selection

Not visible in the code (since it operates on mock data), but flagged for the
real run:

- LOBSTER samples are typically a curated set of liquid names. Whatever
  patterns hold there may not generalize to the broader cross-section.
- Tick-constrained stocks (large-tick) and unconstrained ones have *very*
  different optimal weights — pooling them is structurally wrong. The notes
  list tick-size as an "extension" but it should be in the primary design.

**Action:** Document the universe explicitly: which symbols, which date
range, which exchanges. Stratify by tick-constraint regime
(price/tick-size ratio) before reporting any pooled weighting result.

---

## 17. Weight stability metric is named but not defined

The notes promise "how much do optimal weights change across rolling
windows" but there's no operational metric. Candidates:

- L2 distance between successive weight vectors.
- Cosine similarity.
- Bootstrap CIs on each `w_k`.
- Turnover-style metric `Σ|w_k(t) − w_k(t−1)|`.

Different choices tell different stories; pick one.

---

## 18. Minor pipeline / code-level issues

- `out_of_sample_r_squared` (`evaluation.py:67`) refits an OLS *every step*
  in Python with manual sums-of-squares. For real-data sizes (tens of
  thousands of observations × many schemes × many strata × many horizons)
  this will be hours of runtime. Use a rank-one update or just batch via
  `numpy.linalg.lstsq` over expanding windows.
- `_sanitize_for_json` (`evaluation.py:217`) silently maps NaN → null. NaN
  results from too-small samples or zero-variance strata; turning them into
  `null` and then ranking by them (`evaluation.py:172`) hides the failure
  mode. Surface NaN counts in the summary.
- `compute_weighted_ofi`'s time-varying branch (`weighting_schemes.py:152`)
  iterates Python-side over snapshots. For real LOB data this is the hot
  loop — vectorize.
- `compute_custom_scheme`'s `conditional` branch (`data_agent.py:80`) builds
  *both* primary and fallback signals across the full sample and then
  selects by mask. This works but is wasteful and obscures the actual
  conditioning logic.

---

## Summary: what to fix before the next experiment run

In rough priority order:

1. Pin down the OFI definition and the time/event aggregation convention
   (§1, §3).
2. Standardize `OFI_k` per level before applying weights (§2).
3. Eliminate feature leakage in data-dependent schemes (§5).
4. Replace the placeholder `learned_weights` and fix `pca_integrated_weights`
   (§4).
5. Switch stratified evaluation to OOS R² and add minimum-cell-size guards
   (§6, §10).
6. Carve out a strict held-out test split that the Hypothesis Agent never
   touches (§9).
7. Add DM tests with HAC and an MCS implementation (§7).
8. Decide on a use-case for pooling vs. per-stock vs. tier-stratified
   estimation (§13).

Everything else (PnL details, stability metrics, non-linearity, runtime) is
secondary until the foundations above are solid.
