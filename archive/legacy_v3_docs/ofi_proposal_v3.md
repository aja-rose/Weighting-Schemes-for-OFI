# Alternative Weighting Schemes for Multi-Level Order Flow Imbalance

## Updated Project Proposal v3

*Following meeting with Mihai Cucuringu, June 2026*

---

## 1. Research question

Order flow imbalance (OFI) at the top of the limit order book explains the majority of contemporaneous short-interval price variation (Cont, Kukanov, and Stoikov, 2014). When extended to multiple book levels (Xu, Gould, and Howison, 2019), each additional level adds incremental information with diminishing marginal gains. The question is: how should these levels be combined?

This project conducts a systematic comparison of weighting schemes for multi-level OFI, organised as a degrees-of-freedom ladder from zero-parameter baselines (equal weight, PCA) through one-parameter decay families (power-law, exponential) and supervised dimension reduction (Partial Least Squares) to fully unrestricted multivariate regression (elastic net). Crucially, we decompose OFI into separate signal types — trade, cancellation, and submission OFI — following Sitaru, Calinescu, and Cucuringu (2023), and apply the weighting ladder independently to each signal type (Approach A: separate level-weights per signal type). This lets us answer not just "how should levels be weighted?" but "does the optimal level-decay differ across signal types?"

The comparison spans both contemporaneous and forward-looking settings, using daily markout returns (close-to-close, close-to-open, tomorrow's open-to-close) to isolate when and how order flow information gets absorbed into prices. A cross-impact extension tests whether optimal aggregation changes when one stock's OFI predicts another stock's return.

An agentic system with a full LLM Hypothesis Agent iterates through scheme proposal and evaluation, benchmarked against standard search methods (random, grid, Bayesian optimisation) to quantify the agentic contribution.

---

## 2. Data

**Source.** LOBSTER2 (Limit Order Book System — The Efficient Reconstructor), providing event-level LOB snapshots at up to 10 price levels on each side. Access requires UCLA VPN and a LOBSTER2 account (to be arranged via email to [TN — get full name from Mihai]).

**Sample period.** 2021–2025 (4 years, approximately 1,008 trading days). This window captures the post-COVID recovery, the 2022 rate-hiking cycle and volatility spike, the 2023 normalisation, and 2024–25 market conditions.

**Stock universe.** 10–15 Nasdaq stocks, selected for medium-to-low liquidity (where OFI signal is strongest due to thinner order books). Stocks are sorted by average relative bid-ask spread and drawn from the medium-to-low end of the liquidity distribution. All must share at least one GICS sector pair to support the cross-impact extension.

> **DECISION — Stock selection criteria:**
>
> - *Option A:* Pick from Nasdaq-100 constituents only (guaranteed data quality, but may be too liquid)
> - *Option B:* Broader Nasdaq universe, screen for average daily volume between $20M–$200M (targets the medium-low liquidity sweet spot)
> - *Option C:* Ask Mihai or Yutong for the specific ticker list used in prior group work (ensures comparability with Lu et al., 2024)
>
> *Recommendation:* Option C if available; otherwise Option B.

**Levels.** All 10 available price levels are used (K = 10), consistent with Cont, Cucuringu, and Zhang (2023).

---

## 3. Methodology

### 3.1 Time bucket aggregation

Raw LOBSTER2 event-level data is aggregated into discrete time buckets. Within each bucket, OFI is computed as the net change in bid and ask queue sizes across all 10 levels.

**Bucket sizes:** 1 min, 5 min, 10 min, 15 min, 30 min, 1 day.

The daily bucket follows the methodology of Lu, Reinert, and Cucuringu (2024), aggregating all intraday OFI events into a single daily value. Intraday buckets (1–30 min) allow contemporaneous analysis at finer granularity and enable intraday markout evaluation.

### 3.2 Signal decomposition (j signal types)

Following Sitaru, Calinescu, and Cucuringu (2023), OFI at each level is decomposed into j separate signal types based on the order book event that generated the flow:

1. **Trade OFI** — net executions (market orders consuming resting liquidity at bid vs ask). The most aggressive signal; represents active crossing of the spread.
2. **Cancellation OFI** — net cancellations at bid vs ask. Informed activity often manifests as quiet bid-pulling before adverse news.
3. **Submission OFI** — net new limit order arrivals at bid vs ask. The most passive signal; represents willingness to provide liquidity.

Each signal type is computed at each of K = 10 levels, producing a j × K = 3 × 10 = 30-dimensional feature matrix per bucket.

> **DECISION — Additional signal types:**
>
> - *Option A:* Three types only (trade, cancel, submit) — cleanest decomposition, directly from Sitaru et al.
> - *Option B:* Add size-bucket decomposition within each type (small < 100 shares, medium 100–999, large ≥ 1000) — richer features but depends on LOBSTER2 message-level granularity
> - *Option C:* Add trade co-occurrence signals from Lu et al. (2024) — further enriches the feature set but adds implementation complexity
>
> *Recommendation:* Start with Option A. Revisit B and C after the initial pipeline is validated.

### 3.3 Weighting approach: Approach A (separate level-weights per signal type)

Each signal type gets its own level-weighting vector, applied independently. The weighting horse race runs three times — once per signal type:

- Trade OFI: w_trade ∈ ℝ^K → OFI_trade = Σ_k w_trade_k · z_trade_k
- Cancel OFI: w_cancel ∈ ℝ^K → OFI_cancel = Σ_k w_cancel_k · z_cancel_k
- Submit OFI: w_submit ∈ ℝ^K → OFI_submit = Σ_k w_submit_k · z_submit_k

A second-stage regression combines the three aggregate signals to learn the relative importance of each type:

r_{t+h} = α + β₁ · OFI_trade + β₂ · OFI_cancel + β₃ · OFI_submit + ε

This two-stage structure preserves the degrees-of-freedom ladder within each signal type while adding only j = 3 additional parameters in the second stage. It also produces interpretable findings: "does trade OFI need exponential decay while cancellation OFI works with equal weights?"

### 3.4 Standardisation

Each signal type at each level is standardised to zero mean and unit variance using a rolling trailing window:

z_{t,j,k} = (OFI_{t,j,k} − μ̂_{j,k}) / σ̂_{j,k}

where μ̂ and σ̂ are the trailing rolling mean and standard deviation computed strictly within the training set.

> **DECISION — Standardisation window:**
>
> - *Option A:* 5 trading days (baseline from original proposal)
> - *Option B:* 20 trading days (smoother, less reactive to short-term shifts)
> - *Option C:* Run both as a sensitivity check from the start
>
> *Recommendation:* Option C — implement 5d as default, 20d and unnormalised as robustness checks.

### 3.5 Degrees-of-freedom ladder

The weighting horse race is organised by the number of free parameters, framing the comparison as a bias–variance tradeoff:

**Tier 0 — zero parameters (unsupervised):**
- Equal weight: w_k = 1/K. Naive baseline.
- PCA-integrated: first principal component of standardised multi-level OFI, following Cont, Cucuringu, and Zhang (2023).

**Tier 1 — one parameter (parametric decay):**
- Power-law: w_k ∝ k^(−α), optimised over α > 0. Special cases: α = 1 is inverse-level; α → 0 is equal weight.
- Exponential: w_k ∝ e^(−λk), optimised over λ > 0. Faster concentration at top of book than power-law.
- Volume-proportional: w_k = V_k / ΣV_j. Zero free tuning parameters but data-dependent.
- Queue-proportional: w_k = Q_k / ΣQ_j. Weights by average resting queue depth.

**Tier d — d parameters (supervised reduction, key novelty):**
- Partial Least Squares (PLS) retaining d ∈ {1, 2, 3} components. Maximises covariance between level OFIs and returns. The natural supervised counterpart to PCA. Never applied to OFI aggregation before.

**Tier K — K = 10 parameters (fully supervised):**
- Elastic net on all K levels, with ridge and LASSO as robustness checks. Equivalent to multivariate MLOFI regression (Xu et al., 2019) under ridge.

Note: since each weighted OFI feeds a regression that re-estimates a slope β, only the direction of w in ℝ^K matters. Any positive rescaling is identical. The sum-to-unity convention is a display normalisation only.

All hyperparameters are selected within the training window using a temporal validation fold, preserving chronological ordering.

*[See Diagram: "Scheme selection engine" — DoF ladder with agentic loop and ablation baselines]*

### 3.6 Evaluation: contemporaneous and forward-looking

**Contemporaneous setting.** For each bucket size, OFI within the bucket predicts returns within the same bucket. This replicates the strong R² findings from Cont et al. (2014) and Xu et al. (2019) and serves as a sanity check that the pipeline is working correctly.

**Forward-looking setting (markout returns).** OFI aggregated over a period predicts future returns starting after that period closes. Following the daily bucketing and next-day markout approach of Lu, Reinert, and Cucuringu (2024), we define three markout return types:

- **CLCL** (close-to-close): today's close → tomorrow's close. Full next-day return including overnight.
- **CLOP** (close-to-open): today's close → tomorrow's open. Overnight information absorption.
- **tm_OPCL** (tomorrow's open-to-close): tomorrow's open → tomorrow's close. Next-day intraday price discovery only.

The decomposition CLCL ≈ CLOP + tm_OPCL (exact for log returns) lets us identify when information from today's order flow gets absorbed: overnight vs during the next trading session.

*[See Diagram: "Full OFI pipeline" — data flow from LOBSTER through to PnL analysis]*

### 3.7 Cross-impact analysis

Beyond self-impact (stock i's OFI → stock i's return), we test cross-impact (stock i's OFI → stock j's return), connecting to Cont, Cucuringu, and Zhang (2023).

**Design.** Within each GICS sector represented in the stock universe, compute the average weighted OFI of all other stocks in the sector and use it as an additional predictor alongside own-stock OFI.

**Two settings, explicitly:**
1. **Contemporaneous cross-impact:** stock i's within-bucket OFI → stock j's within-bucket return.
2. **Forward-looking cross-impact:** stock i's daily OFI → stock j's next-day markout return.

We test whether (a) cross-sectional OFI adds incremental R² beyond own-stock OFI, and (b) the optimal weighting scheme for the cross-sectional signal differs from the own-stock optimum.

### 3.8 Agentic orchestration loop

An orchestrator manages the hypothesis–evaluation loop across four specialised agents:

**Agent 1 — Hypothesis (full LLM).** Round 1: proposes the standard scheme menu (Tier 0, 1, d, K). Subsequent rounds: reads prior evaluation results from the validation set, identifies cross-stratum divergence, and proposes 1–3 refined or conditional schemes. Output: JSON array of proposals with name, description, executable Python code, and economically grounded rationale.

**Agent 2 — Code validator.** Validates Python syntax, restricts imports to numpy only, checks output shape and non-negativity.

**Agent 3 — Data agent.** Executes validated proposals, computes weight vectors, constructs weighted OFI signals.

**Agent 4 — Evaluation agent.** Runs expanding-window OLS regressions. Computes out-of-sample R² on the validation segment, stratified by liquidity, time of day, and volatility regime. Returns structured summary with scheme rankings and detected patterns.

**Convergence:** top-ranked scheme stable for 2 consecutive iterations (by validation R²), or max iterations reached. Scheme menu frozen and pre-registered before locked test set evaluation.

### 3.9 Agentic ablation

Same compute budget, three baselines:
1. Random search: 50 random weight vectors from Dirichlet distribution.
2. Grid search: α and λ on a fine grid; PCA/PLS/volume/queue included.
3. Bayesian optimisation: Optuna with validation R² as objective.

Comparison axes: best validation R², test R², and interpretability of discovered schemes. Even if the LLM matches Bayesian optimisation on R², it may discover conditional or hybrid schemes that parametric search cannot surface.

### 3.10 PnL analysis

Signal-based PnL with unit bet size (position = 1 when signal exceeds threshold, −1 when below negative threshold, 0 otherwise). Daily PnL tracking and cumulative analysis using AlphaMark tooling.

Transaction costs incorporated explicitly: half-spread at entry and exit using the contemporaneous quoted spread from LOBSTER2, plus $0.003/share Nasdaq liquidity-taking fee. Immediate fills at quoted prices assumed (limitation acknowledged — queue position modelling deferred).

Metrics: gross and net Sharpe ratio, average daily turnover, breakeven spread, daily PnL time series.

### 3.11 Data split

Three strictly non-overlapping temporal segments:

| Segment | Period | Purpose |
|---------|--------|---------|
| Training (~60%) | 2021 – mid-2023 | Fit weights, estimate regression slopes |
| Validation (~20%) | mid-2023 – mid-2024 | Agentic loop observes results here |
| Test (~20%) | mid-2024 – 2025 | Evaluated exactly once after pre-registration |

> **DECISION — Exact split boundaries:**
>
> - *Option A:* Jan 2021 – Jun 2023 / Jul 2023 – Mar 2024 / Apr 2024 – Dec 2025
> - *Option B:* Jan 2021 – Dec 2023 / Jan 2024 – Sep 2024 / Oct 2024 – Dec 2025
> - *Option C:* Ask Mihai for preferred boundaries (may want alignment with specific market events)
>
> *Recommendation:* Option A gives a longer training window, but confirm with Mihai.

### 3.12 Stratification

Results are stratified along three dimensions using only pre-forecast-origin data:

1. **Liquidity quartiles:** average quoted bid-ask spread over the prior 30 minutes.
2. **Time of day:** open (first 30 min), midday, close (last 30 min).
3. **Volatility regime:** realised volatility over the prior trading day, quartiled against trailing 20-day distribution.

### 3.13 Estimation specifications

Three specifications reported:
1. **Pooled:** one set of weights across all stocks jointly.
2. **By liquidity group:** weights estimated separately per liquidity quartile.
3. **Hierarchical shrinkage:** stock-level weights shrunk toward the pooled estimate.

---

## 4. Evaluation metrics

**Primary:** out-of-sample R² on the locked test set, per scheme, bucket size, markout type, and stratum. Pairwise Diebold–Mariano tests for statistical significance. Model Confidence Set (Hansen, Lunde, and Nason, 2011) computed once per bucket size on the test set.

**Economic:** PnL-based Sharpe ratios (gross and net), breakeven spread, daily PnL tracking.

**Stability:** weight vector stability across rolling windows for PLS and elastic net schemes.

---

## 5. One-week implementation plan

### Day 1 — Access and infrastructure
- [ ] Email [TN] for LOBSTER2 account
- [ ] Set up UCLA VPN for data download
- [ ] Set up Hoffman2 environment (conda, dependencies)
- [ ] Download LOBSTER2 data for 2–3 pilot stocks to validate pipeline
- [ ] Set up project directory structure

### Day 2 — OFI computation pipeline
- [ ] Implement raw event parsing from LOBSTER2 format
- [ ] Implement OFI computation at each level (bid/ask queue changes)
- [ ] Implement signal decomposition into trade/cancel/submit OFI
- [ ] Implement time bucket aggregation (all 6 sizes)
- [ ] Implement rolling z-score standardisation
- [ ] Validate: reproduce known OFI statistics from Cont et al. (2014) as sanity check

### Day 3 — Weighting schemes and evaluation framework
- [ ] Implement all Tier 0 and Tier 1 schemes
- [ ] Implement PLS (Tier d) using scikit-learn
- [ ] Implement elastic net / ridge / LASSO (Tier K)
- [ ] Build the evaluation framework: expanding-window OLS, OOS R² computation
- [ ] Implement contemporaneous evaluation (within-bucket R²)
- [ ] Implement markout return computation (CLCL, CLOP, tm_OPCL)

### Day 4 — Agentic system
- [ ] Implement the LLM Hypothesis Agent (hypothesis_agent.py from earlier session)
- [ ] Implement code validator (Agent 2)
- [ ] Implement data agent (Agent 3) — weight computation and signal construction
- [ ] Implement evaluation agent (Agent 4) — structured output with stratified R²
- [ ] Wire up the orchestrator loop with convergence detection
- [ ] Run first iteration on pilot stocks to verify loop works end-to-end

### Day 5 — Scale to full universe + cross-impact
- [ ] Download remaining stocks (10–15 total)
- [ ] Submit Hoffman2 array jobs for full evaluation across all stock–scheme pairs
- [ ] Implement cross-impact: within-sector average OFI as additional predictor
- [ ] Run contemporaneous and forward-looking cross-impact evaluations

### Day 6 — PnL and ablation
- [ ] Implement PnL framework (unit bet, daily tracking, transaction costs)
- [ ] Implement ablation baselines (random search, grid search, Optuna)
- [ ] Run ablation with same compute budget as agentic loop
- [ ] Generate PnL time series and Sharpe ratios for top schemes

### Day 7 — Results and presentation
- [ ] Compile results tables: R² by scheme × bucket × markout type × stratum
- [ ] Generate comparison figures (agentic vs ablation baselines)
- [ ] Write up initial findings summary
- [ ] Prepare materials for next advisor meeting

> **DECISION — What if LOBSTER2 access takes more than 1 day?**
>
> - *Option A:* Use synthetic/simulated LOB data to build and test the full pipeline while waiting for access, then swap in real data
> - *Option B:* Use publicly available LOBSTER sample data (limited stocks/dates) as a placeholder
> - *Option C:* Start with a different data source (e.g. TAQ from WRDS) and adapt when LOBSTER2 arrives
>
> *Recommendation:* Option A — build against a well-defined data interface so real data drops in with no code changes. This is the biggest risk to the 1-week timeline.

---

## 6. Key open decisions for Mihai

1. **Stock universe:** specific tickers, or selection criteria only? Does the group have a preferred list?
2. **AlphaMark:** what is it (Python package, internal tool, conceptual framework)? Where is the repo/documentation?
3. **Data split boundaries:** any preference for alignment with specific market events?
4. **Standardisation window:** confirm 5-day baseline with sensitivity checks is acceptable.
5. **Market microstructure slides:** where to access them (group drive, email)?
6. **Cross-impact scope:** within-sector only, or test broader cross-sectional structures?

---

## 7. Expected results and contributions

**What the first week should produce:**
- Contemporaneous R² tables across all schemes, bucket sizes, and signal types, confirming the pipeline works and reproducing known findings.
- Forward-looking markout R² tables showing which schemes predict CLCL vs CLOP vs tm_OPCL, revealing when order flow information gets absorbed.
- Initial evidence on whether optimal level-decay differs across signal types (the Approach A payoff).
- First agentic loop iteration with at least one LLM-proposed conditional scheme.
- Preliminary PnL results for top schemes.
- Basic cross-impact results for within-sector pairs.

**What the full project contributes to the literature:**
- First systematic comparison of interpretable OFI weighting schemes as a bias–variance tradeoff ladder.
- First application of PLS to OFI aggregation — supervised dimension reduction that maximises covariance with returns.
- Signal-type-specific level-decay analysis (Approach A), revealing whether trade, cancellation, and submission OFI have structurally different information profiles across book depth.
- Markout decomposition (CLCL/CLOP/tm_OPCL) isolating when order flow information gets absorbed.
- Cross-impact extension connecting aggregation to the cross-impact literature.
- Agentic ablation quantifying whether LLM-based hypothesis generation adds value over standard search.

---

## 8. Limitations

- **LOBSTER2 is Nasdaq-only;** results may differ for NYSE or non-US markets.
- **The locked test set covers a single period;** results may not generalise to structurally different regimes.
- **PnL assumes immediate fills at quoted prices;** queue position modelling is a natural extension but not included.
- **The 1-week timeline is aggressive;** data access delays are the primary risk. The pipeline should be built against a clean interface so real data drops in without code changes.
- **Overfitting risk for Tier K and Tier d schemes,** mitigated but not eliminated by the three-way split and shrinkage estimation.

---

## 9. References

Bouchaud, J.-P., Farmer, J.D., & Lillo, F. (2009). How markets slowly digest changes in supply and demand. *Handbook of Financial Markets*, Elsevier.

Cont, R., Cucuringu, M., & Zhang, C. (2023). Cross-impact of order flow imbalance in equity markets. *Quantitative Finance*, 23(10), 1373–1393.

Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.

Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

Hansen, P.R., Lunde, A., & Nason, J.M. (2011). The Model Confidence Set. *Econometrica*, 79(2), 453–497.

Kelly, B. & Pruitt, S. (2015). The three-pass regression filter. *Journal of Econometrics*, 186(2), 294–316.

Lu, Y., Reinert, G., & Cucuringu, M. (2024). Trade co-occurrence, trade flow decomposition, and conditional order imbalance in equity markets. *Quantitative Finance*, 24(6), 779–809.

Petit, N., Cucuringu, M., & Cartea, Á. (2025). Data-driven trade flow decomposition for exchange-traded funds and their constituents. *ICAIF '25*.

Sitaru, B., Calinescu, A., & Cucuringu, M. (2023). Order flow decomposition for price impact analysis. *ICAIF '23*.

Xu, K., Gould, M.D., & Howison, S.D. (2019). Multi-level order-flow imbalance in a limit order book. *Market Microstructure and Liquidity*, 4(03n04).

Wold, S., Sjöström, M., & Eriksson, L. (2001). PLS-regression: a basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems*, 58(2), 109–130.

Zhang, Y., Cucuringu, M., Shestopaloff, A.Y., & Zohren, S. (2025). ClusterLOB: Enhancing trading strategies by clustering orders in limit order books. *Quantitative Finance*.

Zou, H. & Hastie, T. (2005). Regularization and variable selection via the elastic net. *JRSS-B*, 67(2), 301–320.
