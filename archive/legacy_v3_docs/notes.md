In the OFI Weightikng Schemes folder there are currently a number of agents based on the project documents. in the ajarose location, there is a folder called LOBSTER_Sample. I want you to use the data in that folder to accurately re-evaluate the existing agents. 




4. Agentic component is underspecified
  The proposal calls the LLM orchestrator "the agentic contribution" but doesn't describe the mechanics: What is the LLM's input (a table of R² results?
  raw coefficients?)? What is its output format (a new weight vector? a Python snippet?)? How is the hypothesis encoded for the next evaluation run? Spec out the agentic loop concretely — even a rough flowchart of inputs/outputs — before building it, otherwise it will be the hardest part to
  retrofit.



   K = 10 levels
  
  Yes, use all 10. It's the LOBSTER maximum, it's what Cont et al. (2023) use for their PCA benchmark, and it gives your weighting schemes the full range
  to differentiate on — a scheme that places weight only on levels 1–3 should be able to discover that organically. No reason to artificially truncate.

  ---
  Sample period: 2018–2021 (3 years)

  This is the sweet spot. You get:
  - A calm pre-COVID baseline (2018–Feb 2020) for your volatility stratification's low-regime
  - The March 2020 dislocation as an extreme stress test
  - Post-COVID normalization with elevated retail activity (2020–2021)

  Three years gives the expanding window enough history to stabilize learned weights before you're deep into out-of-sample evaluation. Avoid going
  further back (pre-2016 Nasdaq microstructure is less representative) or using only recent data (2022–2024 has unusual macro volatility that may not
  generalize).

  ---
  Stock count: 50 Nasdaq stocks, stratified by liquidity

  Select from Nasdaq-100 constituents to ensure LOBSTER coverage and data quality. Divide the universe into 4 liquidity quartiles by average relative
  bid-ask spread (not volume — spread directly maps to your stratification dimension), then draw ~12–13 stocks per quartile. This gives you genuine
  cross-sectional variation without ballooning compute.

  With Hoffman2, 100 stocks is computationally feasible, but 50 is sufficient for the horse race and keeps storage manageable — LOBSTER message files for
  liquid Nasdaq stocks run ~50–200MB per stock-day, so 50 stocks × ~756 trading days ≈ 2–3TB, which is workable on the cluster.

  ---
  Liquidity criteria (exclusions)

  Exclude any stock with:
  - Average daily volume < $50M (avoids microstructure noise from thin books)
  - More than 5 trading halts in the sample period
  - Any ticker change or major corporate event (merger, spinoff) mid-sample — these break the stationarity assumption in your expanding window

  ---
  Hoffman2 note
  
  The expanding-window evaluation is embarrassingly parallel across stocks and schemes. Structure your job array so each node handles one stock × one
  scheme combination — that's 50 × 7 = 350 independent jobs, each running the full time series of daily forecasts. The LLM orchestrator loop sits outside
  this and triggers new job arrays for proposed hybrid schemes. This architecture maps cleanly onto Hoffman2's job scheduler.

---

# Execution Plan: OFI Weighting Schemes Project

## Overview

This project conducts a systematic comparison of economically motivated weighting schemes for multi-level order flow imbalance (MLOFI). The goal is to determine which aggregation method best predicts short-term price movements, and whether the optimal scheme varies across market conditions (liquidity, time of day, volatility).

**Core insight:** Order flow imbalance at Level 1 (the top of the order book) is powerful, but deeper levels carry additional information. Equal weighting across levels is naive; the question is: what's the right weighting?

The project tests 7 schemes (equal, inverse-level, exponential decay, volume-proportional, queue-proportional, learned via Elastic Net, and PCA-integrated as a benchmark). An agentic orchestration loop then iteratively proposes and evaluates refined or hybrid schemes based on detected patterns, refining the hypothesis until convergence.

---

## Full-Scale Infrastructure

The prototype (Phases 0–2) was built and validated on PSA 2016 sample data running
locally. Scaling to the full study requires three additional pieces of infrastructure.

### LOBSTER Data Acquisition (2018–2021, 50 stocks)

The LOBSTER data format is identical across all stocks and years — `data_loader.py`
and `time_aggregation.py` work without modification. What changes is scale and
selection.

**Stock universe selection (do before purchasing data):**
1. Start from Nasdaq-100 constituents as of January 2018
2. Compute average relative bid-ask spread for each stock (from a cheaper data
   source like TAQ daily summaries, or from an initial small LOBSTER sample)
3. Stratified sample: ~12–13 stocks per spread quartile → 50 stocks total
4. Exclusion criteria (from the proposal):
   - Average daily dollar volume < $50M
   - More than 5 trading halts in the sample period
   - Ticker change or major corporate event (merger, spinoff) mid-sample
5. Record the final list with selection rationale in a `stock_universe.csv`

**Data order from LOBSTER:**
- 50 tickers × Jan 2018 – Dec 2021 × 10 levels
- Request both message files and orderbook files
- Estimated size: ~2–3 TB (50–200 MB per stock-day for liquid Nasdaq names)

**Directory structure on Hoffman2:**
```
/u/project/GROUP/lobster_data/
  AAPL_2018-01-01_2021-12-31_10/
    AAPL_2018-01-02_34200000_57600000_message_10.csv
    AAPL_2018-01-02_34200000_57600000_orderbook_10.csv
    ...
  MSFT_2018-01-01_2021-12-31_10/
    ...
```
Each stock gets its own directory, identical in structure to the current
`_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10/`. Every script that takes
`--data-dir` already handles this.

### Hoffman2 HPC Cluster

The expanding-window evaluation is embarrassingly parallel across stocks.
Each Hoffman2 job runs `run_evaluation.py --data-dir /path/to/STOCK_X` for
one stock. After all jobs complete, `aggregate_results.py` collects the
per-stock JSONs into pooled results.

**Environment setup** (one-time):
```bash
# On Hoffman2 login node
module load python/3.11
python3 -m venv ~/ofi_env
source ~/ofi_env/bin/activate
pip install numpy pandas scikit-learn anthropic
```

**Job submission** (per evaluation round):
```bash
#!/bin/bash
#$ -t 1-50              # array job, one task per stock
#$ -l h_data=8G,h_rt=4:00:00
#$ -cwd -o logs/ -e logs/

source ~/ofi_env/bin/activate
STOCK=$(sed -n "${SGE_TASK_ID}p" stock_list.txt)
DATA_DIR="/u/project/GROUP/lobster_data/${STOCK}"
python3 Phase\ 2/run_evaluation.py \
  --data-dir "$DATA_DIR" \
  --output-dir "results/${STOCK}"
```

**Compute budget:**
- Per stock: ~3 minutes (static + data-dep schemes) + ~30 minutes (elastic net)
  = ~35 min on ~756 trading days
- 50 stocks in parallel → wall clock ~35 min per evaluation round
- Phase 3 loop runs ~3–5 rounds → total ~2–3 hours of cluster time

**Phase 3 orchestrator** runs on a login node (or a single interactive node).
It reads the completed job results, calls the Claude API, proposes new schemes,
submits a new job array, and waits for completion. This outer loop is lightweight.

### Claude Console API (Anthropic SDK)

The Claude Console account provides API access for the Hypothesis Agent in Phase 3.
Instead of rule-based pattern matching, the agent calls Claude to analyze evaluation
results and propose refined weighting schemes.

**Setup:**
```bash
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."   # from console.anthropic.com
```

**Cost estimate per round:**
- Input: ~4K tokens (evaluation JSON with R² tables, rankings, weight vectors)
- Output: ~2K tokens (1–3 scheme proposals with code and rationale)
- At Sonnet pricing: ~$0.02 per API call
- 3–5 rounds × 1 call each = ~$0.10 total (negligible)

**Integration point:** The orchestrator (`Phase 3/orchestrator.py`) calls
`anthropic.Anthropic().messages.create()` with a structured prompt containing
the evaluation results, and parses the response as JSON scheme proposals.
The rest of the pipeline (validator, data agent, evaluation) is pure Python
with no API dependency.

---

## Execution Phases

### Phase 0: Foundation & Infrastructure (Understanding the Data)

**Goal:** Set up the project structure and build comfort with LOBSTER data.

**Key Concepts to Understand:**
- **LOBSTER data structure:** Event-level limit order book snapshots with bid/ask prices and quantities at up to 10 price levels. Messages show submissions, cancellations, executions.
- **Order flow imbalance (OFI):** At each level k, OFI_k = (bid volume - ask volume) at that level. Net buying pressure. High positive OFI = more buy orders waiting at that level.
- **Multi-level OFI:** A vector [OFI_1, OFI_2, ..., OFI_10]. Levels near the top are more sensitive to price changes (informed trading concentrates there); deeper levels provide incremental information.
- **What we're aggregating:** A single scalar signal from the 10-element vector. Different weighting schemes emphasize different levels.

**Steps:**

1. **Explore LOBSTER_Sample directory**
   - Understand file structure: orderbook snapshots, trade files, message formats
   - Pick one stock and one day of data
   - Write a simple script to load and inspect the raw data
   - Compute OFI_k for each level k manually to verify you understand the calculation
   
2. **Build a data loader**
   - Write a function that loads LOBSTER data for a given stock and date range
   - Parse event timestamps, price levels, volumes
   - Compute mid-price (average of best bid and ask)
   - Compute OFI vector [OFI_1, ..., OFI_10] for each timestamp
   - Output: a DataFrame with columns [timestamp, OFI_1, OFI_2, ..., OFI_10, mid_price_return]
   
3. **Validate the pipeline**
   - Spot-check: does OFI spike before price changes? (It should, for informed trading.)
   - Compare summary statistics (mean OFI, std, correlation across levels) to published papers if possible
   - This is your validation baseline; you'll return to it in Phase 2.

  1. Unzip the 2016 PSA archive (200MB) — you have it already extracted
  2. Parse a single day's message + orderbook file 
  3. Compute OFI vectors [OFI_1, ..., OFI_10] from the orderbook snapshots
  3. Compute OFI vectors [OFI_1, ..., OFI_10] from the orderbook snapshots
  4. Compute mid-prices: (BidPrice_1 + AskPrice_1) / 2
  5. Compute returns: mid-price changes over 1/5/10-minute horizons
  6. Verify OFI spikes before price jumps (it should)
  - Prices are scaled up by 10,000 (so you must divide by 10,000 to get actual dollar prices)
  - Sizes are in shares
  - Time is a float in seconds (9:58:02 AM = 35882 sec after midnight)


**Deliverables:** Data loader module, sample inspection notebook showing OFI vectors and basic statistics.

**Status:** ✅ COMPLETE (2026-05-29). See `Phase 0/PHASE_0_SUMMARY.md`.

**Full-scale transition — no code changes required.** `data_loader.py` is stock-agnostic:
it takes `(message_file, orderbook_file)` and returns a DataFrame. The same function
works for any LOBSTER stock and date range. The only action item is data acquisition
(purchase 50 stocks from LOBSTER) and transfer to Hoffman2.

**Known limitation to carry forward:** OFI is defined as snapshot queue imbalance
(BidSize_k − AskSize_k), not the stricter Cont-Kukanov-Stoikov (2014) incremental
flow. This is documented and acceptable for this study. Phase 0's `return_h` columns
are h-event shifts, not h-minute — this is corrected in Phase 2's
`time_aggregation.py` which bins to calendar time.

---

### Phase 1: Core Weighting Scheme Implementation (Building Individual Schemes)

**Goal:** Implement the 7 weighting schemes and understand what each one is doing conceptually.

**Key Concepts to Understand:**
- **Weighting scheme:** A function that takes the number of levels (10) and returns a weight vector w = [w_1, ..., w_10] where w_k ≥ 0 and Σ w_k = 1.
- **Aggregation:** weighted_OFI_t = Σ w_k × OFI_{t,k}. This single scalar at each time step replaces the 10-level vector.
- **Why different schemes:** Different schemes encode different beliefs about market microstructure. Inverse-level says "top of book dominates." Exponential decay says "smooth decay with depth." Elastic Net says "let the data tell us which levels matter (with regularization to avoid overfitting)."

**Steps:**

1. **Equal weight (w_k = 1/K)**
   - Simplest baseline: just average the 10 levels
   - Code: 5 lines
   - Understanding: "All levels equally informative" — almost certainly wrong, but a reference point

2. **Inverse-level (w_k ∝ 1/k)**
   - Weights levels by the reciprocal of their depth
   - w_k = (1/k) / Σ(1/j) for j=1 to K
   - Code: 5 lines
   - Understanding: "Top of book dominates, but deeper levels matter proportionally less"

3. **Exponential decay (w_k ∝ exp(−λk))**
   - Weights decay exponentially with depth
   - w_k = exp(−λk) / Σ exp(−λj)
   - λ is a hyperparameter tuned via expanding-window validation (will explain in Phase 2)
   - Code: 10 lines
   - Understanding: "Smooth decay from top to bottom; λ controls how fast the decay"

4. **Volume-proportional (w_k = V_k / Σ V_j)**
   - Weights by average order arrival volume at each level
   - Compute V_k = mean volume arriving at level k within a training window
   - w_k = V_k / Σ V_j
   - Code: 15 lines
   - Understanding: "Heavier activity at a level → more weight." Empirical, but not necessarily predictive.

5. **Queue-proportional (w_k = Q_k / Σ Q_j)**
   - Weights by average queue size (resting orders) at each level
   - Compute Q_k = mean quantity of standing orders at level k within a training window
   - w_k = Q_k / Σ Q_j
   - Code: 15 lines
   - Understanding: "Bigger order book at a level → more weight." Reflects market depth."

6. **Learned weights via Elastic Net (w_k = Elastic Net coefficients)**
   - Within a training window, regress mid-price returns on the un-aggregated 10-level OFI vector: r_t = α + Σ β_k × OFI_{t,k} + ε
   - Elastic Net (Zou & Hastie, 2005) solves: minimize ||r - Σ β_k × OFI_k||² + α×λ×||β||_1 + (1-α)×λ×||β||_2
   - α ∈ [0,1] controls L1/L2 balance; λ controls overall regularization strength
   - Both α and λ are tuned via expanding-window validation
   - w_k = β_k / Σ |β_j| (normalize coefficients to sum to 1)
   - Code: ~30 lines (sklearn)
   - Understanding: "Data-driven: which levels *actually* predict returns (with regularization to avoid overfitting)." This answers the core question: do all levels matter equally?

7. **PCA-integrated (w = first principal component of scaled OFIs)**
   - Pre-processing: scale each level's OFI by its average queue depth, OFI'_{t,k} = OFI_{t,k} / avg_queue_k
   - Apply PCA to the scaled OFI matrix (rows = timestamps, columns = scaled OFI levels)
   - Extract the first principal component: a weight vector that maximizes variance explained
   - w_k = loading of PC1 on level k (normalized to sum to 1)
   - Code: ~15 lines (sklearn)
   - Understanding: "Unsupervised: find the linear combination of OFI levels that captures the most variance." Different from Elastic Net because it doesn't look at returns; it just finds the direction of maximum OFI variance.

**Implementation Approach:**

- Create a Python module `schemes.py` with a function for each scheme:
  ```python
  def equal_weight(n_levels):
      return np.ones(n_levels) / n_levels
  
  def inverse_level(n_levels):
      w = 1 / np.arange(1, n_levels+1)
      return w / w.sum()
  
  def exponential_decay(n_levels, lam):
      w = np.exp(-lam * np.arange(1, n_levels+1))
      return w / w.sum()
  
  # ... and so on
  ```

- For each scheme, write a minimal test:
  - Check: w has the right shape (n_levels,)
  - Check: all weights ≥ 0
  - Check: weights sum to 1
  - Check: no NaN or Inf values

**Deliverables:** `schemes.py` module with all 7 weighting functions, unit tests for each.

**Status:** ✅ COMPLETE (2026-05-31). 36/36 tests pass, including integration test
on real LOBSTER data.

**Full-scale transition — no code changes required.** All 7 scheme functions are
data-agnostic. They accept arrays of any length and return valid weight vectors.
Phase 3 will add new schemes dynamically; the Code Validator ensures every proposed
scheme satisfies the same contract (shape, non-negative, sum-to-one, no NaN/Inf).

**Design decisions to remember:**
- `volume_proportional` uses `mean(|OFI_k|)` as an activity proxy, not message-file
  arrival volume (documented approximation)
- `queue_proportional` uses `bid + ask` (total resting depth), correcting the
  Agents/ prototype which used `|bid − ask|`
- `elastic_net_learned` returns `(w, best_alpha, l1_ratio)` — the extra values are
  for logging/diagnostics
- `pca_integrated` returns `(w, explained_variance_ratio)` — EVR is logged

---

### Phase 2: Evaluation Framework (Expanding-Window Regression)

**Goal:** Build the out-of-sample evaluation infrastructure that measures how well each weighted OFI signal predicts future price changes.

**Key Concepts to Understand:**

- **Out-of-sample R²:** Training on data from time 1 to t, then evaluating predictive power on data from time t to t+h (the future). Never train on the data you test on.
- **Expanding-window design:** Day 1: train on nothing (skip). Day 2: train on Day 1, test on Day 2. Day 3: train on Days 1–2, test on Day 3. And so on. The window grows daily. This respects time ordering — no data leakage.
- **Regression:** r_{t+h} = α + β × weighted_OFI_t + ε. We want to know: does OFI_t predict r_{t+h}? β should be positive (buy pressure → price up). R² measures the fraction of return variance explained by OFI.
- **Hyperparameter tuning within expanding windows:** For schemes that have hyperparameters (exponential decay's λ, Elastic Net's α and λ), we tune them *within* the training window by holding out the most recent portion as a temporal validation set. Train on days 1 to t-v, validate on days t-v+1 to t, then retrain on days 1 to t and forecast day t+1.

**Steps:**

1. **Implement expanding-window regression**
   ```python
   def expanding_window_regression(ofi_vector, returns, h=1, min_train_days=10):
       """
       ofi_vector: (n_timestamps,) aggregated OFI signal
       returns: (n_timestamps,) mid-price returns
       h: forecast horizon in minutes (1, 5, or 10)
       
       Returns: out_of_sample_r2, predictions, actuals
       """
       results = []
       for t in range(min_train_days, len(returns) - h):
           # Train on days 0 to t
           X_train = ofi_vector[:t].reshape(-1, 1)
           y_train = returns[h:t+h]
           
           # Forecast day t+1
           X_test = ofi_vector[t:t+1].reshape(-1, 1)
           y_test = returns[t+h:t+h+1]
           
           # OLS regression
           beta = (X_train.T @ X_train)^{-1} @ X_train.T @ y_train
           pred = X_test @ beta
           
           results.append({'pred': pred, 'actual': y_test})
       
       return compute_r2(predictions, actuals)
   ```

2. **Implement temporal hyperparameter validation**
   - For any scheme with hyperparameters, within each training window [0, t]:
   - Split [0, t] into [0, t-v] (train) and [t-v+1, t] (validation)
   - Evaluate all candidate hyperparameter values on the validation set
   - Pick the best, retrain on [0, t], forecast t+1
   - This ensures hyperparameters are selected on *held-out* future data relative to training, preserving time ordering

3. **Aggregate weights per day within each training window**
   - Volume-proportional and queue-proportional require computing average volume/queue within the training window
   - Elastic Net and exponential decay have hyperparameters to tune
   - Key: recompute these *daily* as the window expands. Do not use fixed weights from the initial training window.

4. **Compute out-of-sample R² for each scheme**
   - For each stock and each horizon h ∈ {1, 5, 10} minutes:
   - Run expanding-window regression for all 7 schemes
   - Store: [scheme_name, stock, horizon, oos_r2]

5. **Validate the pipeline**
   - Compare R² across horizons: closer horizons should have higher R² (less noise, more signal)
   - Compare across stocks: more liquid stocks (lower spreads) might have more predictable OFI signals
   - Sanity check: Elastic Net's learned weights should put some weight on Level 1 (top of book) — if it zeroes out Level 1, something is wrong

**Deliverables:** `evaluation.py` module with expanding-window regression and temporal validation functions. Sample output: a table of R² values across schemes, stocks, and horizons.

**Status:** ✅ COMPLETE (2026-06-01). 23/23 tests pass. Full evaluation run on
PSA 2016 (252 days, 232 OOS test days, 1.87M predictions) completed.

**Files:**
- `Phase 2/time_aggregation.py` — event → 1-min calendar-time bins
- `Phase 2/evaluation.py` — expanding-window OLS, Campbell-Thompson OOS R²,
  λ tuning via temporal validation
- `Phase 2/run_evaluation.py` — CLI script, writes JSON + pickle results
- `Phase 2/test_evaluation.py` — 23 tests

**PSA 2016 baseline results (h=1 min OOS R²):**
1. exponential_decay (+0.000173)
2. inverse_level (+0.000111)
3. elastic_net_learned (+0.000063)
4. volume_proportional (+0.000027)
5. pca_integrated (+0.000005)
6. queue_proportional (+0.000001)
7. equal_weight (−0.000006)

**Full-scale transition — minor changes:**
1. `run_evaluation.py` updated with `--output-dir` flag so each stock writes to its
   own directory (for Hoffman2 job array use)
2. New `Phase 2/aggregate_results.py` script reads per-stock JSONs after the job
   array completes and produces pooled results (rankings averaged across stocks,
   per-liquidity-quartile rankings, etc.)
3. No changes to `evaluation.py` or `time_aggregation.py` — they already process
   one stock at a time, which is exactly what each Hoffman2 job does

**What the evaluation confirmed:**
- Top-of-book weighting dominates (exp_decay, inverse_level lead)
- Equal weight is worst, validating the core hypothesis
- Elastic Net correctly concentrates weight at Level 1 (w₁ = 0.549)
- All sanity checks pass: h=1 has highest R² for 6/7 schemes

---

### Phase 3: Agentic Orchestration System (Iterative Hypothesis Generation)

**Goal:** Build the loop that proposes, validates, and evaluates hypotheses about better weighting schemes.

**Key Concepts to Understand:**

- **Agentic loop:** A feedback loop where a hypothesis-generation agent reads evaluation results and proposes new schemes based on detected patterns. These proposals are validated, evaluated, and the process repeats.
- **Why it's useful:** Humans can propose schemes (inverse-level, exponential decay), but machines can spot patterns in the results that suggest refinements (e.g., "inverse-level dominates for liquid stocks, exponential decay for illiquid ones — try a hybrid").

**Four Agent Roles:**

1. **Hypothesis Agent**
   - Round 1: Proposes the 7 baseline schemes
   - Subsequent rounds: Reads evaluation results and proposes 1–3 refined or novel schemes
   - Input: JSON summary of prior evaluation results with rankings, detected patterns (e.g., "exponential_decay wins overall but shows 3x variation in R² across liquidity quartiles")
   - Output: JSON array with fields: name, description, code (Python to compute weights), basis (rationale from prior results)
   - Code format: must be valid Python that defines a function `compute_weights(n_levels)` returning a 1D numpy array of length n_levels, non-negative, summing to 1
   
2. **Code Validator Agent**
   - Checks each proposal's code
   - Validates: syntax correct, no dangerous imports (numpy only), produces valid weight vector (right shape, all ≥ 0, sums to 1), no NaN/Inf, can execute without error
   - Returns: approved schemes or rejection reasons with actionable feedback
   - Acts as safety guard: prevents compute waste on broken code
   
3. **Data Agent**
   - For each approved scheme, executes the weight-computation code
   - Computes weighted OFI: weighted_OFI_t = Σ w_k × OFI_{t,k}
   - Saves signal as JSON: `{"stock": "AAPL", "scheme": "exponential_decay_liquidity_conditional", "date": "2018-01-02", "ofi_signal": [...]}`
   - Acts as the bridge between hypothesis and evaluation
   
4. **Evaluation Agent**
   - Loads weighted OFI signals for all schemes
   - Runs expanding-window OLS: r_{t+h} = α + β × weighted_OFI_t + ε for h ∈ {1, 5, 10}
   - Computes out-of-sample R² stratified by liquidity quartile, time of day, volatility regime
   - Detects patterns: "inverse_level dominates Q1 liquidity (R²=0.35), exponential_decay dominates Q4 (R²=0.18), no clear time-of-day effect"
   - Returns structured JSON: {rankings: [{scheme, r2, rank}], patterns: [{pattern, evidence}], stratified_results: [{scheme, stratum, r2}]}

**Agentic Loop Concrete Mechanics:**

The loop has two modes depending on infrastructure:
- **Local (prototype):** Run on PSA 2016 sample data, sequential, fast iteration
- **Hoffman2 (full-scale):** Run on 50 stocks, job arrays for evaluation, Claude API
  for hypothesis generation

```python
# orchestrator.py pseudocode
import anthropic
client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var

eval_results = load_phase2_baseline_results()  # Phase 2 output
all_round_results = [eval_results]

for round_num in range(1, max_rounds + 1):
    # 1. Hypothesis Agent — call Claude API
    prompt = build_hypothesis_prompt(eval_results, round_num)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    proposals = parse_scheme_proposals(response)  # list of {name, description, code, basis}

    # 2. Code Validator — pure Python, no API
    approved, rejected = validate_proposals(proposals)
    log_rejected(rejected)

    # 3. Data Agent — compute weighted OFI for new schemes
    #    On Hoffman2: submit job array, wait for completion
    #    Locally: run sequentially
    new_signals = compute_signals(approved, daily_data)

    # 4. Evaluation Agent — expanding-window OOS R²
    #    Reuses Phase 2's evaluation.py
    new_results = evaluate_schemes(new_signals, daily_data)

    # 5. Merge with prior results and check convergence
    eval_results = merge_results(eval_results, new_results)
    all_round_results.append(eval_results)

    if check_convergence(all_round_results):
        break

save_final_results(eval_results, all_round_results)
```

**Steps:**

1. **Build the Code Validator** (simplest, no API dependency)
   - Input: list of `{"name": "...", "description": "...", "code": "..."}`
   - The `code` field must be valid Python that, when executed in a sandbox
     with only numpy available, defines a function `compute_weights(n_levels)`
     returning a 1D numpy array of length `n_levels`, non-negative, summing to 1
   - Execution: `exec(code, {"np": np})` in a restricted namespace
   - Checks: syntax valid, no dangerous imports, correct output shape, non-negative,
     sums to 1, no NaN/Inf, executes without error
   - Output: `{"approved": [...], "rejected": [{"name": "...", "reason": "..."}]}`
   - Rejection reasons are fed back to the Hypothesis Agent in the next round so
     Claude can fix the proposal

2. **Build the Data Agent**
   - Input: approved scheme proposals
   - For each scheme: execute `compute_weights(10)` to get w, then compute
     `weighted_OFI_t = Σ w_k × OFI_{t,k}` for all timestamps
   - For data-dependent schemes (those whose code accesses `ofi_train`, `bid_sizes`,
     etc.): the sandbox provides these as additional variables
   - Output: per-scheme weighted OFI signal arrays, saved to disk

3. **Build the Evaluation Agent** (reuses Phase 2 infrastructure)
   - Input: new scheme signals
   - Execution: calls `expanding_window_evaluate()` from Phase 2's `evaluation.py`
     with the new schemes added alongside the 7 baselines
   - On Hoffman2: each stock is a separate job; `aggregate_results.py` collects
   - Output: JSON with rankings, R² tables, weight vectors

4. **Build the Hypothesis Agent (Claude API)**
   - **Round 1 input:** Phase 2 baseline results (7 schemes × 3 horizons × R² table,
     plus weight vectors and per-stock breakdowns)
   - **Round 2+ input:** All prior round results plus any rejected proposals
   - **Prompt structure:**
     ```
     You are an expert in market microstructure analyzing OFI weighting scheme results.

     ## Current Results
     {evaluation_results_json}

     ## Prior Rejected Proposals (if any)
     {rejected_proposals_with_reasons}

     ## Task
     Based on the patterns in these results, propose 1–3 refined or novel
     weighting schemes. For each proposal, provide:
     - name: short snake_case identifier
     - description: one-sentence explanation
     - code: valid Python (numpy only) defining compute_weights(n_levels)
     - basis: which specific result pattern motivated this proposal

     Respond with a JSON array of proposals.
     ```
   - **What Claude should look for:**
     - Which schemes dominate at which horizons? (e.g., "exp_decay leads at h=1
       and h=5 — try steeper decay for h=1, shallower for h=5")
     - Do learned weights resemble any heuristic? (e.g., "elastic_net puts 55% on
       Level 1, similar to inverse-level-squared — try w_k ∝ 1/k²")
     - Are there strata where rankings flip? (e.g., "inverse_level wins for tight
       spreads, volume_proportional wins for wide spreads — propose a
       spread-conditional scheme")
     - Can top schemes be combined? (e.g., "ensemble of exp_decay and inverse_level")
   - **Output format:** JSON array of proposals, each with name/description/code/basis

5. **Implement convergence criterion**
   - Convergence: top-ranked scheme (by R² at h=1 minute) is the same for
     2 consecutive rounds
   - Or: max_rounds reached (default 5)
   - Store all intermediate results for the Phase 5 convergence analysis

**Hoffman2 integration for Phase 3:**

The orchestrator runs on a Hoffman2 login node (or interactive session). Each
evaluation round submits a job array (50 stocks × new schemes). The orchestrator
polls for job completion, then aggregates results and calls Claude. Typical
wall-clock time per round: ~35 minutes evaluation + ~10 seconds API call.

```
Round 1: orchestrator reads Phase 2 results → Claude proposes 2 new schemes
         → validate → submit 50-stock job array → wait ~35 min → aggregate
Round 2: orchestrator reads merged results → Claude proposes 2 more schemes
         → validate → submit job array → wait ~35 min → aggregate
         → top scheme stable → converged
```

Total Phase 3 wall clock: ~2–3 hours on Hoffman2, ~$0.10 in API costs.

**Deliverables:** `Phase 3/orchestrator.py`, `Phase 3/hypothesis_agent.py`,
`Phase 3/code_validator.py`, `Phase 3/data_agent.py`. Sample output showing
2–3 iteration run with Claude-proposed schemes, detected patterns, and
convergence status. Do NOT extend the `Agents/` directory — it has blocking
issues documented in `issues.md`.

---

### Phase 4: Stratified Analysis & Statistical Testing

**Goal:** Understand whether optimal schemes vary across market conditions and test whether performance differences are statistically significant.

**Key Concepts to Understand:**

- **Stratification:** Split results by liquidity (bid-ask spread), time of day, and volatility. Do the same schemes win in all conditions, or do optimal schemes vary?
- **Multiple testing problem:** If we compare 7 schemes, there are 21 pairwise comparisons. If we naively run t-tests with α=0.05, we expect ~1 false positive. Statistical corrections address this.
- **Model Confidence Set:** A method that identifies the subset of schemes that are statistically indistinguishable from the best performer. This is more informative than asking "is A significantly better than B?" because it answers "which schemes are all equally good?"

**Steps:**

1. **Stratified R² computation**
   - For each (stock, scheme, horizon) triplet, break down R² by stratum:
     - Liquidity strata: Q1 (best/tightest spread), Q2, Q3, Q4 (worst/widest spread)
     - Time-of-day strata: "Open" (9:30–10:30), "Midday" (10:30–15:00), "Close" (15:00–16:00) Eastern Time
     - Volatility strata: Q1 (lowest volatility), Q2, Q3, Q4 (highest volatility)
   - Output: a table with rows = [scheme, stock, horizon, stratum] and columns = [R², error, n_obs]

2. **Visualization and pattern detection**
   - Heatmaps: R² across schemes (rows) and strata (columns) for each stock and horizon
   - Identify patterns manually first:
     - "Does inverse_level always win, or only for certain strata?"
     - "Does Elastic Net learn weights that match inverse-level?"
     - "Does time-of-day matter?"

3. **Pairwise Diebold-Mariano tests**
   - For each pair of schemes, test H0: "scheme A and scheme B have equal predictive accuracy"
   - DM test statistic: `DM = (e_A - e_B)' M (e_A - e_B) / Var(...)`, where e_A and e_B are prediction errors
   - Returns p-value for each pair
   - Correction: Apply Bonferroni or similar correction for multiple tests (21 tests in a 7-scheme comparison)

4. **Model Confidence Set (MCS)**
   - Alternative to pairwise tests: find the largest subset of models whose performance is indistinguishable
   - Algorithm: start with all 7 schemes. Remove the worst performer. Test if the removed scheme is significantly worse than the remaining 6. If not, it's in the MCS. Repeat.
   - Output: a subset of schemes (e.g., [inverse_level, exponential_decay, learned_elastic_net]) that are all statistically equivalent
   - Interpretation: "These 3 schemes are equally good and significantly better than the others" or "All 7 schemes are indistinguishable" (weak result)

5. **Secondary: PnL analysis**
   - For top-ranked schemes, simulate a simple trading strategy:
     - If weighted_OFI_t > threshold, go long 1 share at time t
     - Close at time t+h
     - Compute realized P&L
   - Accumulate across all (stock, day) pairs
   - Questions: "Do better R² schemes generate better PnL? Is the strategy profitable?"
   - Risk: look-ahead bias if threshold is tuned on test data; use validation-set thresholds only

**Deliverables:** Stratified R² tables and heatmaps, DM test results with p-values, MCS membership list, PnL simulation results.

**Status:** NOT STARTED. Depends on Phase 3 completion and full 50-stock results.

**Full-scale transition notes:**

The prototype evaluation (PSA 2016) produces only within-stock strata (time-of-day,
volatility). The full 50-stock dataset adds *cross-sectional* strata (liquidity
quartiles based on bid-ask spread). This is where the most interesting patterns
should emerge — does the optimal weighting depend on how liquid the stock is?

**Key differences from single-stock prototype:**
- Liquidity strata are *across stocks* (Q1 = tightest-spread 12 stocks, Q4 = widest)
  not within-stock. The `stock_universe.csv` from data acquisition records each
  stock's quartile assignment.
- Time-of-day and volatility strata remain *within-stock* (computed per stock-day)
- DM tests pool forecast errors across stocks within each stratum
- MCS is computed per stratum — the "best scheme for liquid stocks" may differ from
  the "best scheme for illiquid stocks," which is the central finding of the paper
- Minimum cell size: ≥ 2000 observations per stratum (flag and skip cells below this)

**DM test implementation notes:**
- Use Newey-West HAC variance with lag = h−1 (h-step forecasts have overlap-induced
  autocorrelation in the loss differential)
- For the multi-stock panel, cluster standard errors by stock-day
- Apply MCS (Hansen-Lunde-Nason 2011) as the primary multiple-comparison framework;
  pairwise DM + Bonferroni is a robustness check

**PnL strategy specification (from issues.md §12):**
- Position: +1 share if weighted_OFI > 0, −1 if < 0, flat at threshold
- Hold for h minutes, close, repeat
- Cost: half-spread per trade (from the data's spread column)
- Equal capital per trade, no compounding
- Threshold selected on validation fold, NOT on test data

---

### Phase 5: Learned Weights Stability & Convergence

**Goal:** Understand the robustness of learned weights and wrap up the iterative refinement.

**Key Concepts to Understand:**

- **Weight stability:** Do Elastic Net weights fluctuate wildly across rolling windows, suggesting overfitting? Or are they stable, suggesting genuine signal?
- **Convergence:** Has the iterative hypothesis–evaluation loop found a stable top performer, or are rankings shifting?

**Steps:**

1. **Rolling-window weight analysis**
   - For the Elastic Net scheme, compute weights in rolling windows (e.g., each week)
   - Track: does Level 1 always get high weight? Do top levels get higher weight than deep levels? Do weights diverge wildly?
   - Plot: weight time series for each level
   - Interpretation: stable weights → genuine signal; volatile weights → possibly overfitting or regime-dependent structure

2. **Across-stock weight consistency**
   - Elastic Net learns weights for each stock separately
   - Question: are learned weights similar across stocks, or highly heterogeneous?
   - If weights vary, is the variation correlated with stock characteristics (liquidity, sector)?

3. **Comparison: learned vs. heuristic weights**
   - How close are Elastic Net weights to inverse-level weights or exponential decay weights?
   - If learned weights are close to a simple heuristic, the heuristic is a good approximation
   - If learned weights are very different, the data is telling us something about market structure that the heuristics miss

4. **Convergence check**
   - Did the iterative hypothesis loop stabilize?
   - Top-ranked scheme in round 2 ≈ round 3 ≈ round 4?
   - Or did rankings shift, suggesting more refinement is needed?
   - Decision: freeze hypotheses if converged, or run additional iterations if not

5. **Robustness checks**
   - Elastic Net with different α (L1/L2 balance): report LASSO (α=1) and Ridge (α=0) alongside Elastic Net
   - PCA with and without queue-depth normalization: how much does the normalization matter?
   - Re-run evaluation on a held-out stock (not in training) to test out-of-sample generalization

**Deliverables:** Weight stability plots, comparison tables, convergence summary, final ranking of schemes with statistical significance indicators (MCS membership).

**Status:** NOT STARTED. Depends on Phase 3 and Phase 4 completion.

**Full-scale transition notes:**

With 50 stocks, the across-stock weight consistency analysis (step 2) becomes the
most interesting part of Phase 5. Key questions that only the full dataset can answer:

- **Do learned weights cluster by liquidity tier?** If all tight-spread stocks
  produce similar Elastic Net weights (e.g., 60% Level 1, 20% Level 2) while
  wide-spread stocks produce different weights (e.g., 30% Level 1, 15% each for
  Levels 2–5), that's a structural finding about market microstructure.
- **Is there a "universal" heuristic?** If the average Elastic Net weight vector
  across 50 stocks is close to exponential decay with λ ≈ 0.3, then the simple
  heuristic is as good as the data-driven approach for most stocks.
- **Does the agentic loop converge to the same winner across stocks?** If Claude
  proposes a hybrid scheme that wins for PSA but loses for AAPL, the finding is
  that optimal aggregation is stock-specific (or tier-specific), not universal.

**Weight stability metric (from issues.md §17):**
Use turnover: `Σ|w_k(t) − w_k(t−1)|` per week for the Elastic Net scheme. Stable
weights (turnover < 0.1) suggest genuine signal; volatile weights (turnover > 0.5)
suggest overfitting or regime shifts.

---

## Summary: Data Flow

```
LOCAL PROTOTYPE (done)              FULL-SCALE (Hoffman2)
─────────────────────               ─────────────────────
PSA 2016, 252 days                  50 stocks, 2018–2021, ~3 TB
        │                                   │
    Phase 0: data_loader.py             Phase 0: same code, more data
    (event-level LOB → OFI)             (one run per stock-day)
        │                                   │
    Phase 1: schemes.py                 Phase 1: same code, no changes
    (7 scheme functions)                (same 7 functions)
        │                                   │
    Phase 2: evaluation.py              Phase 2: same code per stock
    (expanding window, OOS R²)          (job array: 50 parallel jobs)
    run_evaluation.py                   run_evaluation.py --data-dir STOCK_X
        │                               aggregate_results.py collects
        │                                   │
    Phase 3: orchestrator.py            Phase 3: same orchestrator
    (Claude API → new schemes)          (submits job arrays, calls Claude)
    (sequential evaluation)             (parallel evaluation on Hoffman2)
        │                                   │
    Phase 4: stratified analysis        Phase 4: stratified analysis
    (within-stock strata only)          (cross-stock liquidity quartiles
        │                                + within-stock time/vol strata)
        │                                   │
    Phase 5: stability                  Phase 5: stability + cross-stock
    (single stock weight evolution)     (50 stocks, tier-level patterns)
        │                                   │
    Local results                       Final paper results
```

**What runs where:**
- Phase 0–2 evaluation: Hoffman2 job array (50 parallel jobs, ~35 min wall clock)
- Phase 3 orchestrator: Hoffman2 login node (lightweight, calls Claude API)
- Phase 3 evaluation rounds: Hoffman2 job arrays (submitted by orchestrator)
- Phase 4–5 analysis: can run locally on aggregated results (small JSONs)

**Output:** A report ranking schemes, describing which scheme wins in which
conditions, statistical significance of differences, and evidence for/against
each scheme's economic rationale.