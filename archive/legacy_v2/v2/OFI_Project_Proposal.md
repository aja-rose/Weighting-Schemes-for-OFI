# Alternative Weighting Schemes for Multi-Level Order Flow Imbalance
## Project Proposal

---

## 1. Introduction

Order flow imbalance (OFI) — the net pressure from buy versus sell orders at the top of the limit order book — is a central quantity in market microstructure. Cont, Kukanov, and Stoikov (2014) established that OFI explains the majority of contemporaneous short-interval price variation, with a near-linear relationship that is robust across stocks and time scales. Xu, Gould, and Howison (2019) extended this to a multi-level OFI (MLOFI) vector spanning deeper price levels, showing that contemporaneous explanatory power improves monotonically with each additional level, with diminishing marginal gains. Subsequent work has demonstrated that OFI-based features also carry forward-looking predictive power for future returns (Sitaru, Calinescu, and Cucuringu, 2023; Kolm, Turiel, and Westray, 2023), though the question of how to optimally aggregate across book levels for prediction remains open.

These findings raise a natural question: how should OFI across levels be aggregated into a single signal? Equal weighting is implausible given that informed activity concentrates near the top of the book. The only existing aggregation method — PCA-based "integrated OFI" (Cont, Cucuringu, and Zhang, 2023) — is data-driven but unsupervised and lacks economic interpretability. This project conducts a systematic horse race of economically motivated weighting schemes, evaluated out-of-sample and stratified by liquidity, time of day, and volatility. An agentic system iterates through hypothesis generation and refinement, using LLM-based reasoning to propose conditional or hybrid schemes informed by empirical patterns.

---

## 2. Related Work

The OFI framework originates with Cont et al. (2014), who showed that net order flow at the best bid and ask explains the majority of short-interval price variation for 50 NYSE stocks. This built on foundational microstructure theory (Kyle, 1985; Hasbrouck, 1991) and the broader price-impact literature surveyed by Bouchaud, Farmer, and Lillo (2009). Xu et al. (2019) extended OFI to multiple book levels, establishing that deeper levels carry incremental predictive information. Su et al. (2021) introduced a log-transformed generalized OFI (log-GOFI) that improves out-of-sample R² from roughly 35% to over 85% on Chinese equities by addressing heavy-tailed queue distributions. Sitaru, Calinescu, and Cucuringu (2023) decomposed OFI by event type (adds, cancels, trades), achieving large gains in forward-looking prediction.

The most directly relevant work is Cont, Cucuringu, and Zhang (2023), whose study of cross-asset order flow impact also introduced PCA-integrated OFI — a data-driven aggregation that retains the first principal component of multi-level OFIs, explaining over 89% of variance and outperforming both single-level and multivariate OFI models. While the paper's primary contribution is the cross-impact analysis, the PCA aggregation methodology is the most relevant benchmark for our work, as it is the only existing method for reducing multi-level OFI to a single weighted signal. However, PCA maximises variance rather than predictive power, and its weights are not economically interpretable. Deep learning approaches (Zhang, Zohren, and Roberts, 2019; Kolm, Turiel, and Westray, 2023) learn implicit nonlinear mappings from the full book but sacrifice interpretability entirely. No prior work systematically compares explicit weighting schemes or examines how optimal aggregation varies across market conditions.

---

## 3. Methodology

Let OFI_k denote order flow imbalance at level k = 1, …, K. We define the weighted aggregate:

**OFI_w = Σ w_k × OFI_k**

and compare the following schemes:

| Scheme | Definition |
|---|---|
| **Equal weight** | w_k = 1/K |
| **Inverse-level** | w_k ∝ 1/k |
| **Exponential decay** | w_k ∝ exp(−λk), with λ selected by holding out the most recent portion of the training window as a temporal validation set |
| **Volume-proportional** | w_k = V_k / Σ V_j, weighting by average volume of order arrivals at each level |
| **Queue-proportional** | w_k = Q_k / Σ Q_j, weighting by average resting queue size |
| **Learned weights** | Elastic Net (Zou & Hastie, 2005) on a training window to maximise predictive R²; LASSO and Ridge reported as robustness checks |
| **PCA-integrated** *(benchmark)* | OFI at each level is first normalised by the average queue depth at that level, then PCA is applied and the first principal component is retained, following Cont et al. (2023). The queue-depth normalisation is a pre-processing step that prevents levels with larger queues from dominating the variance — this is distinct from the queue-proportional weighting scheme above, which weights the *aggregated* OFI by queue size. As a robustness check, we also report results for unnormalised PCA to isolate the effect of the scaling step. |

For each scheme, we regress future mid-price returns over horizons h ∈ {1, 5, 10} minutes on the weighted OFI signal using an **expanding-window design**. The estimation window grows daily and forecasts are generated for the subsequent day, ensuring strict out-of-sample evaluation that respects temporal ordering. All hyperparameters — λ for exponential decay, the Elastic Net mixing parameter α and penalty strength, and any lookback windows for volume- or queue-proportional weights — are selected within each training window by holding out the most recent portion as a temporal validation set, preserving chronological ordering at every stage. Results are stratified along three dimensions:

1. Liquidity quartiles (bid-ask spread)
2. Time of day (open, midday, close)
3. Volatility regime (realised volatility quartiles)

#### 3.1 Agentic Orchestration Loop

An orchestrator agent manages the hypothesis–evaluation loop across four specialized agents:

**Agent 1: Hypothesis Agent**
- *Round 1*: Proposes the seven standard schemes (equal, inverse-level, exponential decay, volume-proportional, queue-proportional, learned, PCA-integrated).
- *Subsequent rounds*: Reads prior evaluation results and proposes 1–3 refined or novel schemes based on detected patterns.
- *Output format*: JSON array of proposals, each containing:
  ```
  {
    "name": "scheme_name",
    "description": "human-readable description",
    "code": "validated_python_code_to_compute_weights",
    "basis": "rationale based on prior results"
  }
  ```
  The `code` field is executable Python that computes a weight vector `w` of shape `(n_levels,)` given `n_levels` (the number of order book levels).

**Agent 2: Code Validator Agent**
- Validates each proposed scheme before evaluation.
- Checks:
  - Python syntax is valid
  - No dangerous imports (only numpy allowed)
  - Code executes without error
  - Output is a valid weight vector: correct shape, all non-negative, sums to 1 (or is auto-normalized)
  - No NaN or Inf values
- Returns approved schemes and rejection reasons for any that fail.
- Acts as a safety guard: malformed or unsafe code is caught before compute is wasted.

**Agent 3: Data Agent**
- Receives validated scheme proposals.
- For each scheme, executes the validated code to compute the weight vector `w`.
- Computes the weighted OFI signal: `weighted_OFI_t = Σ w_k × OFI_{t,k}` for each time step.
- Saves the signal as JSON for the Evaluation Agent.

**Agent 4: Evaluation Agent**
- Loads weighted OFI signals.
- Runs expanding-window OLS regressions: `r_{t+h} = α + β × weighted_OFI_t + ε` for each horizon h ∈ {1, 5, 10}.
- Computes out-of-sample R², stratified by liquidity quartile, time of day, and volatility regime.
- Detects strata patterns (e.g., "inverse_level dominates for Q1, volume_proportional for Q4").
- Returns a structured JSON summary with:
  - Rankings of schemes by OOS R²
  - Detected patterns and cross-stratum divergences
  - Stratified R² results for all schemes

**Loop Closure**
The evaluation summary from Agent 4 becomes the input to Agent 1 in the next iteration. The Hypothesis Agent analyzes patterns (e.g., "exponential decay dominates but shows liquidity dependence") and proposes refinements (e.g., "try liquidity-conditional exponential decay" or "try steeper power laws"). Convergence is achieved when the top-ranked scheme (by r_1 OOS R²) is stable for 2 consecutive iterations, or max_iterations is reached.

---

## 4. Data

The project uses LOBSTER (Limit Order Book System — The Efficient Reconstructor) data, which reconstructs full limit order book states from Nasdaq ITCH feed messages. LOBSTER provides event-level LOB snapshots at up to 10 price levels on each side, including bid/ask prices and quantities, along with a matched message file recording every order book event (submissions, cancellations, executions). Trade data derived from the message file are used to compute mid-price returns and volume profiles. All 10 available price levels are used (K = 10), consistent with Cont et al. (2023), allowing weighting schemes to discover the effective depth organically rather than truncating it a priori.

**Sample period:** January 2018 – December 2021 (3 years, approximately 756 trading days). This window captures a calm pre-COVID baseline, the March 2020 volatility dislocation, and the post-COVID recovery with elevated retail activity — providing genuine variation across all three stratification dimensions (liquidity, time of day, volatility regime).

**Stock universe:** 50 Nasdaq stocks drawn from Nasdaq-100 constituents to ensure LOBSTER coverage and data quality. Stocks are selected by stratified sampling across four quartiles of average relative bid-ask spread, with approximately 12–13 stocks per quartile, ensuring cross-sectional variation in liquidity. Stocks are excluded if they have average daily volume below $50M, more than five trading halts in the sample period, or a ticker change or major corporate event (merger, spinoff) mid-sample, as these break the stationarity assumptions of the expanding-window design.

**Storage and compute:** At approximately 50–200 MB per stock-day for liquid Nasdaq names, the full dataset is estimated at 2–3 TB and will be processed on the Hoffman2 high-performance computing cluster. The expanding-window evaluation is structured as an embarrassingly parallel job array across stock–scheme pairs (50 stocks × 7 schemes = 350 independent jobs), with the agentic orchestrator submitting additional job arrays for proposed hybrid schemes.

---

## 5. Evaluation

The **primary metric** is out-of-sample R². Pairwise Diebold-Mariano tests (1995) assess whether accuracy differences are statistically significant. The **Model Confidence Set** (Hansen, Lunde, and Nason, 2011) identifies the subset of schemes whose performance is statistically indistinguishable from the best, addressing the multiple-testing problem.

As a **secondary metric**, we compute the PnL of a simple strategy that trades in the direction of the OFI signal to assess economic significance. We also examine the stability of learned weights across rolling windows to gauge overfitting.

---

## 6. Contributions and Limitations

This project provides the first systematic comparison of interpretable weighting schemes for multi-level OFI, filling the gap between unsupervised PCA aggregation and black-box deep learning. The stratified analysis will reveal whether optimal aggregation is universal or context-dependent, with implications for execution algorithms and trading strategies.

**Key limitations:**

- Overfitting risk for learned weights despite Elastic Net regularisation
- The multiple-testing burden from comparing many schemes
- Potential asset-class specificity of results
- Additional hyperparameters (λ, lookback windows) that introduce design choices requiring careful handling
- Code Validator constrains new schemes to numpy-only implementations; schemes requiring state or complex logic may not be proposable
- Hypothesis Agent's refinement strategy is rule-based in the prototype; upgrading to an LLM requires ensuring proposals are constructive and not redundant with prior rounds

---

## References

Bouchaud, J.-P., Farmer, J.D., & Lillo, F. (2009). How markets slowly digest changes in supply and demand. *Handbook of Financial Markets*, Elsevier.

Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.

Cont, R., Cucuringu, M., & Zhang, C. (2023). Cross-impact of order flow imbalance in equity markets. *Quantitative Finance*, 23(10), 1373–1393.

Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

Hansen, P.R., Lunde, A., & Nason, J.M. (2011). The Model Confidence Set. *Econometrica*, 79(2), 453–497.

Hasbrouck, J. (1991). Measuring the information content of stock trades. *Journal of Finance*, 46(1), 179–207.

Kolm, P.N., Turiel, J., & Westray, N. (2023). Deep order flow imbalance. *Mathematical Finance*, 33(4), 1044–1081.

Kyle, A.S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.

Sitaru, B., Calinescu, A., & Cucuringu, M. (2023). Order flow decomposition for price impact analysis. *ICAIF '23*.

Su, Z. et al. (2021). The price impact of generalized order flow imbalance. *arXiv:2112.02947*.

Xu, K., Gould, M.D., & Howison, S.D. (2019). Multi-level order-flow imbalance in a limit order book. *Market Microstructure and Liquidity*, 4(03n04).

Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.

Zou, H. & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B*, 67(2), 301–320.
