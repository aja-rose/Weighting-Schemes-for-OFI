# Alternative Weighting Schemes for OFI

## Research question

What is the optimal way to aggregate order flow imbalance across multiple levels of the limit order book, and can an agentic system discover weighting schemes that outperform naive equal-weighting?

## Motivation

Standard OFI computes the imbalance at the best bid and ask (Level 1). Multi-level OFI sums across deeper levels, but the question of how to weight those levels is unresolved. Equal weighting treats Level 1 and Level 10 as equally informative, which is unlikely given that most informed trading activity concentrates near the top of the book. The right weighting scheme should reflect where information resides — and this may vary across stocks (liquid vs. illiquid), time of day (open vs. close), and market conditions.

## Agent architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR AGENT                        │
│   Manages hypothesis-test loop, tracks results across iterations │
└──────┬───────────┬──────────────┬────────────────────────────────┘
       │           │              │
       ▼           ▼              ▼
┌────────────┐ ┌───────────┐ ┌──────────────────────────────────┐
│ HYPOTHESIS │ │   DATA    │ │          EVALUATION AGENT        │
│   AGENT    │ │   AGENT   │ │                                  │
│            │ │           │ │ For each weighting scheme:       │
│ Proposes   │ │ - LOB     │ │ - Predictive regression          │
│ weighting  │ │   data    │ │ - OOS R²                         │
│ schemes:   │ │ - Returns │ │ - PnL with strategy              │
│ - Equal    │ │ - Volume  │ │ - Compare across liquidity tiers │
│ - 1/level  │ │   profiles│ │ - Compare across times of day    │
│ - Volume-  │ │           │ │ - Synthesize: which scheme wins  │
│   weighted │ │           │ │   where and why?                 │
│ - Exp decay│ │           │ │                                  │
│ - Learned  │ │           │ │                                  │
│   (OOS opt)│ │           │ │                                  │
│ - LLM      │ │           │ │                                  │
│   proposes │ │           │ │                                  │
│   new ones │ │           │ │                                  │
└────────────┘ └───────────┘ └──────────────────────────────────┘
```

## What the agent does

It systematically tests every weighting scheme by asking the same question: "If I combine levels using this weighting, how well does the resulting OFI number predict the stock's return over the next 1, 5, or 10 minutes?" The agent runs this test, compares all the schemes, and then — this is the agentic part — the LLM looks at the results and reasons about why certain schemes work better. It might notice "exponential decay wins for liquid stocks but volume-proportional wins for illiquid ones" and propose a hybrid: use decay weights for liquid names and volume weights for illiquid ones.

## Agent details

### 1. Hypothesis agent

Proposes a set of weighting schemes to test:

- **Equal weight**: w_k = 1/K for levels k = 1, …, K
- **Inverse-level**: w_k = 1/k (more weight on top of book)
- **Exponential decay**: w_k = exp(−λk) for decay parameter λ
- **Volume-proportional**: w_k = V_k / Σ V_j where V_k is average volume at level k
- **Queue-proportional**: w_k = Q_k / Σ Q_j where Q_k is average queue size at level k
- **Learned weights**: Optimize weights to maximize predictive R² on a training set, then evaluate OOS
- After initial results, the LLM reasons about patterns and proposes refinements (e.g., "Level 1 dominates for liquid stocks but deeper levels matter more for illiquid stocks — try a liquidity-conditional scheme")

### 2. Data agent

Same as Proposal 3 — LOB snapshots, mid-price returns, volume profiles.

### 3. Evaluation agent

For each weighting scheme:

- Compute the weighted multi-level OFI: OFI_weighted = Σ w_k × OFI_k
- Regress h-step returns on OFI_weighted
- Compute OOS R² using expanding-window estimation
- Stratify results by: liquidity quartile (bid-ask spread), time of day (open, midday, close), volatility regime
- Rank schemes by OOS R² and strategy PnL

## Data requirements

LOB snapshots at multiple levels, trade data for returns.

## Evaluation metrics

- **Primary**: Out-of-sample R² of return prediction for each weighting scheme
- **Horse race**: Pairwise Diebold-Mariano tests comparing forecast accuracy across schemes
- **Stratified analysis**: R² by liquidity tier, time of day, volatility regime
- **Economic**: PnL improvement from best weighting vs. equal weighting
- **Stability**: How much do optimal weights change across rolling windows?

## Limitations to analyze

- Learned weights are prone to overfitting — the in-sample optimal weights may not generalize
- The number of weighting schemes tested creates a multiple-testing problem
- Results may be asset-specific and not generalize across markets
- Exponential decay and volume-proportional weights have hyperparameters (λ, lookback window) that introduce additional design choices

---

## Potential Extensions / Additions

### Time-of-day conditioning

The optimal weighting almost certainly changes throughout the trading day. At the open, the book is thin and volatile — maybe only Level 1 matters because deeper levels are stale. At midday, the book is thick and stable — deeper levels carry more information. Near the close, auction dynamics kick in and the whole structure shifts again. The extension: estimate separate optimal weights for morning, midday, and close, and test whether a time-varying scheme beats a static one.

### Volatility-regime conditioning

On calm days, the order book is deep and orderly — information might be distributed across many levels. On volatile days (earnings announcements, Fed meetings, geopolitical shocks), the book thins out and only the top levels are reliable. Test whether the optimal weighting flips between regimes, and build an agent that detects the current regime and switches schemes accordingly.

### Tick-size dependence

Stocks with large tick sizes (where the minimum price increment is large relative to the price) have very different book structures than small-tick stocks. In large-tick stocks, huge queues pile up at Level 1 because the next level is a full cent away. In small-tick stocks, orders spread more evenly across levels. The extension: show that the optimal OFI weighting depends on tick size, and propose a tick-size-adaptive scheme.

### Decay-weighted OFI over time

Instead of weighting across levels of the book, weight across time. Current OFI should matter more than OFI from 5 minutes ago, but how fast should the weight decay? Combine both dimensions: weight across levels and across time lags, creating a 2D weighting surface. This connects to idea #12 (optimal time window) but in the microstructure domain.

### Order type decomposition before weighting

Not all order flow is created equal. A new limit order arriving is different from a cancellation, which is different from a market order eating into the book. Before weighting across levels, decompose OFI at each level into arrivals, cancellations, and executions. Then test whether weighting the components separately improves prediction — maybe cancellations at Level 5 are more informative than new arrivals at Level 5, because cancellations at depth signal that an informed trader is pulling out.

### Nonlinear aggregation

All the weighting schemes above are linear — you take a weighted sum. But the relationship between levels might be nonlinear. For instance, what matters might not be the weighted average OFI across levels, but whether all levels agree in direction (unanimous buy pressure across Levels 1–10 is a much stronger signal than mixed pressure). You could test a simple nonlinear feature: the fraction of levels where OFI is positive, or the min/max OFI across levels, alongside the weighted sum.

### Cross-sectional weighting

Instead of asking "what's the best weighting for this stock," ask "what's the best weighting for this type of stock?" Cluster your universe into groups by liquidity, sector, or volatility, learn weights per cluster, and test whether cluster-specific weights outperform a one-size-fits-all scheme. This connects to Cucuringu's ClusterLOB work.

---

## Combine w/ OFD

```
Step 1: Parse LOB data, compute mid-price returns
              ↓
Step 2: At each level (1–10), decompose OFI into three components
      - Arrival OFI:      new orders showing up
      - Cancellation OFI: existing orders being pulled
      - Execution OFI:    resting orders getting filled
              ↓
Step 3: Apply different weighting schemes across levels,
        separately for each component
      - Equal weight on all 30 features
      - Inverse-level decay on all 30
      - Let Lasso select freely from all 30
              ↓
Step 4: Compare prediction accuracy
      - Does decomposed + weighted beat standard OFI?
      - Does decomposed + weighted beat decomposed + equal weight?
      - Does decomposed + weighted beat weighted + not decomposed?
      - These three comparisons isolate the value of each idea
              ↓
Step 5: LLM agent interprets the Lasso sparsity pattern
      - Which components at which levels survive selection?
      - Does the pattern change by liquidity tier or time of day?
      - Generate economic hypotheses for why
```

## Going beyond what the existing papers do

**Angle 1 — Adaptive, regime-conditional weighting.** Study how the optimal decomposition weights change across market regimes. Does cancellation-OFI at depth matter much more during high-volatility periods, while arrival-OFI at Level 1 dominates during calm markets, and that a regime-switching model outperforms static approaches?

**Angle 2 — Cross-asset decomposed OFI.** Cont et al. (2023) did cross-asset OFI but with standard (non-decomposed) flow. Sitaru et al. (2023) did decomposition but single-asset. Combine both: does the ETF's cancellation-OFI predict constituent returns differently than the ETF's arrival-OFI? If cancellations in SPY's book predict individual stock returns but arrivals don't, that tells you something specific about how information propagates through ETF arbitrage.

**Angle 3 — Tick-size-dependent optimal decomposition.** ClusterLOB shows that tick size matters for clustering. Does the relative importance of arrivals vs. cancellations vs. executions reverse across tick-size regimes? Large-tick stocks have massive queues at Level 1 where cancellations are very informative (queue position games). Small-tick stocks have thin queues where new arrivals drive price discovery. Try to demonstrate a clean structural relationship between tick size and the optimal decomposition weights.

