# Simple OOS R2 Refactor Plan

## Purpose

Reconfigure the project as a Cont-Cucuringu-style empirical OFI study.

The headline question is:

> Do alternative multi-level OFI weighting schemes improve out-of-sample return explanatory or predictive power, measured by OOS R2?

This is not a trading-strategy project. Net PnL, threshold calibration, execution modeling, and AlphaMark-style reporting should not drive the core implementation. Trading costs should be treated as a limitation or simple robustness check, not as the optimization target.

## Guiding Constraints

- Run everything locally.
- Keep implementation simple before adding agentic complexity.
- Use OOS R2 as the primary metric.
- Preserve a strict train / validation / locked-test split.
- Open the locked test set only after model and scheme choices are frozen.
- Prefer one clean active pipeline over multiple parallel pipelines.
- Reuse existing loader, reconstruction, decomposition, and bucketing code where reliable.
- Avoid adding cross-impact, MCS, PnL, or LLM code until the basic comparison works.

## Terminology

- **Weighting scheme:** the method for collapsing OFI across the 10 book levels, such as equal weights, exponential decay, PCA, PLS, or ridge.
- **Evaluation model:** the regression that uses the weighted OFI signal to explain or predict returns.
- **Headline metric:** Campbell-Thompson-style OOS R2 against a simple historical-mean benchmark.

## Phase 0: Sanity And Scope

Goal: prove the data construction and target alignment are correct before building the project outward.

Minimal run:

- 1-2 tickers.
- 1 bucket size, likely `1min`.
- Contemporaneous return target.
- One short forward target.
- Equal-weight OFI and PCA-integrated OFI only.

Checks:

- Contemporaneous OFI should produce sensible positive OOS R2.
- Forward OOS R2 may be weaker, but signs and magnitudes should be interpretable.
- OFI signs, return alignment, standardization, and split dates should be audited.

Go / no-go rule:

- If contemporaneous OOS R2 is weak or negative, stop and debug the pipeline.
- Do not build agents or additional schemes on top of a broken baseline.

## Phase 1: Basic Scheme Comparison

Goal: build the core project.

Compare exactly these schemes first:

- Equal weights.
- Exponential decay.
- PCA.
- PLS.
- Ridge.

Primary output:

```text
ticker | bucket | target | scheme | train_r2 | val_oos_r2 | test_oos_r2
```

Aggregate output:

```text
scheme | mean_test_oos_r2 | median_test_oos_r2 | wins | rank
```

Rules:

- No agent.
- No LLM.
- No net PnL.
- No threshold calibration.
- No cost heatmap.
- No AlphaMark export.

This phase should be boring, reproducible, and easy to explain.

## Phase 2: Cont-Cucuringu-Style Robustness

Goal: broaden the empirical study after Phase 1 is correct.

Add selectively:

- More tickers.
- More bucket sizes.
- Contemporaneous vs forward targets.
- Pooled vs per-stock estimation, if useful.
- Coefficient summaries and stability diagnostics.

Cost treatment:

- Do not optimize net PnL.
- Do not claim a tradeable strategy.
- If costs are discussed, use a simple robustness check such as turnover or implied signal-change frequency.
- Frame costs as a caveat: OFI schemes are compared by explanatory or predictive power, not by simulated execution profit.

Avoid until needed:

- Full cross-impact.
- Model Confidence Set.
- Bootstrap-heavy inference.
- Large scheme ladders beyond the five Phase 1 schemes.

## Phase 3: Closed-Menu Agentic Search

Goal: add an agentic component without making the science unstable.

The agent may propose combinations from a fixed menu of already-implemented weighting schemes.

Example candidate:

```text
trade = equal
cancel = ridge
submit = exponential
```

Rules:

- The agent sees train and validation results only.
- Candidate schemes are deterministic and validated before scoring.
- The agent cannot write new code in this phase.
- Final choices are frozen before locked-test evaluation.
- Locked test is opened once.

This phase supports an agentic contribution while keeping the scored search space finite and auditable.

## Phase 4: Local LLM Scheme Proposal

Goal: let a local LLM propose genuinely new scheme ideas after the baseline project is stable.

Local means the model runs through a local interface such as Ollama, llama.cpp, LM Studio, or another local model server. If an external API is used, the project is no longer fully local and should say so.

Possible LLM-proposed schemes:

- Segmented near/far depth weighting.
- Piecewise exponential decay.
- Liquidity-conditioned weighting.
- Monotone-constrained ridge.
- Hybrid PCA/ridge schemes.

Rules:

- New LLM-proposed schemes should first be validation-only exploratory results.
- Do not let the LLM repeatedly touch the locked test set.
- A promising invented scheme should be frozen and tested in a later clean run.
- Keep generated code sandboxed and small.

## Recommended Refactor Shape

Prefer a simple new active path while keeping old code available as reference:

```text
src/study/
  data.py
  schemes.py
  evaluate.py
  experiment.py
  report.py
  agent.py
  llm.py
```

Initial implementation should only require:

- `data.py`
- `schemes.py`
- `evaluate.py`
- `experiment.py`
- `report.py`

Add `agent.py` in Phase 3 and `llm.py` in Phase 4.

## What To Cut From The Active Path For Now

- Net PnL optimization.
- Threshold calibration.
- Execution assumptions.
- AlphaMark reporting.
- Cost heatmaps.
- Large prediction CSV dumps.
- Free-form LLM code generation.
- Bayesian / Optuna search.
- Full 14-stock runs before Phase 0 sanity checks pass.

## Minimal Success Definition

The project is successful at Phase 1 if it produces a clean, reproducible comparison of equal, exponential, PCA, PLS, and ridge OFI weighting schemes by OOS R2 on a strict temporal split.

The later agentic and LLM phases are extensions, not prerequisites for a coherent project.
