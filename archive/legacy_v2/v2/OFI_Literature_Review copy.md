# Literature Review: Alternative Weighting Schemes for Multi-Level Order Flow Imbalance

## 1. Foundations: OFI and the Linear Price Impact Model

The concept of order flow imbalance as a driver of short-term price dynamics originates with Cont, Kukanov, and Stoikov (2014), who studied order book events — limit orders, market orders, and cancellations — across 50 U.S. stocks using NYSE TAQ data. Their central finding is that, over short intervals, mid-price changes are primarily explained by OFI, defined as the net imbalance between supply and demand at the best bid and ask. The relationship is strikingly linear, with a slope inversely proportional to market depth, and proves robust across time scales, intraday seasonality adjustments, and individual stocks. This paper also links the linear OFI–price relationship to the well-known square-root law connecting price impact to trading volume, though they note the volume-based relationship is noisier.

This work sits within a broader tradition in market microstructure. Kyle (1985) established the theoretical link between informed order flow and permanent price impact. Hasbrouck (1991) provided early empirical evidence connecting trade sequences to information content. Bouchaud, Farmer, and Lillo (2009) offered a comprehensive survey of how markets slowly incorporate supply-and-demand imbalances into prices, emphasising the long-memory properties of order flow and the resulting implications for impact, liquidity, and volatility. Together these works establish order flow as the fundamental channel through which information reaches prices.

## 2. Beyond Level 1: Multi-Level OFI

A critical limitation of the original Cont et al. (2014) framework is that OFI is measured only at the best bid and ask — Level 1 of the order book. Xu, Gould, and Howison (2019) addressed this directly by introducing Multi-Level Order-Flow Imbalance (MLOFI), a vector-valued quantity that captures net order flow at each of the top *K* price levels. Using high-quality Nasdaq data for six liquid stocks, they fit a linear relationship between MLOFI and contemporaneous mid-price changes and found that out-of-sample goodness-of-fit improves monotonically with each additional level included. This result is important for your project because it demonstrates that deeper levels do carry incremental information — but the paper does not address *how* to optimally weight them. It simply uses a multivariate regression, which implicitly learns level-specific coefficients, but does not impose or compare explicit weighting structures.

Zhang and Cliff (2020) extended this line of work into agent-based settings, demonstrating that automated trading agents equipped with MLOFI-based sensitivity to order flow outperform agents that rely only on top-of-book metrics for anticipating the market impact of block orders. This provides an applied motivation for your project: the weighting scheme matters not just statistically, but also economically for execution and strategy design.

## 3. The PCA Approach to Level Aggregation

The most directly relevant prior work to your proposal is Cont, Cucuringu, and Zhang (2023, *Quantitative Finance*), originally circulated as "Price Impact of Order Flow Imbalance: Multi-level, Cross-sectional and Forecasting" (arXiv:2112.13213). The paper's primary contribution is a cross-impact analysis — studying how order flow imbalance in one stock affects the prices of other stocks — but as a methodological step toward that goal, it introduces PCA-integrated OFI: a data-driven aggregation that applies Principal Component Analysis to the vector of multi-level OFIs and retains only the first principal component. Empirically, this first component explains over 89% of total variance across levels, and the resulting integrated OFI outperforms both best-level OFI and multivariate multi-level regressions in out-of-sample tests. They also scale OFIs at each level by the average queue depth at that level before applying PCA, a normalisation that accounts for the fact that deeper levels typically have different volume profiles.

While the paper's central focus is cross-asset impact, its PCA aggregation methodology is the primary benchmark your project should position against, as it is the only existing method for reducing multi-level OFI to a single weighted signal. The PCA approach is principled but has limitations that your proposal can exploit. PCA is linear, unsupervised (it maximises variance, not predictive power), and produces weights that are not easily interpretable as "how much does Level *k* matter for price prediction." Your proposed schemes — inverse-level, exponential decay, volume-proportional, queue-proportional — are all more interpretable and economically motivated alternatives. The "learned weights" scheme in your proposal that directly optimises for predictive R² can be seen as a supervised counterpart to PCA's unsupervised dimensionality reduction.

## 4. Generalized and Stationarized OFI

Su et al. (2021) introduced Generalized OFI (GOFI) and its log-transformed variant (log-GOFI), which extend the standard OFI construction to accommodate price changes larger than a single tick. Using Chinese CSI 500 stocks, they showed that log-GOFI dramatically improves out-of-sample R² from 33–43% (standard OFI) to 84–86% across 30-second to 5-minute horizons. The log transformation addresses the heavy-tailed distributions of queue-size changes, improving stationarity and making linear regression more appropriate.

This work is relevant for two reasons. First, it suggests that the *definition* of OFI at each level matters alongside the weighting — your project may want to test whether the gains from optimal weighting interact with (or are subsumed by) gains from using log-transformed OFI. Second, it reinforces that performance varies substantially across stocks and time scales, supporting your proposed stratification by liquidity tier, time of day, and volatility regime.

## 5. Decomposed OFI and Event-Type Conditioning

Sitaru, Calinescu, and Cucuringu (2023) pushed OFI in a different direction by decomposing it by order book event type — separating the contributions of add orders, cancellations, and trades. Using market-by-order data for 100 stocks over three years, they found that this "Decomposed OFI" matches standard OFI for contemporaneous prediction but yields substantially better forward-looking forecasts (up to five times higher PnL per dollar traded). They also confirmed the multi-level finding: models using 10 levels achieve out-of-sample R² of around 87–89%, versus approximately 66% for single-level models.

For your project, this paper reinforces that the information content of order flow is richer than simple net flow. It also raises a natural question about whether optimal weighting schemes differ when applied to decomposed vs. aggregate OFI, though that extension may be beyond your core scope.

## 6. Deep Learning Approaches to LOB Prediction

Zhang, Zohren, and Roberts (2019) developed DeepLOB, a convolutional-LSTM architecture that predicts price movements directly from multi-level LOB data (typically 10 levels of bid/ask prices and volumes). The model achieves strong out-of-sample accuracy on the FI-2010 benchmark and London Stock Exchange data, and transfers well to unseen instruments. The sensitivity analysis in DeepLOB is instructive: it reveals which LOB features the network relies on most, and generally confirms that top-of-book levels are most informative, with diminishing but non-zero contribution from deeper levels.

Kolm, Turiel, and Westray (2023, *Mathematical Finance*) took a complementary approach. Rather than feeding raw LOB states into neural networks, they first compute stationary features — including OFI — and then train standard neural architectures (MLPs, LSTMs) on these derived inputs. They found that models trained on order flow features significantly outperform those trained on raw order book states, and they linked cross-sectional variation in forecast accuracy to stock-level microstructure characteristics, finding that "information-rich" stocks are more predictable.

These deep learning papers are relevant because they represent the alternative paradigm to your project. Where your proposal asks "what is the best *explicit* weighting of levels?", these papers effectively let the model learn implicit, nonlinear, time-varying weights. Your project's value lies in providing interpretable, economically grounded answers that deep learning cannot offer — answers to questions like "does exponential decay or volume-proportionality better capture where informed trading concentrates?"

## 7. Methodological Considerations

Several methodological issues raised in the literature bear directly on your experimental design.

**Out-of-sample evaluation.** Cont, Cucuringu, and Zhang (2023) noted that prior work on OFI often used in-sample R² or cross-validation that violated temporal ordering. They advocate expanding-window estimation that respects chronological order, which aligns with the approach in your proposal. The distinction matters: cross-validation can overstate performance for time-series data with autocorrelation structure.

**Forecast comparison.** The Diebold-Mariano test (Diebold and Mariano, 1995) is the standard tool for pairwise comparison of forecast accuracy and is appropriate for your horse-race evaluation. Diebold (2015) offered a useful caution: the DM test compares *forecasts*, not *models*, and pseudo-out-of-sample analysis is not a panacea for overfitting. Given that your learned-weights scheme directly optimises in-sample R², this distinction is especially important — the DM test applied to genuine out-of-sample forecasts is the appropriate comparison, not in-sample fit metrics.

**Multiple testing.** You correctly flag the multiple-testing problem: testing many weighting schemes on the same data inflates the probability of finding a spurious winner. White's (2000) Reality Check and Hansen's (2005) Superior Predictive Ability test are standard corrections in forecast comparison settings. The Model Confidence Set procedure (Hansen, Lunde, and Nason, 2011) could also be used to identify the set of schemes that are statistically indistinguishable from the best.

**Overfitting in learned weights.** Optimising weights to maximise R² on training data is susceptible to overfitting, particularly with 10 free parameters (one per level) and correlated OFI regressors. Regularisation or dimensionality reduction (as in the PCA approach of Cont, Cucuringu, and Zhang) are the standard defences. Elastic Net (Zou and Hastie, 2005) is well suited here: it combines L1 sparsity (identifying which levels matter) with L2 grouping (handling the structural correlation between adjacent book levels), whereas pure LASSO — as used by Cont, Cucuringu, and Zhang — can behave erratically under multicollinearity, arbitrarily selecting one level from a correlated group. The proposal should report Elastic Net as the primary method with LASSO and Ridge as robustness checks, and compare the stability of estimated weights across rolling windows.

## 8. Gaps Your Project Addresses

The literature establishes several findings that motivate your project but leaves the central question unanswered:

The information content of deeper LOB levels for price prediction is well documented (Xu et al. 2019; Cont et al. 2023; Sitaru et al. 2023), but no systematic comparison of explicit weighting schemes exists. The PCA-based integrated OFI of Cont et al. (2023) is data-driven but linear and unsupervised. Deep learning methods (Zhang et al. 2019; Kolm et al. 2023) learn weights implicitly but sacrifice interpretability. No prior work examines how the optimal weighting varies across liquidity regimes, times of day, or volatility conditions — exactly the stratified analysis your proposal centres on.

Your proposal's distinctive contribution is therefore the systematic horse race of economically motivated weighting schemes, evaluated out-of-sample with proper statistical testing, and stratified by market conditions. The project will use LOBSTER (Limit Order Book System — The Efficient Reconstructor) data from Nasdaq, which provides event-level LOB reconstructions at multiple price levels along with matched message files recording every order book event — well suited for computing OFI, decomposing order flow by event type, and constructing the volume- and queue-based weights the proposal requires. The agentic component — using an LLM to reason about patterns and propose refined or conditional schemes — adds a novel methodological layer that connects to the growing interest in AI-assisted scientific hypothesis generation.

---

## References

- Bouchaud, J.-P., Farmer, J.D., & Lillo, F. (2009). How markets slowly digest changes in supply and demand. *Handbook of Financial Markets: Dynamics and Evolution*, Elsevier.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88.
- Cont, R., Cucuringu, M., & Zhang, C. (2023). Cross-impact of order flow imbalance in equity markets. *Quantitative Finance*, 23(10), 1373–1393.
- Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Diebold, F.X. (2015). Comparing predictive accuracy, twenty years later: A personal perspective on the use and abuse of Diebold–Mariano tests. *Journal of Business & Economic Statistics*, 33(1), 1.
- Hansen, P.R., Lunde, A., & Nason, J.M. (2011). The Model Confidence Set. *Econometrica*, 79(2), 453–497.
- Hasbrouck, J. (1991). Measuring the information content of stock trades. *Journal of Finance*, 46(1), 179–207.
- Kolm, P.N., Turiel, J., & Westray, N. (2023). Deep order flow imbalance: Extracting alpha at multiple horizons from the limit order book. *Mathematical Finance*, 33(4), 1044–1081.
- Kyle, A.S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.
- Sitaru, B., Calinescu, A., & Cucuringu, M. (2023). Order flow decomposition for price impact analysis in equity limit order books. *ICAIF '23: 4th ACM International Conference on AI in Finance*.
- Su, Z., et al. (2021). The price impact of generalized order flow imbalance. arXiv:2112.02947.
- White, H. (2000). A reality check for data snooping. *Econometrica*, 68(5), 1097–1126.
- Xu, K., Gould, M.D., & Howison, S.D. (2019). Multi-level order-flow imbalance in a limit order book. *Market Microstructure and Liquidity*, 4(03n04).
- Zou, H. & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B*, 67(2), 301–320.
- Zhang, Z. & Cliff, D. (2020). Market impact in trader-agents: Adding multi-level order-flow imbalance-sensitivity to automated trading systems. arXiv:2012.12555.
- Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.
