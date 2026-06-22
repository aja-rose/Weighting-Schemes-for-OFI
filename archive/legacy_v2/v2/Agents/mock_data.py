"""
Synthetic LOB snapshot generator for OFI weighting research.

Generates 10-level limit order book data with embedded predictive signal
so that evaluation can detect non-zero R² for well-chosen weighting schemes.
Swap this module for real LOBSTER data later — the interface is:
  generate_mock_data() -> dict with keys: lob_snapshots, ofi, forward_returns, metadata
"""

import numpy as np
from typing import Optional


def generate_lob_snapshots(
    n_steps: int = 100,
    n_levels: int = 10,
    seed: Optional[int] = 42,
) -> dict:
    """
    Generate synthetic LOB snapshots.

    Returns dict with:
      bid_volumes: (n_steps, n_levels) — bid queue sizes per level
      ask_volumes: (n_steps, n_levels) — ask queue sizes per level
      bid_prices:  (n_steps, n_levels) — bid prices (descending from mid)
      ask_prices:  (n_steps, n_levels) — ask prices (ascending from mid)
      mid_price:   (n_steps,) — midpoint price series
    """
    rng = np.random.default_rng(seed)

    mid_price = 100.0 + np.cumsum(rng.normal(0, 0.02, n_steps))
    tick = 0.01

    bid_prices = np.zeros((n_steps, n_levels))
    ask_prices = np.zeros((n_steps, n_levels))
    for t in range(n_steps):
        for k in range(n_levels):
            bid_prices[t, k] = mid_price[t] - (k + 1) * tick
            ask_prices[t, k] = mid_price[t] + (k + 1) * tick

    # Volume decays with depth; level 1 is thinnest, deeper levels thicker
    base_bid = rng.exponential(scale=500, size=(n_steps, n_levels))
    base_ask = rng.exponential(scale=500, size=(n_steps, n_levels))
    depth_scale = np.array([1.0 + 0.5 * k for k in range(n_levels)])
    bid_volumes = (base_bid * depth_scale).astype(int).clip(min=10)
    ask_volumes = (base_ask * depth_scale).astype(int).clip(min=10)

    return {
        "bid_volumes": bid_volumes,
        "ask_volumes": ask_volumes,
        "bid_prices": bid_prices,
        "ask_prices": ask_prices,
        "mid_price": mid_price,
    }


def compute_ofi(bid_volumes: np.ndarray, ask_volumes: np.ndarray) -> np.ndarray:
    """
    OFI_k = (bid_vol_k - ask_vol_k) / (bid_vol_k + ask_vol_k)
    Returns (n_steps, n_levels) array in [-1, 1].
    """
    total = bid_volumes + ask_volumes
    total = np.where(total == 0, 1, total)
    return (bid_volumes - ask_volumes) / total


def generate_forward_returns(
    ofi: np.ndarray,
    mid_price: np.ndarray,
    horizons: list[int] = [1, 5, 10],
    signal_strength: float = 0.15,
    seed: Optional[int] = 43,
) -> dict[str, np.ndarray]:
    """
    Synthetic forward returns with embedded OFI signal.

    The true DGP: r_{t+h} = signal_strength * (0.5*OFI_1 + 0.3*OFI_2 + 0.1*OFI_3 + ...) + noise
    This means level-1 OFI has the most predictive power — a well-chosen
    weighting scheme should recover this.
    """
    rng = np.random.default_rng(seed)
    n_steps, n_levels = ofi.shape

    # True weights decay steeply — level 1 matters most
    true_weights = np.exp(-0.5 * np.arange(n_levels))
    true_weights /= true_weights.sum()

    true_signal = ofi @ true_weights  # (n_steps,)

    returns = {}
    for h in horizons:
        noise = rng.normal(0, 0.01, n_steps)
        # Forward return at t (r_{t→t+h}) is predicted by OFI at time t
        r = np.full(n_steps, np.nan)
        r[: n_steps - h] = signal_strength * true_signal[: n_steps - h] + noise[: n_steps - h]
        returns[f"r_{h}"] = r

    return returns


def generate_metadata(n_steps: int, seed: Optional[int] = 44) -> dict:
    """
    Generate stratification metadata for each time step:
      liquidity_quartile: 1-4 (1=most liquid)
      time_of_day: 'open', 'midday', 'close'
      volatility_regime: 'low', 'medium', 'high'
    """
    rng = np.random.default_rng(seed)

    liquidity = rng.choice([1, 2, 3, 4], size=n_steps)

    thirds = n_steps // 3
    time_of_day = (
        ["open"] * thirds
        + ["midday"] * thirds
        + ["close"] * (n_steps - 2 * thirds)
    )

    volatility = rng.choice(["low", "medium", "high"], size=n_steps, p=[0.4, 0.35, 0.25])

    return {
        "liquidity_quartile": liquidity,
        "time_of_day": np.array(time_of_day),
        "volatility_regime": volatility,
    }


def generate_mock_data(
    n_steps: int = 100,
    n_levels: int = 10,
    horizons: list[int] = [1, 5, 10],
    seed: int = 42,
) -> dict:
    """
    Top-level entry point. Returns everything needed for the pipeline.
    Replace this function body with LOBSTER data loading later.
    """
    lob = generate_lob_snapshots(n_steps, n_levels, seed)
    ofi = compute_ofi(lob["bid_volumes"], lob["ask_volumes"])
    fwd_returns = generate_forward_returns(ofi, lob["mid_price"], horizons, seed=seed + 1)
    metadata = generate_metadata(n_steps, seed=seed + 2)

    return {
        "lob": lob,
        "ofi": ofi,
        "forward_returns": fwd_returns,
        "metadata": metadata,
        "n_steps": n_steps,
        "n_levels": n_levels,
        "horizons": horizons,
    }


if __name__ == "__main__":
    data = generate_mock_data()
    print(f"OFI shape: {data['ofi'].shape}")
    print(f"Forward return keys: {list(data['forward_returns'].keys())}")
    print(f"Sample OFI[0]: {data['ofi'][0].round(3)}")
    print(f"Liquidity quartiles: {np.unique(data['metadata']['liquidity_quartile'])}")
