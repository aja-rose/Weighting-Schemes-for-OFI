"""
LOBSTER Data Loader for OFI Weighting Schemes Project

This module loads and processes LOBSTER limit order book data,
computing Order Flow Imbalance (OFI) vectors and mid-price returns.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


def load_lobster_day(
    message_file: str,
    orderbook_file: str,
    n_levels: int = 10
) -> pd.DataFrame:
    """
    Load a single day of LOBSTER data and compute OFI vectors and returns.

    Parameters
    ----------
    message_file : str
        Path to the message CSV file (e.g., PSA_2016-01-28_message_10.csv)
    orderbook_file : str
        Path to the orderbook CSV file (e.g., PSA_2016-01-28_orderbook_10.csv)
    n_levels : int
        Number of order book levels (default 10)

    Returns
    -------
    pd.DataFrame
        Columns: [timestamp, OFI_1, OFI_2, ..., OFI_10, mid_price,
                  bid_ask_spread, best_bid, best_ask]
        Index: event counter (0 to n_events-1)

    Notes
    -----
    - Prices in LOBSTER are encoded as price * 10,000 (divide by 10,000 for actual dollars)
    - OFI_k = BidSize_k - AskSize_k (positive = more buy pressure)
    - Mid-price = (BestBid + BestAsk) / 2
    """
    # Load files
    msg = pd.read_csv(message_file, header=None)
    book = pd.read_csv(orderbook_file, header=None)

    if len(msg) != len(book):
        raise ValueError(f"Message and orderbook files have different lengths: {len(msg)} vs {len(book)}")

    # Extract columns
    # Message file: Time, EventType, OrderID, Size, Price, Direction, null
    timestamps = msg[0].values  # seconds after midnight

    # Orderbook file: Ask1, AskSize1, Bid1, BidSize1, Ask2, AskSize2, Bid2, BidSize2, ...
    # Extract ask/bid prices and sizes at each level
    ask_prices = np.zeros((len(book), n_levels))
    ask_sizes = np.zeros((len(book), n_levels))
    bid_prices = np.zeros((len(book), n_levels))
    bid_sizes = np.zeros((len(book), n_levels))

    for level in range(n_levels):
        # Orderbook columns: Ask_Price, Ask_Size, Bid_Price, Bid_Size (for each level)
        ask_price_col = level * 4 + 0
        ask_size_col = level * 4 + 1
        bid_price_col = level * 4 + 2
        bid_size_col = level * 4 + 3

        ask_prices[:, level] = book[ask_price_col].values
        ask_sizes[:, level] = book[ask_size_col].values
        bid_prices[:, level] = book[bid_price_col].values
        bid_sizes[:, level] = book[bid_size_col].values

    # Compute OFI for each level: OFI_k = BidSize_k - AskSize_k
    ofi = bid_sizes - ask_sizes

    # Compute mid-price from best bid/ask (level 1)
    # Note: prices are encoded * 10,000, so divide to get actual dollars
    # Filter out dummy values (9999999999 for ask, -9999999999 for bid)
    best_bid_raw = bid_prices[:, 0]
    best_ask_raw = ask_prices[:, 0]

    # Only compute mid-price when both bid and ask are valid (not dummy values)
    valid_mask = (best_bid_raw > 0) & (best_ask_raw < 9999999999) & (best_ask_raw > 0)

    best_bid = np.where(valid_mask, best_bid_raw / 10000.0, np.nan)
    best_ask = np.where(valid_mask, best_ask_raw / 10000.0, np.nan)
    mid_price = np.where(valid_mask, (best_bid + best_ask) / 2.0, np.nan)

    # Compute bid-ask spread (in ticks, where 1 tick = unit in price*10000 space)
    spread = np.where(valid_mask, best_ask_raw - best_bid_raw, np.nan)

    # Construct DataFrame
    data = {
        'timestamp': timestamps,
        'mid_price': mid_price,
        'best_bid': best_bid,
        'best_ask': best_ask,
        'spread': spread,  # in terms of the price * 10000 units
    }

    # Add OFI columns for each level
    for level in range(n_levels):
        data[f'OFI_{level + 1}'] = ofi[:, level]

    # Add raw bid/ask sizes for each level (needed by queue-proportional and PCA schemes)
    for level in range(n_levels):
        data[f'bid_size_{level + 1}'] = bid_sizes[:, level]
        data[f'ask_size_{level + 1}'] = ask_sizes[:, level]

    df = pd.DataFrame(data)

    # Compute mid-price returns at different horizons (only on valid mid-prices)
    for horizon in [1, 5, 10]:
        # Only compute returns where we have valid mid-prices
        valid_returns = (
            df['mid_price'].shift(-horizon) - df['mid_price']
        ) / df['mid_price'] * 100  # in (%) ie retuen_1 = 0.01 means midprice moved 0.01% note 0.01bps
        # Set returns to NaN where mid-price is invalid
        df[f'return_{horizon}'] = np.where(df['mid_price'].isna(), np.nan, valid_returns)

    return df


def compute_summary_statistics(df: pd.DataFrame, n_levels: int = 10) -> dict:
    """
    Compute summary statistics for OFI and returns.

    Parameters
    ----------
    df : pd.DataFrame
        Output from load_lobster_day()
    n_levels : int
        Number of levels

    Returns
    -------
    dict
        Summary statistics
    """
    # Count valid (non-NaN) mid-prices
    valid_count = df['mid_price'].notna().sum()

    stats = {
        'n_events': len(df),
        'n_valid_quotes': valid_count,
        'n_invalid_quotes': len(df) - valid_count,
        'time_range': f"{df['timestamp'].min():.2f} - {df['timestamp'].max():.2f} seconds",
        'mid_price_mean': df['mid_price'].mean(),
        'mid_price_std': df['mid_price'].std(),
        'spread_mean': df['spread'].mean() / 10000.0,  # convert to dollars
        'spread_std': df['spread'].std() / 10000.0 if df['spread'].std() > 0 else 0,
    }

    # OFI statistics
    for level in range(n_levels):
        col = f'OFI_{level + 1}'
        stats[f'OFI_{level + 1}_mean'] = df[col].mean()
        stats[f'OFI_{level + 1}_std'] = df[col].std()

    # Return statistics
    for horizon in [1, 5, 10]:
        col = f'return_{horizon}'
        stats[f'return_{horizon}_mean'] = df[col].mean()
        stats[f'return_{horizon}_std'] = df[col].std()

    # OFI correlation with returns (spot-check)
    correlations = {}
    for level in range(n_levels):
        ofi_col = f'OFI_{level + 1}'
        ret_col = f'return_1'
        corr = df[ofi_col].corr(df[ret_col])
        correlations[f'OFI_{level + 1}_vs_return_1'] = corr
    stats['ofi_return_correlations'] = correlations

    return stats


def validate_ofi_signal(df: pd.DataFrame, n_levels: int = 10) -> dict:
    """
    Validate the OFI signal by checking for expected patterns:
    - OFI should correlate positively with future returns
    - OFI should show reasonable variance across levels

    Parameters
    ----------
    df : pd.DataFrame
        Output from load_lobster_day()
    n_levels : int
        Number of levels

    Returns
    -------
    dict
        Validation results
    """
    results = {
        'checks_passed': [],
        'checks_failed': [],
        'ofi_return_correlations': {},
    }

    # Check 1 & 2: OFI-return correlations across all horizons
    for horizon in [1, 5, 10]:
        ret_col = f'return_{horizon}'
        corrs = []
        for level in range(n_levels):
            corr = df[[f'OFI_{level + 1}', ret_col]].dropna().corr().iloc[0, 1]
            corrs.append(corr)
        results['ofi_return_correlations'][f'horizon_{horizon}'] = corrs

        level1_corr = corrs[0]
        if level1_corr > 0:
            results['checks_passed'].append(
                f"Level 1 OFI positively correlated with {horizon}-event returns ({level1_corr:.4f})"
            )
        else:
            results['checks_failed'].append(
                f"Level 1 OFI correlation negative at {horizon}-event horizon ({level1_corr:.4f}) - potential data issue"
            )

        if level1_corr > 0 and level1_corr >= np.percentile(corrs, 50):
            results['checks_passed'].append(
                f"Level 1 OFI has strong/high correlation at {horizon}-event horizon ({level1_corr:.4f})"
            )
        elif level1_corr > 0:
            results['checks_passed'].append(
                f"Level 1 OFI is positive at {horizon}-event horizon ({level1_corr:.4f}) but not strongest"
            )
        else:
            results['checks_failed'].append(
                f"Level 1 OFI correlation weak or negative at {horizon}-event horizon ({level1_corr:.4f})"
            )

    # Check 3: OFI should show decreasing variance with depth (in general)
    ofi_stds = [df[f'OFI_{level + 1}'].std() for level in range(n_levels)]
    level1_std = ofi_stds[0]
    level10_std = ofi_stds[9]
    if level1_std > level10_std:
        results['checks_passed'].append(
            f"Level 1 OFI has higher volatility ({level1_std:.2f}) than Level 10 ({level10_std:.2f})"
        )
    else:
        results['checks_failed'].append(
            f"Level 1 OFI volatility ({level1_std:.2f}) not higher than Level 10 ({level10_std:.2f})"
        )

    return results


if __name__ == "__main__":
    # Example usage
    sample_dir = Path("/Users/ajarose/OFI weighting schemes/LOBSTER_Sample/_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10")

    # Load a sample day
    message_file = sample_dir / "PSA_2016-01-28_24900000_57900000_message_10.csv"
    orderbook_file = sample_dir / "PSA_2016-01-28_24900000_57900000_orderbook_10.csv"

    if message_file.exists() and orderbook_file.exists():
        print("Loading sample day: PSA 2016-01-28")
        df = load_lobster_day(str(message_file), str(orderbook_file))
        print(f"\nLoaded {len(df)} events")
        print("\nFirst 5 rows:")
        print(df.head())
        print("\nDataFrame shape:", df.shape)
        print("\nColumns:", df.columns.tolist())

        # Compute statistics
        stats = compute_summary_statistics(df)
        print("\n=== Summary Statistics ===")
        for key, value in stats.items():
            if key != 'ofi_return_correlations':
                print(f"{key}: {value}")

        # Validate
        validation = validate_ofi_signal(df)
        print("\n=== Validation Checks ===")
        print("Passed:")
        for check in validation['checks_passed']:
            print(f"  ✓ {check}")
        print("Failed:")
        for check in validation['checks_failed']:
            print(f"  ✗ {check}")

        print("\n=== OFI-Return Correlations by Horizon ===")
        corr_by_horizon = validation['ofi_return_correlations']
        header = "Level  " + "  ".join(f"h={h:>2}" for h in [1, 5, 10])
        print(header)
        for level in range(10):
            row = f"  {level+1:>2}   " + "  ".join(
                f"{corr_by_horizon[f'horizon_{h}'][level]:>6.4f}" for h in [1, 5, 10]
            )
            print(row)
    else:
        print(f"Sample files not found at {sample_dir}")
        print("Please extract the LOBSTER_Sample data first.")
