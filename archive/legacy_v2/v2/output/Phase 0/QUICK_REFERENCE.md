# Phase 0 Quick Reference Guide

Quick copy-paste examples for using the data loader in Phase 1+ development.

## Import and Load Data

```python
from Phase_0.data_loader import load_lobster_day, compute_summary_statistics, validate_ofi_signal
import pandas as pd

# Load a single day
message_file = "path/to/PSA_2016-01-28_message_10.csv"
orderbook_file = "path/to/PSA_2016-01-28_orderbook_10.csv"

df = load_lobster_day(message_file, orderbook_file, n_levels=10)
```

## Inspect the DataFrame

```python
# Check shape
print(df.shape)  # (n_events, 18)

# View columns
print(df.columns)
# ['timestamp', 'mid_price', 'best_bid', 'best_ask', 'spread', 
#  'OFI_1', 'OFI_2', ..., 'OFI_10', 'return_1', 'return_5', 'return_10']

# View a few rows
print(df.head())

# Data types
print(df.dtypes)
```

## Compute OFI-based Signal

```python
# Create a weighted OFI signal using a weight vector
weights = np.array([0.2, 0.15, 0.12, 0.1, 0.08, 0.08, 0.07, 0.07, 0.06, 0.07])  # Example

# Aggregate OFI across levels
ofi_cols = [f'OFI_{k}' for k in range(1, 11)]
weighted_ofi = df[ofi_cols].values @ weights

# Or as a Series
df['weighted_OFI'] = df[ofi_cols].values @ weights
```

## Evaluate Performance (Univariate Regression)

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# Prepare data
ofi_cols = [f'OFI_{k}' for k in range(1, 11)]
X = df[ofi_cols].dropna().values
y = df.loc[X.index, 'return_1'].values

# Fit OLS
model = LinearRegression()
model.fit(X, y)

# Get R²
r2 = model.score(X, y)
print(f"R² = {r2:.6f}")
```

## Check Data Validity

```python
# Summary statistics
stats = compute_summary_statistics(df, n_levels=10)
for key, value in stats.items():
    if key != 'ofi_return_correlations':
        print(f"{key}: {value}")

# Validation
validation = validate_ofi_signal(df, n_levels=10)
print("Passed:")
for check in validation['checks_passed']:
    print(f"  ✓ {check}")
```

## Handle Missing Data

```python
# Drop rows with NaN mid-prices (invalid quotes)
df_valid = df[df['mid_price'].notna()].copy()

# Or work around it in computations
ofi_cols = [f'OFI_{k}' for k in range(1, 11)]
valid_idx = df['mid_price'].notna()
X = df.loc[valid_idx, ofi_cols].values
y = df.loc[valid_idx, 'return_1'].values
```

## Load Multiple Days

```python
from pathlib import Path

data_dir = Path("/Users/ajarose/OFI weighting schemes/LOBSTER_Sample/_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10")

# Get all unique dates
import re
csv_files = list(data_dir.glob("*.csv"))
dates = set()
for f in csv_files:
    match = re.search(r'PSA_(\d{4}-\d{2}-\d{2})', f.name)
    if match:
        dates.add(match.group(1))

# Load each day
all_data = {}
for date in sorted(dates)[:10]:  # First 10 days
    msg_file = data_dir / f"PSA_{date}_24900000_57900000_message_10.csv"
    book_file = data_dir / f"PSA_{date}_24900000_57900000_orderbook_10.csv"
    
    try:
        df_day = load_lobster_day(str(msg_file), str(book_file))
        all_data[date] = df_day
        print(f"✓ {date}: {len(df_day)} events")
    except Exception as e:
        print(f"✗ {date}: {e}")

# Concatenate
df_full = pd.concat(all_data.values(), keys=all_data.keys(), names=['date', 'event'])
```

## Extract Features for Phase 2

```python
# Time-series features that might be useful for weighting schemes

# 1. Queue depth at each level (for queue-proportional weighting)
# You'll need to extract this from the orderbook when building schemes

# 2. Volume arrival at each level (for volume-proportional weighting)
# You'll need to track this from message events

# 3. OFI lagged features
for lag in [1, 5, 10]:
    for level in range(1, 11):
        col = f'OFI_{level}'
        df[f'{col}_lag{lag}'] = df[col].shift(lag)

# 4. OFI rolling statistics
for window in [5, 10, 20]:
    for level in range(1, 11):
        col = f'OFI_{level}'
        df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window).mean()
        df[f'{col}_rolling_std_{window}'] = df[col].rolling(window).std()
```

## Aggregate Across Stocks

```python
# If you want to combine results across multiple stocks
results = []

stock_list = ['AAPL', 'SPY', 'GE', 'WMT', 'PSA']
for stock in stock_list:
    # Load data for this stock
    # Compute some statistic
    # Append to results
    
results_df = pd.DataFrame(results)
```

## DataFrame Quick Stats

```python
# Correlation between OFI levels
ofi_cols = [f'OFI_{k}' for k in range(1, 11)]
ofi_corr = df[ofi_cols].corr()
print(ofi_corr)

# Correlation with returns
for h in [1, 5, 10]:
    ret_col = f'return_{h}'
    corr_with_ret = df[ofi_cols + [ret_col]].corr()[ret_col][:-1]
    print(f"\nCorrelation with {h}-min return:")
    print(corr_with_ret)

# Distribution of OFI at each level
ofi_summary = df[ofi_cols].describe()
print(ofi_summary)
```

## Numpy/Pandas Cheat Sheet (OFI Context)

```python
import numpy as np
import pandas as pd

# Extract OFI as numpy array
ofi_array = df[[f'OFI_{k}' for k in range(1, 11)]].values  # shape: (n_events, 10)

# Normalize OFI (for preprocessing)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
ofi_normalized = scaler.fit_transform(ofi_array)

# Compute covariance between OFI levels
ofi_cov = np.cov(ofi_array.T)  # shape: (10, 10)

# PCA decomposition
from sklearn.decomposition import PCA
pca = PCA(n_components=3)
ofi_pca = pca.fit_transform(ofi_array)
print(f"Explained variance: {pca.explained_variance_ratio_}")

# Compute correlations manually
ofi_corr = np.corrcoef(ofi_array.T)

# Normalize to sum to 1 (for weight vectors)
w = np.array([1, 2, 3, 2, 1, 1, 1, 1, 1, 1], dtype=float)
w_normalized = w / w.sum()  # Now sums to 1
```

---

For more details, see:
- `data_loader.py` — full module documentation
- `README.md` — setup and troubleshooting
- `PHASE_0_SUMMARY.md` — findings and validation results
