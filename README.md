# OFI Weighting Schemes

Active implementation for top-10-depth decomposed order-flow imbalance experiments.

## Active Layout

- `src/`: current Python package and v4 pipeline code.
- `tests/`: active test suite.
- `LOBSTER_Data/`: production message-only LOBSTER archives.
- `results/v4/`: current v4 experiment outputs.
- `results/reconstructed_cache/`: cached reconstructed `RawDay` arrays.
- `results/reconstruction_sanity/`: reconstruction sanity diagnostics.
- `docs/current/`: current planning and integration notes.
- `archive/`: legacy versions, sample data, presentation files, and old outputs.

## Current Data Path

The active pipeline uses `LOBSTER_Data`, which contains archives in:

```text
LOBSTER_Data/data/lobster/YYYY/YYYYMMDD/TICKER.7z
```

These archives are message-only. The loader reconstructs top-10 Level 2 book
snapshots with `lobster-reconstructor`, then passes normal `RawDay` objects into
the existing decomposition, bucketing, and v4 modeling code.

The active v4 experiment uses a strict shared calendar split across the ticker
universe. Split labels are assigned by `target_date` with 60/20/20
train/validation/test proportions, so pooled train, validation, and locked test
sets do not overlap in label-realization time.

## Common Commands

Run tests:

```bash
python3 -m pytest
```

Run the v4 experiment from Python:

```python
from src.v4.experiment import V4Config, run_experiment

tickers = ["LGIH", "ICFI"]
config = V4Config(data_dirs={ticker: "LOBSTER_Data" for ticker in tickers})
run_experiment(config)
```

## Archive Policy

Archived files were moved rather than deleted. `archive/sample_data/LOBSTER_Sample`
contains the prior sample dataset, and `archive/legacy_v2/v2` contains the old
v2 code and tests.
