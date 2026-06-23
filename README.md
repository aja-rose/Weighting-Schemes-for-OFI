# OFI Weighting Schemes

Active implementation for top-10-depth decomposed order-flow imbalance experiments.

## Active Layout

- `src/`: current Python package and v4 pipeline code.
- `tests/`: active test suite.
- `LOBSTER_Data/`: production message-only LOBSTER archives (gitignored; supplied locally).
- `results/v4/`: current v4 experiment outputs (headline run).
- `results/v4_hoffman2/`: v4 outputs from the Hoffman2 cluster runs.
- `results/alphamark/`: standalone 1-day markout / alpha-markout PnL outputs.
- `results/reconstruction_sanity/`: reconstruction sanity diagnostics.
- `results/reconstructed_cache/`, `results/v4/cache/`: generated `RawDay` and model
  caches (gitignored — created on first run).
- `paper.tex` / `paper.pdf`: the manuscript; the `.docx` is the earlier write-up.
- `audits/`: adversarial and claim-provenance audit reports.
- `docs/current/`: current planning and integration notes.
- `hoffman2_*.sh`: Hoffman2 cluster run, transfer, and merge scripts.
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

Run the v4 experiment over the full universe (`universe.csv`, 14 names) with the
genuine LLM agentic searcher:

```bash
export ANTHROPIC_API_KEY=...   # required only for --agent-mode llm
python3 -m src.v4.experiment --universe universe.csv --agent-mode llm
```

`--agent-mode heuristic` (the default) runs the deterministic candidate proposer
and needs no API key; `--agent-mode llm --agent-dry-run` exercises the agent code
path offline with fixed proposals.

Useful flags: `--buckets 1d 5min 30min` restricts which horizons run (default: all),
`--skip-contemp` drops the non-tradeable contemporaneous targets, and
`--bootstrap-reps N` sets the number of bootstrap replications (default 200).

From Python:

```python
from src.v4.experiment import V4Config, run_experiment

# Full universe is normally loaded from universe.csv via the CLI; this is the
# explicit-config form. The headline run uses the 14-name universe.csv panel.
import csv
with open("universe.csv") as fh:
    tickers = [row["ticker"] for row in csv.DictReader(fh)]
config = V4Config(
    data_dirs={ticker: "LOBSTER_Data" for ticker in tickers},
    agent_mode="llm",  # or "heuristic"
)
run_experiment(config)
```

## Archive Policy

Archived files were moved rather than deleted. `archive/sample_data/LOBSTER_Sample`
contains the prior sample dataset, and `archive/legacy_v2/v2` contains the old
v2 code and tests.
