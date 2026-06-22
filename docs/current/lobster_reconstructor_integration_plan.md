# LOBSTER Reconstructor Integration Plan

This document is a handoff plan for integrating `lobster-reconstructor` into the OFI weighting-schemes project. It is written for a Codex CLI implementation pass. Do not treat it as a request to rewrite the downstream modeling code. The goal is to add a reconstruction adapter upstream of the existing `RawDay -> DecomposedDay -> BucketedDay -> StandardizedFeatures` pipeline.

## Current Situation

The production data under `LOBSTER_Data` contains archives like:

```text
LOBSTER_Data/data/lobster/YYYY/YYYYMMDD/TICKER.7z
```

Sampled archives contain only:

```text
TICKER_YYYY-MM-DD_24900000_57900000_message_0.csv
```

They do not contain official LOBSTER `orderbook_10.csv` files. The previous `LOBSTER_Sample` directory was used for presentation work and contains message/orderbook pairs, but the real going-forward dataset is `LOBSTER_Data`.

The project currently assumes LOBSTER-style message + orderbook pairs:

- `src/data/loader.py` loads message and orderbook CSVs into `RawDay`.
- `src/data/decompose.py` computes 10-level event-level decomposed OFI.
- `src/data/bucket.py` aggregates event OFI into fixed time buckets.
- `src/data/standardize.py`, `src/run_pipeline.py`, `src/v4/data.py`, and `src/multi/runner.py` consume the bucketed output.

The package should fill the missing orderbook-state role for `LOBSTER_Data`, not replace the research logic.

## Terminology

Use these terms consistently:

- "Top 10 levels" or "10 levels deep": the first ten occupied price levels on each side of the visible book.
- "Level 1 data": best bid/ask only.
- "Level 2 data": aggregated size by visible price level.
- "Level 3 data": individual orders/order IDs/queue detail.

Desired output for this project:

```text
Top-10-depth Level 2 snapshots reconstructed from message/Level-3 event data.
```

The package's "L3" naming means it reconstructs individual order state, not that it is capped at three price levels.

## Package Capabilities And Limits

Use:

```python
from lobster_reconstructor import LobsterSim, Orderbook
```

Avoid the source-tree style imports shown in some examples:

```python
from orderbook import Orderbook
from lobster_sim import LobsterSim
```

Relevant package behavior:

- `Orderbook(nlevels=10, ticker=..., tick_size=..., price_scaling=0.0001, use_matching_engine=False)` can maintain visible order state and export top `nlevels`.
- `Orderbook.convert_orderbook_to_L2_dataframe()` collapses current L3 state to aggregated L2 price/size rows.
- `LobsterSim(orderbook, msg_book_file_path=...)` replays the message file.
- Built-in `cum_OFI` components (`Lb`, `La`, `Mb`, `Ma`, `Db`, `Da`) appear to update only for best bid/ask events. Do not use them as the final 10-level research signal.
- Hidden executions can be processed/recorded, but hidden resting liquidity cannot be reconstructed because it is not visible.

## Recommended Architecture

Add a reconstruction adapter that emits the existing `RawDay` structure from message-only data.

### New Module

Create:

```text
src/data/reconstruct.py
```

Responsibilities:

1. Read a `message_0.csv` file.
2. Replay messages through `lobster_reconstructor`.
3. After each message, export the visible top-10 L2 book state.
4. Return arrays compatible with `RawDay`:
   - `timestamps`
   - `event_types`
   - `order_ids`
   - `sizes`
   - `prices`
   - `directions`
   - `ask_prices` shape `(n_events, 10)`
   - `ask_sizes` shape `(n_events, 10)`
   - `bid_prices` shape `(n_events, 10)`
   - `bid_sizes` shape `(n_events, 10)`
5. Preserve integer LOBSTER price units. Existing code divides prices by `10_000`, so reconstructed prices should remain in raw integer units.

Primary function:

```python
def reconstruct_raw_day_from_message(
    msg_path: str,
    ticker: str,
    date_str: str,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
    price_scaling: float = 0.0001,
    include_hidden_trade_ofi: bool = True,
) -> RawDay:
    ...
```

Do not compute research OFI in this function. Its job is to reconstruct visible book snapshots and return `RawDay`.

### Loader Changes

Modify:

```text
src/data/loader.py
```

Add discovery/loading for message-only 7z archives:

```python
def discover_message0_days_7z(data_dir: str, ticker: str | None = None) -> list[tuple[str, str, str]]:
    """Return sorted (ticker, date_str, archive_path) for archives containing message_0."""
```

```python
def load_reconstructed_lobster_day_7z(
    archive_path: str,
    ticker: str,
    date_str: str,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
) -> RawDay:
    """Extract message_0 to a temp path, reconstruct top-N book, return RawDay."""
```

Keep existing `load_lobster_day_7z()` for archives that already contain official message/orderbook pairs.

Add a wrapper:

```python
def load_lobster_or_reconstructed_day_7z(...):
    """Prefer official orderbook if present; otherwise reconstruct from message_0."""
```

This wrapper allows `src/multi/runner.py` and future pipeline calls to use one loader without caring which data layout is present.

### Pipeline Changes

Modify:

```text
src/multi/runner.py
src/run_pipeline.py
src/v4/data.py
src/multi/universe.py
```

Use the new wrapper when operating on `LOBSTER_Data`.

Minimal policy:

- If archive contains `*_orderbook_*.csv`, load official book with existing loader.
- Else if archive contains `*_message_0.csv`, reconstruct with package.
- Else skip day with a warning.

Keep downstream calls unchanged:

```python
raw = load_lobster_or_reconstructed_day_7z(...)
decomposed = decompose_day(raw)
bucketed = bucket_all_days(decomposed, bucket_size)
```

### Existing Decomposition Logic

Keep `src/data/decompose.py` mostly unchanged.

Current logic:

- Builds three OFI arrays: `trade_ofi`, `cancel_ofi`, `submit_ofi`.
- Each array is event-by-level: `(n_events, n_levels)`.
- Sign convention:
  - bid-side submit: positive
  - ask-side submit: negative
  - bid-side cancel/delete: negative
  - ask-side cancel/delete: positive
  - sell execution hitting bid: negative
  - buy execution hitting ask: positive
- Level mapping:
  - submissions use the post-event book row
  - cancels/trades use the pre-event book row

Because the reconstructed loader returns the same `RawDay` shape as the old loader, the decomposition code should continue to work.

### V4 Calendar Split Policy

The original v4 implementation assigned train, validation, and test labels
independently within each ticker by row count. That was acceptable for the
small aligned sample, but the production `LOBSTER_Data` universe has 14 tickers
with uneven calendar coverage. Per-ticker row-count splits can make pooled v4
training, validation, and test sets overlap in calendar time across tickers.

Production v4 should therefore use a strict shared calendar split:

- Compute shared cutoffs from sorted unique `target_date` values across the
  full ticker universe.
- Keep the current 60/20/20 proportions, but apply them to the shared calendar.
- Assign rows by `target_date`, not feature date, so training labels are never
  realized inside validation or test calendar periods.
- Fit standardization mean/std using only rows assigned to the training
  calendar segment.
- Treat existing v4 feature caches without this split policy as stale and
  rebuild them before interpreting results.

## Hidden Orders Policy

Important limitation:

Hidden resting liquidity cannot be reconstructed into visible depth. A hidden execution can be included as a trade event, but it should not change visible top-10 depth unless the message stream itself changes visible orders.

Recommended default:

- Include event type `5` hidden executions in `trade_ofi`.
- Do not expect hidden events to map cleanly to visible levels if the execution price is not present in the pre-event visible book.
- Track hidden execution mapping failures separately.

Potential implementation detail:

In `decompose_day()`, hidden executions currently flow through `TRADE_EVENTS = (4, 5)`. If a hidden execution price is not found in the visible pre-event book, the current code leaves all levels zero for that event. Preserve this behavior initially, but add diagnostics:

```text
hidden_exec_count
hidden_exec_mapped_to_visible_level_count
hidden_exec_unmapped_count
```

Decision needed from user:

1. Conservative hidden handling:
   - Keep hidden executions only when they map to a visible price level.
   - Pros: avoids inventing levels.
   - Cons: undercounts hidden trade pressure.

2. Best-level fallback:
   - If hidden execution does not map, assign it to level 0 on inferred side.
   - Pros: captures hidden trade pressure.
   - Cons: introduces an assumption.

3. Separate hidden signal:
   - Keep visible trade OFI unchanged and add hidden trade OFI as a separate diagnostic/signal.
   - Pros: most transparent.
   - Cons: requires expanding downstream feature shape or side-channel metadata.

Recommended initial choice: option 1 plus diagnostics.

## Sanity Checks For LOBSTER_Data

Since `LOBSTER_Data` has only message files, validation should be internal sanity checks, not official row-by-row book matching.

Add:

```text
src/data/sanity.py
```

Primary function:

```python
def sanity_check_raw_day(raw: RawDay, n_levels: int = N_LEVELS) -> dict:
    ...
```

Checks to include:

1. Book validity:
   - best bid < best ask when both exist
   - spread > 0
   - no negative sizes
   - no nonpositive bid/ask prices except explicit missing sentinels

2. Depth completeness:
   - fraction of rows with all 10 ask levels
   - fraction of rows with all 10 bid levels
   - average occupied levels by side

3. Spread/midprice:
   - median spread
   - p95/p99 spread
   - max spread
   - median absolute midprice change
   - p99 absolute midprice change

4. Event accounting:
   - counts by event type
   - total processed rows
   - regular-hours rows
   - skipped or failed reconstruction rows, if any

5. Reconstruction warnings:
   - package warning count if accessible
   - missing order ID warnings
   - missing price warnings

6. OFI diagnostics after decomposition:
   - nonzero trade/cancel/submit event fractions
   - per-day sum and absolute sum by signal type
   - hidden execution count and mapped/unmapped counts

7. Market-hours coverage:
   - min/max timestamp
   - whether data covers 9:30 to 4:00
   - rows before regular trading hours
   - rows after regular trading hours

8. Cross-stock plausibility:
   - median spread by ticker
   - average top-level depth by ticker
   - days with empty/invalid reconstructed book fraction above threshold

Output:

- One CSV row per ticker/day:

```text
results/reconstruction_sanity/reconstruction_sanity_daily.csv
```

- Optional aggregate summary:

```text
results/reconstruction_sanity/reconstruction_sanity_summary.csv
```

Set thresholds as warnings, not hard failures, for first pass.

Recommended warning thresholds:

```text
crossed_or_locked_book_fraction > 0.001
negative_size_count > 0
missing_best_side_fraction > 0.01
p99_spread > 20 * median_spread for the same ticker
regular_hours_rows == 0
package_warning_count > 0
```

## Reconstructed Snapshot Details

When converting package book state to arrays:

- Ask side should be sorted ascending by price.
- Bid side should be sorted descending by price.
- Use occupied visible prices only; do not insert empty tick levels.
- If fewer than 10 occupied levels exist, fill missing levels with LOBSTER-compatible sentinels:
  - ask price: `9999999999`
  - ask size: `0`
  - bid price: `-9999999999` or `0`, depending on what existing code handles best
  - bid size: `0`

Check current code before choosing bid sentinel. `decompose.py` treats valid best bid as `best_bid > 0`, so `0` is safest for missing bid prices inside this codebase.

Decision needed from user:

1. Use LOBSTER official sentinel for missing bid: `-9999999999`.
   - Pros: closer to LOBSTER convention.
   - Cons: may require updating validity masks.

2. Use zero for missing bid.
   - Pros: current project validity checks already handle it.
   - Cons: less faithful to official LOBSTER convention.

Recommended initial choice: use zero internally and document it, unless official compatibility is needed.

## Granularity To Use From Package

Use package reconstruction at Level-3 granularity internally, but export Level-2 top-10 snapshots for this project.

Do not feed package `cum_OFI` into the main models, because:

- it is cumulative unless reset/differenced;
- it appears top-of-book only;
- the project objective is 10-level decomposed OFI by trade/cancel/submit.

Package `print_features_to_csv()` can be useful for diagnostics, not the main path.

## Performance And Caching

Reconstructing every day repeatedly will be expensive. Add caching after correctness is established.

Potential cache formats:

1. `.npz` per ticker/day:
   - Pros: fast, compact, easy for NumPy arrays.
   - Cons: less human-readable.

2. reconstructed `orderbook_10.csv` files:
   - Pros: inspectable, compatible with old loader.
   - Cons: large.

3. parquet:
   - Pros: compact and inspectable with pandas.
   - Cons: dependency friction if parquet engine is missing.

Recommended initial choice: `.npz` per ticker/day, with an optional debug CSV writer for a small sample.

Suggested cache path:

```text
results/reconstructed_cache/TICKER/YYYY-MM-DD_rawday.npz
```

Cache metadata should include:

```text
package_version
n_levels
tick_size
price_scaling
source_archive
source_message_name
created_at
sanity_status
```

## Tests

Add focused unit tests with small synthetic message streams if possible:

```text
tests/test_reconstruct.py
tests/test_sanity.py
```

Minimum tests:

- reconstructed arrays have correct shapes
- ask prices ascending, bid prices descending
- missing levels filled consistently
- `RawDay` can be passed to `decompose_day()`
- hidden execution policy behaves as documented
- sanity checker flags crossed/locked books

Optional smoke test:

- Use one small `LOBSTER_Sample` day if available and compare reconstructed best bid/ask to official orderbook for a short time window.
- Do not make this a mandatory test if sample data is large or absent.

## Suggested Implementation Sequence

1. Add dependency instructions.
   - Add a lightweight `requirements.txt` or project dependency note if the repo still has no dependency file.
   - Include `lobster-reconstructor`, `py7zr`, `numpy`, `pandas`.

2. Add `src/data/reconstruct.py`.
   - Implement message-file replay and top-10 L2 extraction.
   - Return `RawDay`.

3. Extend `src/data/loader.py`.
   - Detect official orderbook when present.
   - Reconstruct from `message_0` when orderbook is absent.

4. Add `src/data/sanity.py`.
   - RawDay sanity checks.
   - DecomposedDay OFI diagnostics.

5. Wire into `src/multi/runner.py` first.
   - It already handles 7z layout and is the natural entry point for `LOBSTER_Data`.

6. Wire into `src/v4/data.py`.
   - Use the same loader wrapper so V4 cache can run on reconstructed data.

7. Run a single ticker/day smoke test.
   - Confirm reconstruction completes.
   - Confirm `decompose_day()` and one bucket size complete.
   - Inspect sanity report.

8. Run one ticker across several days.
   - Confirm cache behavior.
   - Confirm no major warning explosions.

9. Only then scale to all `LOBSTER_Data`.

## Clarifying Questions For The User

Ask these before implementing:

1. Hidden executions:
   - Option A: only count hidden executions when their price maps to a visible level.
   - Option B: map unmapped hidden executions to level 0 using inferred side.
   - Option C: keep hidden executions as a separate diagnostic/signal.
   - Recommended: A first, C later if needed.

2. Missing bid sentinel:
   - Option A: official LOBSTER-style `-9999999999`.
   - Option B: internal zero sentinel.
   - Recommended: B for current code compatibility.

3. Cache format:
   - Option A: `.npz` RawDay cache.
   - Option B: reconstructed `orderbook_10.csv`.
   - Option C: parquet.
   - Recommended: A, plus optional debug CSV for selected days.

4. Failure policy:
   - Option A: skip bad day and record warning.
   - Option B: fail the whole run on first bad day.
   - Option C: fail only if warning thresholds exceed configured limits.
   - Recommended: A during exploration, C for final runs.

5. Tick size:
   - Option A: assume `tick_size=0.01` for all stocks.
   - Option B: infer from observed price changes.
   - Option C: maintain ticker-specific metadata.
   - Recommended: A initially because package mostly uses tick size for visualization, but verify no reconstruction logic depends on it.

## Definition Of Done

The integration is ready when:

- `LOBSTER_Data` message-only archives can produce `RawDay` objects.
- Existing `decompose_day()` works on reconstructed `RawDay`.
- Existing bucket/standardize/eval path runs on at least one ticker.
- Sanity reports are written per ticker/day.
- Hidden execution treatment is explicit and counted.
- Cache prevents repeated expensive reconstruction.
- Package built-in decomposed OFI is not used as the main 10-level signal.
