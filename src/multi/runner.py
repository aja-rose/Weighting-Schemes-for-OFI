from __future__ import annotations

import json
import pickle
import textwrap
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ..config import BUCKET_MINUTES
from ..data.loader import (
    discover_trading_days, load_lobster_day,
    discover_trading_days_7z, load_lobster_or_reconstructed_day_7z,
)
from ..data.decompose import decompose_day
from ..data.bucket import bucket_all_days
from ..data.returns import compute_intraday_returns, compute_markout_returns
from ..data.standardize import rolling_zscore
from ..data.split import temporal_split
from ..schemes import get_all_schemes
from ..eval.approach_a import run_horse_race
from .universe import StockMeta


def _is_7z_layout(data_dir: str) -> bool:
    """Return True if data_dir contains a YEAR/YYYYMMDD/*.7z tree."""
    data_path = Path(data_dir)
    nested = data_path / "data" / "lobster"
    if nested.exists():
        data_path = nested
    for child in data_path.iterdir():
        if child.is_dir() and child.name.isdigit() and len(child.name) == 4:
            return True
    return False


def run_single_stock(
    stock: StockMeta,
    bucket_size: str = "1min",
    output_dir: str | None = None,
) -> dict:
    """Full pipeline for one stock: load -> decompose -> bucket -> returns -> standardise -> split -> horse race."""
    use_7z = _is_7z_layout(stock.data_dir)

    if use_7z:
        trading_days_7z = discover_trading_days_7z(stock.data_dir, ticker=stock.ticker)
        if not trading_days_7z:
            return {"ticker": stock.ticker, "status": "no_data", "n_days": 0}
        raws = []
        for date_str, archive_path in trading_days_7z:
            try:
                raws.append(load_lobster_or_reconstructed_day_7z(
                    archive_path, stock.ticker, date_str
                ))
            except Exception:
                continue
        n_days = len(trading_days_7z)
    else:
        trading_days = discover_trading_days(stock.data_dir, ticker=stock.ticker)
        if not trading_days:
            return {"ticker": stock.ticker, "status": "no_data", "n_days": 0}
        raws = []
        for date_str, msg_path, book_path in trading_days:
            try:
                raws.append(load_lobster_day(msg_path, book_path))
            except Exception:
                continue
        n_days = len(trading_days)

    if not raws:
        return {"ticker": stock.ticker, "status": "load_failed", "n_days": 0}

    decomposed = [decompose_day(r) for r in raws]
    bucketed = bucket_all_days(decomposed, bucket_size)

    is_daily = BUCKET_MINUTES[bucket_size] is None
    contemp, fwd = compute_intraday_returns(bucketed)
    markout = None
    if is_daily:
        markout = compute_markout_returns(bucketed)

    features = rolling_zscore(bucketed, contemp, fwd, markout=markout)
    split = temporal_split(features, split_ratios=(0.6, 0.2, 0.2))

    schemes = get_all_schemes()
    return_types = ["contemp"]
    if is_daily and split.train.clcl is not None:
        return_types.extend(["clcl", "clop", "tm_opcl"])

    results_df = run_horse_race(split, schemes, bucket_size,
                                return_types=return_types)

    summary = {
        "ticker": stock.ticker,
        "sector": stock.gics_sector,
        "status": "success",
        "n_days": n_days,
        "bucket_size": bucket_size,
        "n_results": len(results_df),
    }

    if not results_df.empty:
        best = results_df.sort_values("oos_r2_combined", ascending=False).iloc[0]
        summary["best_scheme"] = best["scheme"]
        summary["best_r2"] = float(best["oos_r2_combined"])

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        results_df.to_json(
            out_path / f"{stock.ticker}_results.json",
            orient="records", indent=2,
        )

        with open(out_path / f"{stock.ticker}_split.pkl", "wb") as f:
            pickle.dump(split, f)

        summary["output_path"] = str(out_path)

    return summary


def _run_single_stock_wrapper(args: tuple) -> dict:
    """Wrapper for multiprocessing that unpacks arguments."""
    stock, bucket_size, output_dir = args
    try:
        return run_single_stock(stock, bucket_size, output_dir)
    except Exception as e:
        return {"ticker": stock.ticker, "status": f"error: {e}", "n_days": 0}


def run_all_stocks(
    universe: list[StockMeta],
    bucket_size: str = "1min",
    output_dir: str = "results",
    n_jobs: int = 1,
) -> dict[str, dict]:
    """Loop (or multiprocessing pool) over all stocks."""
    args_list = [(stock, bucket_size, output_dir) for stock in universe]

    if n_jobs == 1:
        results = [_run_single_stock_wrapper(a) for a in args_list]
    else:
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_run_single_stock_wrapper, args_list)

    return {r["ticker"]: r for r in results}


def generate_hoffman2_script(
    universe: list[StockMeta],
    bucket_size: str = "1min",
    output_dir: str = "results",
) -> str:
    """Generate a SLURM/SGE array job script for Hoffman2."""
    n_stocks = len(universe)

    ticker_list = " ".join(s.ticker for s in universe)
    data_dirs = " ".join(f'"{s.data_dir}"' for s in universe)
    sectors = " ".join(f'"{s.gics_sector}"' for s in universe)

    script = textwrap.dedent(f"""\
        #!/bin/bash
        #$ -t 1-{n_stocks}
        #$ -cwd
        #$ -o {output_dir}/logs/$TASK_ID.out
        #$ -e {output_dir}/logs/$TASK_ID.err
        #$ -l h_data=8G,h_rt=04:00:00
        #$ -pe shared 1

        # SLURM equivalent:
        # #SBATCH --array=1-{n_stocks}
        # #SBATCH --output={output_dir}/logs/%a.out
        # #SBATCH --error={output_dir}/logs/%a.err
        # #SBATCH --mem=8G
        # #SBATCH --time=04:00:00

        # Activate environment
        source ~/.bashrc
        conda activate ofi

        # Stock universe
        TICKERS=({ticker_list})
        DATA_DIRS=({data_dirs})
        SECTORS=({sectors})

        # SGE uses $SGE_TASK_ID (1-indexed), SLURM uses $SLURM_ARRAY_TASK_ID
        IDX=${{SGE_TASK_ID:-$SLURM_ARRAY_TASK_ID}}
        IDX=$((IDX - 1))

        TICKER=${{TICKERS[$IDX]}}
        DATA_DIR=${{DATA_DIRS[$IDX]}}
        SECTOR=${{SECTORS[$IDX]}}

        echo "Processing $TICKER from $DATA_DIR (sector: $SECTOR)"
        echo "Bucket size: {bucket_size}"

        python3 -c "
        from src.multi.universe import StockMeta
        from src.multi.runner import run_single_stock
        import json

        stock = StockMeta(
            ticker='$TICKER',
            gics_sector='$SECTOR',
            avg_daily_volume=0.0,
            avg_spread=0.0,
            liquidity_quartile=0,
            data_dir='$DATA_DIR',
        )

        result = run_single_stock(stock, bucket_size='{bucket_size}', output_dir='{output_dir}')
        print(json.dumps(result, indent=2, default=str))
        "

        echo "Done: $TICKER"
    """)

    script_path = Path(output_dir) / "hoffman2_array.sh"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)

    return script
