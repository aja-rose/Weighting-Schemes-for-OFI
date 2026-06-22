"""
Visualisation module for OFI weighting schemes results.

Generates PDF/PNG figures for: R² heatmaps, weight profiles, PnL curves,
stratification breakdowns, agentic vs ablation comparisons, cross-impact,
and weight stability.
"""
from __future__ import annotations


from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_r2_heatmap(
    horse_race_results: dict[str, pd.DataFrame],
    output_path: str,
) -> None:
    """Scheme x bucket size heatmap for contemporaneous R²."""
    if not HAS_MPL:
        return

    rows = []
    for bs, df in horse_race_results.items():
        contemp = df[df["return_type"] == "contemp"]
        for _, r in contemp.iterrows():
            rows.append({
                "scheme": r["scheme"],
                "bucket_size": bs,
                "oos_r2_combined": r["oos_r2_combined"],
            })

    if not rows:
        return

    combined = pd.DataFrame(rows)
    pivot = combined.pivot_table(
        index="scheme", columns="bucket_size",
        values="oos_r2_combined", aggfunc="first",
    )

    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.5),
                                    max(6, len(pivot) * 0.5)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, label="OOS R²")
    ax.set_title("OOS R² by Scheme × Bucket Size (Contemporaneous)")
    fig.tight_layout()
    fig.savefig(Path(output_path) / "r2_heatmap.pdf")
    plt.close(fig)


def plot_weight_profiles(
    horse_race_results: dict[str, pd.DataFrame],
    split,
    schemes: list,
    output_path: str,
) -> None:
    """Plot fitted weight vectors (w_k vs level k) for top schemes per signal type."""
    if not HAS_MPL:
        return
    from .config import SIGNAL_TYPES, SIGNAL_IDX
    from copy import deepcopy

    # Pick the 1min bucket if available
    hr_df = None
    for bs in ["1min", "5min", "10min"]:
        if bs in horse_race_results:
            hr_df = horse_race_results[bs]
            break
    if hr_df is None or hr_df.empty:
        return

    contemp = hr_df[hr_df["return_type"] == "contemp"]
    if contemp.empty:
        return
    top_names = contemp.sort_values("oos_r2_combined", ascending=False).head(3)["scheme"].tolist()
    top_schemes = [s for s in schemes if s.name in top_names]

    if not top_schemes:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    train = split.train
    ret_train = train.contemp_returns
    valid_tr = ~np.isnan(ret_train)

    for ax, sig_name in zip(axes, SIGNAL_TYPES):
        j = SIGNAL_IDX[sig_name]
        for scheme in top_schemes:
            s = deepcopy(scheme)
            z_tr_j = train.z_ofi[valid_tr, j, :]
            try:
                s.fit(z_tr_j, returns=ret_train[valid_tr],
                      bid_sizes=train.avg_bid_sizes[valid_tr],
                      ask_sizes=train.avg_ask_sizes[valid_tr])
                w = s.get_weights()
                ax.plot(range(1, len(w) + 1), w, marker="o", label=scheme.name, markersize=4)
            except Exception:
                continue
        ax.set_title(f"{sig_name.capitalize()} OFI")
        ax.set_xlabel("Level k")
        ax.set_ylabel("Weight")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Weight Decay Profiles by Signal Type")
    fig.tight_layout()
    fig.savefig(Path(output_path) / "weight_profiles.pdf")
    plt.close(fig)


def plot_pnl_cumulative(
    pnl_objects: dict,
    output_path: str,
) -> None:
    """Daily cumulative net PnL for top schemes."""
    if not HAS_MPL:
        return
    from .eval.pnl import daily_pnl_timeseries

    fig, ax = plt.subplots(figsize=(10, 6))
    has_data = False

    for bs, pnl_list in pnl_objects.items():
        if not pnl_list:
            continue
        top = sorted(pnl_list, key=lambda r: r.gross_sharpe, reverse=True)[:5]
        for result in top:
            if len(result.daily_pnl) == 0:
                continue
            ts = daily_pnl_timeseries(result)
            if not ts.empty:
                ax.plot(ts["day_index"], ts["cumulative_pnl"],
                        label=result.scheme_name)
                has_data = True

    if has_data:
        ax.set_xlabel("Trading Day")
        ax.set_ylabel("Cumulative Net PnL")
        ax.set_title("Cumulative PnL — Top Schemes")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(Path(output_path) / "pnl_cumulative.pdf")
    plt.close(fig)


def plot_stratification_breakdown(
    strata_results: dict[str, dict[str, pd.DataFrame]],
    output_path: str,
) -> None:
    """Grouped bar charts: R² by stratum for top schemes."""
    if not HAS_MPL:
        return

    for bs, strata_dict in strata_results.items():
        for col, df in strata_dict.items():
            if df is None or df.empty:
                continue

            strata_cols = [c for c in df.columns if c.startswith(f"oos_r2_{col}_")]
            if not strata_cols:
                continue

            top = df.sort_values("oos_r2_combined", ascending=False).head(5)
            if top.empty:
                continue

            labels = [c.replace(f"oos_r2_{col}_", "") for c in strata_cols]
            x = np.arange(len(labels))
            width = 0.8 / len(top)

            fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2), 6))
            for i, (_, row) in enumerate(top.iterrows()):
                vals = [row.get(c, np.nan) for c in strata_cols]
                ax.bar(x + i * width, vals, width, label=row["scheme"])

            ax.set_xticks(x + width * len(top) / 2)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_ylabel("OOS R²")
            ax.set_title(f"Stratified R² — {col} ({bs})")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3, axis="y")
            fig.tight_layout()
            fig.savefig(Path(output_path) / f"strata_{col}_{bs}.pdf")
            plt.close(fig)


def plot_agentic_vs_ablation(
    agentic_results: dict | None,
    ablation_df: pd.DataFrame | None,
    output_path: str,
) -> None:
    """Bar chart: best R² by method."""
    if not HAS_MPL:
        return
    if agentic_results is None and (ablation_df is None or ablation_df.empty):
        return

    methods = []
    r2_vals = []

    if agentic_results is not None:
        rankings = agentic_results.get("final_rankings")
        if rankings is not None and not rankings.empty:
            methods.append("Agentic")
            r2_vals.append(float(rankings.iloc[0]["oos_r2_combined"]))

    if ablation_df is not None and not ablation_df.empty:
        for _, row in ablation_df.iterrows():
            methods.append(str(row["method"]))
            r2_vals.append(float(row["best_oos_r2"]))

    if not methods:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))
    ax.bar(methods, r2_vals, color=colors)
    ax.set_ylabel("Best OOS R²")
    ax.set_title("Agentic vs Ablation Baselines")
    ax.grid(True, alpha=0.3, axis="y")

    for i, v in enumerate(r2_vals):
        ax.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(Path(output_path) / "agentic_vs_ablation.pdf")
    plt.close(fig)


def plot_cross_impact(
    cross_df: pd.DataFrame | None,
    output_path: str,
) -> None:
    """Per-stock bar chart: own-only R² vs own+cross R²."""
    if not HAS_MPL:
        return
    if cross_df is None or cross_df.empty:
        return

    tickers = cross_df["ticker"].tolist()
    x = np.arange(len(tickers))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(tickers) * 1.5), 6))
    ax.bar(x - width / 2, cross_df["oos_r2_own"], width, label="Own only")
    ax.bar(x + width / 2, cross_df["oos_r2_combined"], width, label="Own + Cross")

    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.set_ylabel("OOS R²")
    ax.set_title("Cross-Impact: Incremental R²")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(Path(output_path) / "cross_impact.pdf")
    plt.close(fig)


def plot_weight_stability(
    stability_df: pd.DataFrame | None,
    output_path: str,
) -> None:
    """Cosine similarity over time for PLS/elastic-net weights."""
    if not HAS_MPL:
        return
    if stability_df is None or stability_df.empty:
        return
    if "mean_cosine_sim" not in stability_df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    schemes = stability_df["scheme"].tolist() if "scheme" in stability_df.columns else []
    cos_vals = stability_df["mean_cosine_sim"].tolist()
    std_vals = stability_df["std_cosine_sim"].tolist()

    x = np.arange(len(schemes))
    ax.bar(x, cos_vals, yerr=std_vals, capsize=4, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(schemes, rotation=45, ha="right")
    ax.set_ylabel("Mean Cosine Similarity")
    ax.set_title("Weight Stability (Higher = More Stable)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(Path(output_path) / "weight_stability.pdf")
    plt.close(fig)


def generate_all_figures(
    results: dict,
    output_path: str,
) -> None:
    """Master function: call all plot functions, skipping where input is None/empty."""
    if not HAS_MPL:
        return

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    if results.get("horse_race"):
        plot_r2_heatmap(results["horse_race"], str(out))

    if results.get("stratification"):
        plot_stratification_breakdown(results["stratification"], str(out))

    plot_agentic_vs_ablation(
        results.get("agentic"),
        results.get("ablation"),
        str(out),
    )

    if results.get("pnl_objects"):
        plot_pnl_cumulative(results["pnl_objects"], str(out))

    if results.get("cross_impact") is not None:
        cross = results["cross_impact"]
        if isinstance(cross, pd.DataFrame):
            plot_cross_impact(cross, str(out))

    if results.get("weight_stability") is not None:
        plot_weight_stability(results["weight_stability"], str(out))
