"""
Data Agent — computes weighted OFI signals from proposed schemes.

Takes a list of scheme proposals (from the Hypothesis Agent) and LOB data,
computes the weighted multi-level OFI signal for each scheme, and writes
results to disk for the Evaluation Agent.

Data format: JSON files in output/ directory. Each file contains the weighted
OFI array and scheme metadata. JSON chosen over pickle for transparency and
cross-agent compatibility. For real data at scale, switch to numpy .npz files.
"""

import json
import os
import numpy as np
from Agents.weighting_schemes import compute_weighted_ofi, SCHEME_REGISTRY
import Agents.validator as validator


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# --- System prompt for future LLM-based Data Agent ---
SYSTEM_PROMPT = """You are the Data Agent in an OFI weighting research system.

INPUT:
- A list of weighting scheme proposals (JSON), each with name, params, and type
- LOB data: bid/ask volumes and prices at 10 levels, plus precomputed OFI matrix

YOUR TASK:
1. For each proposed scheme, compute the weighted OFI signal:
   weighted_OFI_t = sum(w_k * OFI_{t,k} for k=1..10)
2. For data-dependent schemes (volume_proportional, queue_proportional),
   compute time-varying weights using per-snapshot LOB data
3. For custom/refined schemes, implement the weighting logic described in params
4. Save each signal to output/{scheme_name}.json with format:
   {"scheme": {...metadata...}, "weighted_ofi": [...values...]}

OUTPUT: list of file paths written
"""


def execute_validated_code(code: str, n_levels: int) -> np.ndarray:
    """Execute pre-validated code and return weight vector."""
    try:
        namespace = {"np": np, "n_levels": n_levels}
        exec(code, namespace)
        w = namespace.get("w", np.ones(n_levels) / n_levels)
        w = np.array(w, dtype=float)
        if not np.isclose(w.sum(), 1.0):
            w /= w.sum()
        return w
    except Exception as e:
        print(f"Error executing validated code: {e}")
        return np.ones(n_levels) / n_levels


def compute_custom_scheme(ofi: np.ndarray, scheme: dict, context: dict) -> np.ndarray:
    """Handle refined/custom schemes proposed by the Hypothesis Agent."""
    n_steps, n_levels = ofi.shape

    # If scheme has validated code, execute it
    if "code" in scheme:
        try:
            w = execute_validated_code(scheme["code"], n_levels)
            return ofi @ w
        except Exception as e:
            print(f"Failed to execute code for {scheme['name']}: {e}")
            return ofi @ np.ones(n_levels) / n_levels

    # Fall back to type-based handling for backward compatibility
    scheme_type = scheme.get("type", scheme["name"])
    params = scheme.get("params", {})

    if scheme_type == "exponential_decay" or scheme_type.startswith("exponential_decay"):
        lam = params.get("lambda", 0.3)
        w = np.exp(-lam * np.arange(1, n_levels + 1))
        w /= w.sum()
        return ofi @ w

    elif scheme_type == "inverse_level_power":
        power = params.get("power", 1)
        w = 1.0 / np.arange(1, n_levels + 1) ** power
        w /= w.sum()
        return ofi @ w

    elif scheme_type == "ensemble":
        components = params.get("components", [])
        blend_weights = params.get("blend_weights", [])
        if not components:
            return ofi @ np.ones(n_levels) / n_levels

        signals = []
        for comp_name in components:
            if comp_name in SCHEME_REGISTRY:
                sig = compute_weighted_ofi(ofi, comp_name, context)
                signals.append(sig)
        if not signals:
            return ofi @ np.ones(n_levels) / n_levels

        blend = np.array(blend_weights[:len(signals)])
        blend /= blend.sum()
        result = np.zeros(n_steps)
        for sig, bw in zip(signals, blend):
            result += bw * sig
        return result

    elif scheme_type == "conditional":
        primary = params.get("primary_scheme", "equal")
        fallback = params.get("fallback_scheme", "equal")
        target_q = params.get("target_quartile", 1)
        liq = context.get("liquidity_quartile")

        if liq is None:
            return compute_weighted_ofi(ofi, fallback if fallback in SCHEME_REGISTRY else "equal", context)

        # Compute full signals, then select by mask to avoid shape issues
        if primary in SCHEME_REGISTRY:
            primary_signal = compute_weighted_ofi(ofi, primary, context)
        else:
            primary_signal = compute_weighted_ofi(ofi, "equal", context)
        if fallback in SCHEME_REGISTRY:
            fallback_signal = compute_weighted_ofi(ofi, fallback, context)
        else:
            fallback_signal = compute_weighted_ofi(ofi, "equal", context)
        result = np.where(liq == target_q, primary_signal, fallback_signal)
        return result

    elif scheme_type == "pca_integrated":
        n_comp = params.get("n_components", 1)
        ofi_centered = ofi - ofi.mean(axis=0)
        cov = np.cov(ofi_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues)[::-1][:n_comp]
        components = eigenvectors[:, idx]
        ev_weights = eigenvalues[idx]
        ev_weights /= ev_weights.sum()
        w = np.abs(components @ ev_weights)
        w /= w.sum()
        return ofi @ w

    # Fallback: equal weights
    return ofi @ np.ones(n_levels) / n_levels


def run(
    schemes: list[dict],
    ofi: np.ndarray,
    lob_data: dict,
    metadata: dict,
) -> list[str]:
    """
    Compute weighted OFI for each scheme and save to output/.

    Returns list of output file paths.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_paths = []

    context = {
        "bid_volumes": lob_data["bid_volumes"],
        "ask_volumes": lob_data["ask_volumes"],
        "ofi_matrix": ofi,
        "liquidity_quartile": metadata.get("liquidity_quartile"),
    }

    for scheme in schemes:
        name = scheme["name"]

        if name in SCHEME_REGISTRY:
            weighted = compute_weighted_ofi(ofi, name, context)
        else:
            weighted = compute_custom_scheme(ofi, scheme, context)

        out = {
            "scheme": {k: v for k, v in scheme.items() if k != "fn"},
            "weighted_ofi": weighted.tolist(),
        }

        path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(out, f)
        output_paths.append(path)

    return output_paths


if __name__ == "__main__":
    from Agents.mock_data import generate_mock_data
    data = generate_mock_data()
    from Agents.hypothesis_agent import propose_round_1
    schemes = propose_round_1()
    paths = run(schemes, data["ofi"], data["lob"], data["metadata"])
    print(f"Wrote {len(paths)} signal files:")
    for p in paths:
        print(f"  {p}")
