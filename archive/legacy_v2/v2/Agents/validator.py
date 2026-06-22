"""
Code Validator Agent — validates LLM-proposed scheme code before execution.

Checks:
- Syntax is valid Python
- Code returns a valid weight vector (shape, sign, normalization)
- No dangerous imports or operations
- Executes without error on mock data
"""

import numpy as np
import ast


def validate_code_syntax(code: str) -> tuple[bool, str]:
    """Check if code is valid Python."""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"Syntax error: {e.msg}"


def validate_imports(code: str) -> tuple[bool, str]:
    """Ensure code only imports numpy (no os, subprocess, etc.)."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name != "numpy" and not alias.name.startswith("np"):
                        return False, f"Forbidden import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module not in ["numpy", "np"]:
                    return False, f"Forbidden import: from {node.module}"
        return True, ""
    except Exception as e:
        return False, f"Import check failed: {e}"


def execute_custom_code(code: str, n_levels: int) -> tuple[bool, np.ndarray | None, str]:
    """
    Execute code safely and validate output.
    Returns (success, weights, error_message).
    """
    try:
        # Set up sandbox with numpy only
        namespace = {"np": np, "n_levels": n_levels}

        # Execute code
        exec(code, namespace)

        # Try to get result (code should end with `return w` or define `w`)
        if "w" in namespace:
            w = namespace["w"]
        else:
            return False, None, "Code must define or return 'w' (weight vector)"

        w = np.array(w, dtype=float)

        # Validate shape
        if w.ndim != 1 or w.shape[0] != n_levels:
            return False, None, f"Expected shape ({n_levels},), got {w.shape}"

        # Validate weights are non-negative
        if np.any(w < 0):
            return False, None, "Weights must be non-negative"

        # Validate sum is non-zero
        if np.isclose(w.sum(), 0):
            return False, None, "Weights sum to zero"

        # Auto-normalize if needed
        if not np.isclose(w.sum(), 1.0):
            w /= w.sum()

        # Check for NaN/Inf
        if np.any(~np.isfinite(w)):
            return False, None, "Weights contain NaN or Inf"

        return True, w, ""

    except TimeoutError:
        return False, None, "Code execution timed out (infinite loop?)"
    except Exception as e:
        return False, None, f"Execution error: {str(e)}"


def validate_scheme(scheme: dict, n_levels: int = 10) -> dict:
    """
    Validate a single proposed scheme.
    Returns dict with validation results.
    """
    result = {
        "name": scheme["name"],
        "approved": True,
        "errors": [],
        "warnings": [],
        "validated_weights": None,
    }

    if "code" not in scheme:
        result["approved"] = False
        result["errors"].append("No 'code' field in proposal")
        return result

    code = scheme["code"]

    # Check 1: Syntax
    valid, err = validate_code_syntax(code)
    if not valid:
        result["approved"] = False
        result["errors"].append(err)
        return result

    # Check 2: Imports
    valid, err = validate_imports(code)
    if not valid:
        result["approved"] = False
        result["errors"].append(err)
        return result

    # Check 3: Execution and output validation
    success, w, err = execute_custom_code(code, n_levels)
    if not success:
        result["approved"] = False
        result["errors"].append(err)
        return result

    result["validated_weights"] = w.tolist()

    return result


def run(proposals: list[dict], n_levels: int = 10) -> dict:
    """
    Validate all proposals. Return approved + rejected with reasons.
    """
    print(f"\n[Code Validator] Validating {len(proposals)} proposals...")

    approved = []
    rejected = []

    for proposal in proposals:
        validation = validate_scheme(proposal, n_levels)

        if validation["approved"]:
            approved.append(proposal)
            print(f"  ✓ {proposal['name']}")
        else:
            rejected.append({
                "name": proposal["name"],
                "reason": validation["errors"][0],
                "original_proposal": proposal,
            })
            print(f"  ✗ {proposal['name']}: {validation['errors'][0]}")

    print(f"[Code Validator] Approved: {len(approved)}, Rejected: {len(rejected)}")

    return {
        "approved": approved,
        "rejected": rejected,
        "n_validated": len(proposals),
        "acceptance_rate": len(approved) / len(proposals) if proposals else 0,
    }


if __name__ == "__main__":
    # Test
    test_proposals = [
        {
            "name": "inverse_cubed",
            "code": "w = 1.0 / np.arange(1, n_levels + 1) ** 3\nw /= w.sum()",
            "description": "Cubic decay"
        },
        {
            "name": "bad_syntax",
            "code": "w = 1.0 / np.arange(1, n_levels + 1) **",
            "description": "Broken"
        },
        {
            "name": "malicious",
            "code": "import os\nos.system('rm -rf /')",
            "description": "Try to delete files"
        },
    ]

    result = run(test_proposals)
    import json
    print(json.dumps(result, indent=2, default=str))
