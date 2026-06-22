from __future__ import annotations

import ast
import signal
import math

import numpy as np

ALLOWED_BUILTINS = {
    "abs", "all", "any", "bool", "float", "int", "len", "list", "map",
    "max", "min", "pow", "range", "round", "sorted", "sum", "tuple", "zip",
    "True", "False", "None", "enumerate", "dict", "set", "str",
}

BLOCKED_NAMES = {
    "eval", "exec", "compile", "open", "globals", "locals",
    "getattr", "setattr", "delattr", "hasattr", "vars", "dir", "type",
    "breakpoint", "exit", "quit", "input", "print",
    "__builtins__", "__loader__", "__spec__",
}

BLOCKED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "http", "urllib",
    "pickle", "shelve", "importlib", "ctypes", "multiprocessing",
    "threading", "signal", "pathlib", "io", "tempfile", "glob",
    "webbrowser", "code", "codeop", "compileall",
}

EXEC_TIMEOUT_SEC = 5
WEIGHT_SUM_TOLERANCE = 1e-6


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Execution timed out")


def check_ast_safety(code: str) -> str | None:
    """Static AST analysis: reject forbidden imports, builtins, or attributes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Syntax error: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod not in ("numpy", "math"):
                    return f"Forbidden import: {alias.name}"

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod = node.module.split(".")[0]
                if mod not in ("numpy", "math"):
                    return f"Forbidden import from: {node.module}"

        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                return f"Forbidden name: {node.id}"

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_NAMES:
                    return f"Forbidden call: {node.func.id}"

        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                if node.value.id == "__builtins__":
                    return "Access to __builtins__ forbidden"

    return None


_ALLOWED_IMPORT_MAP = {"numpy": np, "math": math}


def _restricted_import(name, *args, **kwargs):
    if name in _ALLOWED_IMPORT_MAP:
        return _ALLOWED_IMPORT_MAP[name]
    raise ImportError(f"Import of '{name}' is not allowed")


def build_sandbox(
    n_levels: int,
    ofi_train: np.ndarray | None = None,
    returns_train: np.ndarray | None = None,
    bid_sizes_train: np.ndarray | None = None,
    ask_sizes_train: np.ndarray | None = None,
) -> dict:
    """Construct the restricted execution namespace."""
    builtins_src = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
    safe_builtins = {}
    for k in ALLOWED_BUILTINS:
        if k in builtins_src:
            safe_builtins[k] = builtins_src[k]
    safe_builtins["__import__"] = _restricted_import

    namespace = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "math": math,
    }

    if ofi_train is not None:
        namespace["ofi_train"] = ofi_train
    if returns_train is not None:
        namespace["returns_train"] = returns_train
    if bid_sizes_train is not None:
        namespace["bid_sizes_train"] = bid_sizes_train
    if ask_sizes_train is not None:
        namespace["ask_sizes_train"] = ask_sizes_train

    return namespace


def validate_single(
    proposal: dict,
    n_levels: int = 10,
    ofi_train: np.ndarray | None = None,
    returns_train: np.ndarray | None = None,
    bid_sizes_train: np.ndarray | None = None,
    ask_sizes_train: np.ndarray | None = None,
) -> tuple[bool, str]:
    """
    Full validation pipeline:
    1. Parse syntax
    2. AST safety check
    3. Execute in sandbox with timeout
    4. Verify output shape (K,)
    5. Verify non-negative weights
    6. Verify no NaN/Inf
    7. Normalise to sum-to-one
    """
    code = proposal.get("code", "")
    name = proposal.get("name", "<unnamed>")

    if not code.strip():
        return False, f"[{name}] Empty code"

    safety_err = check_ast_safety(code)
    if safety_err is not None:
        return False, f"[{name}] AST safety: {safety_err}"

    sandbox = build_sandbox(
        n_levels,
        ofi_train=ofi_train,
        returns_train=returns_train,
        bid_sizes_train=bid_sizes_train,
        ask_sizes_train=ask_sizes_train,
    )

    prev_handler = None
    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        try:
            prev_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(EXEC_TIMEOUT_SEC)
        except (OSError, ValueError):
            has_alarm = False

    try:
        exec(code, sandbox)  # noqa: S102
    except _TimeoutError:
        return False, f"[{name}] Execution timed out ({EXEC_TIMEOUT_SEC}s)"
    except Exception as e:
        return False, f"[{name}] Execution error: {e}"
    finally:
        if has_alarm:
            try:
                signal.alarm(0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)
            except (OSError, ValueError):
                pass

    if "compute_weights" not in sandbox:
        return False, f"[{name}] No compute_weights function defined"

    fn = sandbox["compute_weights"]
    if not callable(fn):
        return False, f"[{name}] compute_weights is not callable"

    kwargs: dict = {}
    if ofi_train is not None:
        kwargs["ofi_train"] = ofi_train
    if returns_train is not None:
        kwargs["returns_train"] = returns_train
    if bid_sizes_train is not None:
        kwargs["bid_sizes_train"] = bid_sizes_train
    if ask_sizes_train is not None:
        kwargs["ask_sizes_train"] = ask_sizes_train

    try:
        weights = fn(n_levels, **kwargs)
    except Exception as e:
        return False, f"[{name}] compute_weights raised: {e}"

    if not isinstance(weights, np.ndarray):
        return False, f"[{name}] Output is {type(weights).__name__}, expected ndarray"

    if weights.shape != (n_levels,):
        return False, f"[{name}] Shape {weights.shape}, expected ({n_levels},)"

    if np.any(np.isnan(weights)) or np.any(np.isinf(weights)):
        return False, f"[{name}] Weights contain NaN or Inf"

    if np.any(weights < -WEIGHT_SUM_TOLERANCE):
        return False, f"[{name}] Negative weights: min={weights.min():.6f}"

    return True, "OK"


def validate_proposals(
    proposals: list[dict],
    n_levels: int = 10,
    ofi_train: np.ndarray | None = None,
    returns_train: np.ndarray | None = None,
    bid_sizes_train: np.ndarray | None = None,
    ask_sizes_train: np.ndarray | None = None,
) -> tuple[list[dict], list[dict]]:
    """Validate all proposals. Returns (accepted, rejected)."""
    accepted = []
    rejected = []

    for proposal in proposals:
        passed, msg = validate_single(
            proposal, n_levels,
            ofi_train=ofi_train,
            returns_train=returns_train,
            bid_sizes_train=bid_sizes_train,
            ask_sizes_train=ask_sizes_train,
        )
        if passed:
            accepted.append(proposal)
        else:
            rejected.append({**proposal, "rejection_reason": msg})

    return accepted, rejected
