"""
Phase 3: Code Validator for LLM-proposed weighting schemes.

Validates that proposed scheme code:
  1. Is syntactically valid Python
  2. Contains no dangerous imports or builtins
  3. Defines a compute_weights() function
  4. Produces a valid weight vector when executed:
     - Shape: (n_levels,)
     - All weights >= 0
     - Weights sum to 1.0 (within tolerance)
     - No NaN or Inf values
  5. Executes within a time limit

Rejected proposals include actionable feedback for the Hypothesis Agent
to fix in subsequent rounds.
"""

import numpy as np
import signal
import ast
import traceback
from typing import Dict, List, Tuple, Optional


ALLOWED_BUILTINS = {
    'abs', 'all', 'any', 'bool', 'complex', 'dict', 'divmod', 'enumerate',
    'float', 'int', 'isinstance', 'len', 'list', 'map', 'max', 'min',
    'pow', 'print', 'range', 'round', 'set', 'slice', 'sorted', 'str',
    'sum', 'tuple', 'type', 'zip', 'True', 'False', 'None',
}

BLOCKED_NAMES = {
    '__import__', 'eval', 'exec', 'compile', 'open', 'globals', 'locals',
    'getattr', 'setattr', 'delattr', 'vars', 'dir', 'breakpoint',
    'exit', 'quit', 'input', 'help', 'memoryview', 'classmethod',
    'staticmethod', 'property', 'super', '__build_class__',
}

BLOCKED_MODULES = {
    'os', 'sys', 'subprocess', 'shutil', 'pathlib', 'importlib',
    'socket', 'http', 'urllib', 'requests', 'ctypes', 'multiprocessing',
    'threading', 'signal', 'pickle', 'shelve', 'marshal', 'code',
    'codeop', 'compileall', 'py_compile',
}

EXEC_TIMEOUT_SEC = 5
WEIGHT_SUM_TOLERANCE = 1e-6


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Code execution timed out")


def _check_ast_safety(code: str) -> Optional[str]:
    """Static analysis: reject code with forbidden constructs."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Syntax error: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split('.')[0]
                if mod not in ('numpy', 'np', 'math'):
                    return f"Forbidden import: '{alias.name}'. Only numpy and math are allowed."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod = node.module.split('.')[0]
                if mod not in ('numpy', 'np', 'math'):
                    return f"Forbidden import: 'from {node.module}'. Only numpy and math are allowed."
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                return f"Forbidden builtin: '{node.id}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_NAMES:
                return f"Forbidden call: '{node.func.id}()'"

    return None


def _check_defines_compute_weights(code: str) -> Optional[str]:
    """Check that code defines a compute_weights function."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'compute_weights':
            args = node.args
            arg_names = [a.arg for a in args.args]
            if 'n_levels' not in arg_names:
                return "compute_weights() must accept 'n_levels' as a parameter"
            return None
    return "Code must define a function named 'compute_weights'"


def _restricted_import(name, *args, **kwargs):
    """Only allow importing numpy and math."""
    allowed = {'numpy', 'np', 'math'}
    top = name.split('.')[0]
    if top not in allowed:
        raise ImportError(f"Import of '{name}' is not allowed. Only numpy and math are permitted.")
    return __builtins__['__import__'](name, *args, **kwargs) if isinstance(__builtins__, dict) \
        else __import__(name, *args, **kwargs)


def _build_sandbox(
    n_levels: int,
    ofi_train: Optional[np.ndarray] = None,
    bid_sizes_train: Optional[np.ndarray] = None,
    ask_sizes_train: Optional[np.ndarray] = None,
    returns_train: Optional[np.ndarray] = None,
) -> dict:
    """Build the restricted execution namespace."""
    import math
    safe_builtins = {k: __builtins__[k] if isinstance(__builtins__, dict)
                     else getattr(__builtins__, k)
                     for k in ALLOWED_BUILTINS
                     if (k in __builtins__ if isinstance(__builtins__, dict)
                         else hasattr(__builtins__, k))}
    safe_builtins['__import__'] = _restricted_import

    namespace = {
        '__builtins__': safe_builtins,
        'np': np,
        'numpy': np,
        'math': math,
    }
    if ofi_train is not None:
        namespace['ofi_train'] = ofi_train
    if bid_sizes_train is not None:
        namespace['bid_sizes_train'] = bid_sizes_train
    if ask_sizes_train is not None:
        namespace['ask_sizes_train'] = ask_sizes_train
    if returns_train is not None:
        namespace['returns_train'] = returns_train

    return namespace


def _execute_and_validate(
    code: str,
    n_levels: int,
    sandbox: dict,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Execute the code in a sandbox and validate the output."""
    try:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(EXEC_TIMEOUT_SEC)
        try:
            exec(code, sandbox)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    except _TimeoutError:
        return None, f"Execution timed out after {EXEC_TIMEOUT_SEC}s"
    except Exception as e:
        return None, f"Execution error: {type(e).__name__}: {e}"

    if 'compute_weights' not in sandbox:
        return None, "compute_weights() not found after execution"

    fn = sandbox['compute_weights']

    try:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(EXEC_TIMEOUT_SEC)
        try:
            kwargs = {}
            if 'ofi_train' in sandbox:
                kwargs['ofi_train'] = sandbox['ofi_train']
            if 'bid_sizes_train' in sandbox:
                kwargs['bid_sizes_train'] = sandbox['bid_sizes_train']
            if 'ask_sizes_train' in sandbox:
                kwargs['ask_sizes_train'] = sandbox['ask_sizes_train']
            if 'returns_train' in sandbox:
                kwargs['returns_train'] = sandbox['returns_train']

            try:
                w = fn(n_levels, **kwargs)
            except TypeError:
                w = fn(n_levels)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    except _TimeoutError:
        return None, f"compute_weights() timed out after {EXEC_TIMEOUT_SEC}s"
    except Exception as e:
        return None, f"compute_weights() raised {type(e).__name__}: {e}"

    if not isinstance(w, np.ndarray):
        return None, f"compute_weights() returned {type(w).__name__}, expected numpy.ndarray"
    if w.ndim != 1:
        return None, f"Expected 1D array, got shape {w.shape}"
    if w.shape[0] != n_levels:
        return None, f"Expected length {n_levels}, got {w.shape[0]}"
    if np.any(np.isnan(w)):
        return None, "Weight vector contains NaN"
    if np.any(np.isinf(w)):
        return None, "Weight vector contains Inf"
    if np.any(w < 0):
        neg_idx = np.where(w < 0)[0]
        return None, f"Negative weights at indices {neg_idx.tolist()}: {w[neg_idx].tolist()}"
    if abs(w.sum() - 1.0) > WEIGHT_SUM_TOLERANCE:
        return None, f"Weights sum to {w.sum():.8f}, expected 1.0 (tolerance {WEIGHT_SUM_TOLERANCE})"

    return w, None


def validate_proposal(
    proposal: Dict,
    n_levels: int = 10,
    ofi_train: Optional[np.ndarray] = None,
    bid_sizes_train: Optional[np.ndarray] = None,
    ask_sizes_train: Optional[np.ndarray] = None,
    returns_train: Optional[np.ndarray] = None,
) -> Tuple[bool, Optional[np.ndarray], Optional[str]]:
    """
    Validate a single scheme proposal.

    Parameters
    ----------
    proposal : dict
        Must have keys: 'name', 'code'. May have 'description', 'basis'.
    n_levels : int
    ofi_train, bid_sizes_train, ask_sizes_train, returns_train :
        Optional training data arrays for data-dependent schemes.

    Returns
    -------
    approved : bool
    weights : np.ndarray or None (if rejected)
    reason : str or None (rejection reason if rejected)
    """
    name = proposal.get('name', '<unnamed>')
    code = proposal.get('code', '')

    if not code or not code.strip():
        return False, None, "Empty code field"

    safety = _check_ast_safety(code)
    if safety:
        return False, None, safety

    defn = _check_defines_compute_weights(code)
    if defn:
        return False, None, defn

    sandbox = _build_sandbox(
        n_levels, ofi_train, bid_sizes_train,
        ask_sizes_train, returns_train,
    )

    w, error = _execute_and_validate(code, n_levels, sandbox)
    if error:
        return False, None, error

    return True, w, None


def validate_proposals(
    proposals: List[Dict],
    n_levels: int = 10,
    ofi_train: Optional[np.ndarray] = None,
    bid_sizes_train: Optional[np.ndarray] = None,
    ask_sizes_train: Optional[np.ndarray] = None,
    returns_train: Optional[np.ndarray] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Validate a batch of proposals.

    Returns
    -------
    approved : list of dicts (original proposal + 'weights' key)
    rejected : list of dicts (original proposal + 'reason' key)
    """
    approved = []
    rejected = []

    for proposal in proposals:
        ok, w, reason = validate_proposal(
            proposal, n_levels, ofi_train, bid_sizes_train,
            ask_sizes_train, returns_train,
        )
        if ok:
            p = dict(proposal)
            p['weights'] = w
            approved.append(p)
        else:
            p = dict(proposal)
            p['reason'] = reason
            rejected.append(p)

    return approved, rejected
