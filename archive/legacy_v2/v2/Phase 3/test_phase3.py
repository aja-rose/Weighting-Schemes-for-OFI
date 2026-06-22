#!/usr/bin/env python3
"""
Tests for Phase 3: Code Validator, Data Agent, Hypothesis Agent, Orchestrator.

Run: python3 -m pytest test_phase3.py -v
"""

import numpy as np
import json
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from code_validator import (
    validate_proposal, validate_proposals,
    _check_ast_safety, _check_defines_compute_weights,
)
from data_agent import merge_results, _is_data_dependent, _make_weight_fn
from hypothesis_agent import (
    build_hypothesis_prompt, parse_proposals,
)


# ============================================================
# Code Validator Tests
# ============================================================

class TestASTSafety:
    def test_clean_code(self):
        code = "def compute_weights(n_levels):\n    import numpy as np\n    return np.ones(n_levels) / n_levels"
        assert _check_ast_safety(code) is None

    def test_forbidden_import_os(self):
        code = "import os\ndef compute_weights(n_levels):\n    return np.ones(n_levels)"
        result = _check_ast_safety(code)
        assert result is not None
        assert "os" in result

    def test_forbidden_import_subprocess(self):
        code = "import subprocess\ndef compute_weights(n_levels):\n    return np.ones(n_levels)"
        result = _check_ast_safety(code)
        assert result is not None

    def test_forbidden_builtin_eval(self):
        code = "def compute_weights(n_levels):\n    return eval('np.ones(n_levels)')"
        result = _check_ast_safety(code)
        assert result is not None
        assert "eval" in result

    def test_forbidden_builtin_exec(self):
        code = "def compute_weights(n_levels):\n    exec('pass')"
        result = _check_ast_safety(code)
        assert result is not None

    def test_forbidden_import_from(self):
        code = "from os import path\ndef compute_weights(n_levels):\n    return np.ones(n_levels)"
        result = _check_ast_safety(code)
        assert result is not None

    def test_numpy_import_allowed(self):
        code = "import numpy as np\ndef compute_weights(n_levels):\n    return np.ones(n_levels)"
        assert _check_ast_safety(code) is None

    def test_math_import_allowed(self):
        code = "import math\ndef compute_weights(n_levels):\n    w = np.ones(n_levels)\n    return w / w.sum()"
        assert _check_ast_safety(code) is None

    def test_syntax_error(self):
        code = "def compute_weights(n_levels)\n    return np.ones(n_levels)"
        result = _check_ast_safety(code)
        assert result is not None
        assert "Syntax" in result


class TestDefinesComputeWeights:
    def test_has_function(self):
        code = "def compute_weights(n_levels):\n    return np.ones(n_levels) / n_levels"
        assert _check_defines_compute_weights(code) is None

    def test_missing_function(self):
        code = "def make_weights(n_levels):\n    return np.ones(n_levels)"
        result = _check_defines_compute_weights(code)
        assert result is not None
        assert "compute_weights" in result

    def test_missing_n_levels_param(self):
        code = "def compute_weights():\n    return np.ones(10)"
        result = _check_defines_compute_weights(code)
        assert result is not None
        assert "n_levels" in result

    def test_with_extra_params(self):
        code = "def compute_weights(n_levels, ofi_train=None):\n    return np.ones(n_levels) / n_levels"
        assert _check_defines_compute_weights(code) is None


class TestValidateProposal:
    def test_valid_equal_weight(self):
        proposal = {
            'name': 'test_equal',
            'code': "def compute_weights(n_levels):\n    import numpy as np\n    return np.ones(n_levels) / n_levels",
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert ok
        assert w is not None
        assert w.shape == (10,)
        assert abs(w.sum() - 1.0) < 1e-10
        assert np.all(w >= 0)
        assert reason is None

    def test_valid_inverse_squared(self):
        proposal = {
            'name': 'inv_sq',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    w = 1.0 / np.arange(1, n_levels + 1) ** 2\n"
                "    return w / w.sum()\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert ok
        assert w[0] > w[-1]

    def test_valid_exponential(self):
        proposal = {
            'name': 'exp_test',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    w = np.exp(-0.5 * np.arange(1, n_levels + 1))\n"
                "    return w / w.sum()\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert ok
        assert abs(w.sum() - 1.0) < 1e-10

    def test_reject_negative_weights(self):
        proposal = {
            'name': 'neg',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    w = np.array([1, -1, 0.5, 0.5] + [0] * (n_levels - 4))\n"
                "    return w\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert not ok
        assert "Negative" in reason

    def test_reject_wrong_sum(self):
        proposal = {
            'name': 'bad_sum',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    return np.ones(n_levels)\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert not ok
        assert "sum" in reason.lower()

    def test_reject_wrong_shape(self):
        proposal = {
            'name': 'bad_shape',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    return np.ones(5) / 5\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert not ok
        assert "length" in reason.lower() or "shape" in reason.lower()

    def test_reject_nan(self):
        proposal = {
            'name': 'nan_weights',
            'code': (
                "def compute_weights(n_levels):\n"
                "    import numpy as np\n"
                "    w = np.ones(n_levels) / n_levels\n"
                "    w[0] = np.nan\n"
                "    return w\n"
            ),
        }
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert not ok
        assert "NaN" in reason

    def test_reject_empty_code(self):
        proposal = {'name': 'empty', 'code': ''}
        ok, w, reason = validate_proposal(proposal, n_levels=10)
        assert not ok

    def test_data_dependent_scheme(self):
        proposal = {
            'name': 'data_dep',
            'code': (
                "def compute_weights(n_levels, ofi_train=None, **kwargs):\n"
                "    import numpy as np\n"
                "    if ofi_train is not None:\n"
                "        v = np.abs(ofi_train).mean(axis=0)\n"
                "        if v.sum() > 0:\n"
                "            return v / v.sum()\n"
                "    return np.ones(n_levels) / n_levels\n"
            ),
        }
        ofi = np.random.randn(100, 10)
        ok, w, reason = validate_proposal(proposal, n_levels=10, ofi_train=ofi)
        assert ok
        assert w.shape == (10,)
        assert abs(w.sum() - 1.0) < 1e-10


class TestValidateProposals:
    def test_batch_mixed(self):
        proposals = [
            {
                'name': 'good',
                'code': "def compute_weights(n_levels):\n    import numpy as np\n    return np.ones(n_levels) / n_levels",
            },
            {
                'name': 'bad',
                'code': "import os\ndef compute_weights(n_levels):\n    return np.ones(n_levels)",
            },
        ]
        approved, rejected = validate_proposals(proposals, n_levels=10)
        assert len(approved) == 1
        assert approved[0]['name'] == 'good'
        assert 'weights' in approved[0]
        assert len(rejected) == 1
        assert rejected[0]['name'] == 'bad'
        assert 'reason' in rejected[0]


# ============================================================
# Hypothesis Agent Tests
# ============================================================

class TestBuildPrompt:
    def test_basic_prompt(self):
        results = {
            'oos_r2': {
                'scheme_a': {'1': 0.001, '5': 0.0005},
                'scheme_b': {'1': -0.001, '5': -0.002},
            },
            'rankings': {
                '1': [
                    {'scheme': 'scheme_a', 'oos_r2': 0.001},
                    {'scheme': 'scheme_b', 'oos_r2': -0.001},
                ],
            },
        }
        prompt = build_hypothesis_prompt(results, round_num=1)
        assert "Round 1" in prompt
        assert "scheme_a" in prompt
        assert "scheme_b" in prompt

    def test_with_rejected(self):
        results = {'oos_r2': {}, 'rankings': {}}
        rejected = [{'name': 'bad_scheme', 'reason': 'Negative weights'}]
        prompt = build_hypothesis_prompt(results, 2, rejected=rejected)
        assert "Rejected" in prompt
        assert "bad_scheme" in prompt
        assert "Negative weights" in prompt

    def test_with_prior_proposals(self):
        results = {'oos_r2': {}, 'rankings': {}}
        prompt = build_hypothesis_prompt(
            results, 2, prior_proposals=['scheme_x', 'scheme_y']
        )
        assert "scheme_x" in prompt
        assert "scheme_y" in prompt
        assert "duplicate" in prompt.lower()


class TestParseProposals:
    def test_clean_json(self):
        text = json.dumps([{
            "name": "test_scheme",
            "description": "A test scheme",
            "code": "def compute_weights(n_levels):\n    return np.ones(n_levels) / n_levels",
            "basis": "Testing",
        }])
        proposals = parse_proposals(text)
        assert len(proposals) == 1
        assert proposals[0]['name'] == 'test_scheme'

    def test_markdown_wrapped(self):
        inner = json.dumps([{
            "name": "test",
            "description": "desc",
            "code": "def compute_weights(n_levels):\n    return np.ones(n_levels) / n_levels",
            "basis": "test",
        }])
        text = f"```json\n{inner}\n```"
        proposals = parse_proposals(text)
        assert len(proposals) == 1

    def test_multiple_proposals(self):
        text = json.dumps([
            {"name": "a", "description": "d", "code": "c", "basis": "b"},
            {"name": "b", "description": "d", "code": "c", "basis": "b"},
        ])
        proposals = parse_proposals(text)
        assert len(proposals) == 2

    def test_missing_key(self):
        text = json.dumps([{"name": "test", "description": "d"}])
        with pytest.raises(ValueError, match="missing keys"):
            parse_proposals(text)

    def test_no_array(self):
        text = "Here are my thoughts on the matter..."
        with pytest.raises(ValueError, match="No JSON array"):
            parse_proposals(text)


# ============================================================
# Data Agent Tests
# ============================================================

class TestIsDataDependent:
    def test_static(self):
        code = "def compute_weights(n_levels):\n    return np.ones(n_levels) / n_levels"
        assert not _is_data_dependent(code)

    def test_uses_ofi_train(self):
        code = "def compute_weights(n_levels, ofi_train=None):\n    pass"
        assert _is_data_dependent(code)

    def test_uses_returns(self):
        code = "def compute_weights(n_levels, returns_train=None):\n    pass"
        assert _is_data_dependent(code)


class TestMakeWeightFn:
    def test_static_fn(self):
        code = (
            "def compute_weights(n_levels):\n"
            "    import numpy as np\n"
            "    return np.ones(n_levels) / n_levels\n"
        )
        fn = _make_weight_fn(code)
        w = fn(10)
        assert w.shape == (10,)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_data_dep_fn(self):
        code = (
            "def compute_weights(n_levels, ofi_train=None, **kwargs):\n"
            "    import numpy as np\n"
            "    if ofi_train is not None:\n"
            "        v = np.abs(ofi_train).mean(axis=0)\n"
            "        return v / v.sum()\n"
            "    return np.ones(n_levels) / n_levels\n"
        )
        fn = _make_weight_fn(code)
        ofi = np.random.randn(100, 10) * np.arange(1, 11)
        w = fn(10, ofi_train=ofi)
        assert w.shape == (10,)
        assert abs(w.sum() - 1.0) < 1e-10


class TestMergeResults:
    def test_merge(self):
        baseline = {
            'oos_r2': {
                'equal_weight': {'1': -0.001, '5': -0.002},
                'inverse_level': {'1': 0.001, '5': 0.0005},
            },
        }
        new = {
            'oos_r2': {
                'new_scheme': {1: 0.002, 5: 0.001},
            },
            'weights': {
                'new_scheme': {'2016-06-01': [0.5, 0.3, 0.1, 0.05, 0.02, 0.01, 0.01, 0.005, 0.003, 0.002]},
            },
        }
        merged = merge_results(baseline, new)
        assert 'equal_weight' in merged['oos_r2']
        assert 'inverse_level' in merged['oos_r2']
        assert 'new_scheme' in merged['oos_r2']
        assert '1' in merged['rankings']
        r1 = merged['rankings']['1']
        assert r1[0]['scheme'] == 'new_scheme'


# ============================================================
# Orchestrator dry-run test
# ============================================================

class TestDryRunProposals:
    """Validate that the built-in dry-run proposals pass the code validator."""

    def test_all_dry_run_proposals_valid(self):
        from orchestrator import DRY_RUN_PROPOSALS
        approved, rejected = validate_proposals(
            DRY_RUN_PROPOSALS, n_levels=10,
        )
        assert len(rejected) == 0, f"Rejected: {[(r['name'], r['reason']) for r in rejected]}"
        assert len(approved) == len(DRY_RUN_PROPOSALS)

    def test_inverse_level_squared_weights(self):
        from orchestrator import DRY_RUN_PROPOSALS
        proposal = DRY_RUN_PROPOSALS[0]
        ok, w, _ = validate_proposal(proposal, n_levels=10)
        assert ok
        # Should be more concentrated than 1/k
        assert w[0] > 0.5  # level 1 gets > 50% weight

    def test_exp_decay_steep_weights(self):
        from orchestrator import DRY_RUN_PROPOSALS
        proposal = DRY_RUN_PROPOSALS[1]
        ok, w, _ = validate_proposal(proposal, n_levels=10)
        assert ok
        assert w[0] > 0.6  # steep decay, level 1 dominates

    def test_top3_equal_weights(self):
        from orchestrator import DRY_RUN_PROPOSALS
        proposal = DRY_RUN_PROPOSALS[2]
        ok, w, _ = validate_proposal(proposal, n_levels=10)
        assert ok
        assert np.allclose(w[:3], 1.0/3.0)
        assert np.allclose(w[3:], 0.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
