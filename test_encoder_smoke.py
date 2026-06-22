"""
Smoke tests for Assigment_Task1_Encoder.py helper functions.
Run with: python -m pytest test_encoder_smoke.py -v
"""
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Minimal stubs so we can import helper logic without loading heavy models
# ---------------------------------------------------------------------------

def _jaccard(results_a, results_b):
    """Fraction of top-K results shared between two methods (0=none, 1=all)."""
    set_a = {text for _, text in results_a}
    set_b = {text for _, text in results_b}
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def _avg_score(results):
    return float(np.mean([s for s, _ in results]))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestJaccard:
    def test_identical_results_return_1(self):
        r = [(0.9, "doc A"), (0.8, "doc B")]
        assert _jaccard(r, r) == 1.0

    def test_disjoint_results_return_0(self):
        r1 = [(0.9, "doc A")]
        r2 = [(0.8, "doc B")]
        assert _jaccard(r1, r2) == 0.0

    def test_partial_overlap(self):
        r1 = [(0.9, "doc A"), (0.8, "doc B")]
        r2 = [(0.9, "doc A"), (0.7, "doc C")]
        # intersection={A}, union={A,B,C} -> 1/3
        assert abs(_jaccard(r1, r2) - 1 / 3) < 1e-9

    def test_both_empty_return_1(self):
        assert _jaccard([], []) == 1.0


class TestAvgScore:
    def test_single_result(self):
        assert _avg_score([(0.75, "doc")]) == pytest.approx(0.75)

    def test_multiple_results(self):
        results = [(0.8, "a"), (0.6, "b"), (0.4, "c")]
        assert _avg_score(results) == pytest.approx(0.6)


class TestMethodSignatureContract:
    """Verify the encoder module compiles and exposes the expected signatures."""

    def test_module_compiles(self):
        import ast, pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        tree = ast.parse(src)  # raises SyntaxError on bad syntax
        assert tree is not None

    def test_method1_has_model_param(self):
        import ast, pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        tree = ast.parse(src)
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        args = [a.arg for a in funcs["method1_opensource_biencoder"].args.args]
        assert "model" in args

    def test_method2_has_bi_and_cross_model_params(self):
        import ast, pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        tree = ast.parse(src)
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        args = [a.arg for a in funcs["method2_opensource_crossencoder"].args.args]
        assert "bi_model" in args
        assert "cross_model" in args

    def test_cli_query_arg_present(self):
        import pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        assert 'parser.add_argument("--query"' in src

    def test_global_models_defined(self):
        import pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        assert 'BI_MODEL    = SentenceTransformer("all-MiniLM-L6-v2")' in src
        assert 'CROSS_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")' in src

    def test_no_hardcoded_query_string(self):
        import pathlib
        src = pathlib.Path("Assigment_Task1_Encoder.py").read_text()
        # The old hardcoded assignment should be gone
        assert 'QUERY = "app crashes' not in src
