"""A ``Where`` keeps its rows whatever is multiplied, filtered or summed after it.

A ``Where`` is not joined when it is written: the frame is recorded, and the builders rebuild the term from its
Var, Params and frames.  These tests pin the shapes in which a recorded frame could be lost on the way:

* a Param over a dim that the ``Where`` added,
* a second ``Where`` that filters such a dim,
* ``Sum(where=)`` under ``dense_axes``.

The expected cells are written by hand from the frames.  The random expressions at the end are compared with
``expr_oracle``, an evaluator in plain Python.
"""

from __future__ import annotations

import random

import expr_oracle as oracle
import numpy as np
import polars as pl
import pytest

from polar_high import Param, Problem, Sum, WarmProblem, Where, engine
from polar_high.autoscale._coef_walk import CoefWalkRecipe, Reducer, bounded_coefficient_walk

ND = [("n1", "d1"), ("n1", "d2"), ("n2", "d1"), ("n2", "d2")]
NDT = [(n, d, t) for n, d in ND for t in ("t1", "t2")]


def _df(cols: str, rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(cols, pl.String), orient="row")


def _p(cols: str, values: dict, name: str | None = None) -> Param:
    frame = _df(cols, list(values)).with_columns(
        value=pl.Series(list(values.values()), dtype=float)
    )
    return Param(tuple(cols), frame, name=name)


# The data of the hand calculations below.
A = _p("n", {("n1",): 0.5, ("n2",): 4.0})
K = _p("ndt", dict.fromkeys(NDT, 0.9))
T = _p("t", {("t1",): 3.0, ("t2",): 7.0})
ONE = _df("ndt", [("n1", "d1", "t1")])
N1_T = _df("nt", [("n1", "t1"), ("n1", "t2")])
T1 = _df("t", [("t1",)])


def _problem(term, *, dense=False, side="lhs") -> Problem:
    """``term(v) <= 100`` for every (n, d, t), ``v(n, d)``; with ``side="rhs"`` as ``0 <= term(v)``."""
    pb = Problem(dense_axes=("d",) if dense else None)
    v = pb.add_var("v", ("n", "d"), _df("nd", ND), lower=0.0, upper=10.0)
    terms = {"lhs_terms": {"e": term(v)}, "rhs_terms": {"r": 100.0}}
    if side == "rhs":
        terms = {"lhs_terms": {}, "rhs_terms": {"e": term(v)}}
    pb.add_cstr("c", over=_df("ndt", NDT), sense="<=", **terms)
    pb.set_objective(v, sense="max")
    return pb


def _named(cells: dict) -> dict:
    """``{(row label, column label): value}`` of ``{(row, column): value}``."""
    return {("/".join(NDT[r]), "/".join(ND[c])): v for (r, c), v in cells.items() if v != 0.0}


def _compressed(ptr, idx, val) -> dict:
    major = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    out: dict = {}
    for i, j, x in zip(idx, major, val):
        out[(int(i), int(j))] = out.get((int(i), int(j)), 0.0) + float(x)
    return out


def _of_highs(h) -> dict:
    a = h.getLp().a_matrix_
    cells = _compressed(a.start_, a.index_, a.value_)
    return {(r, c): v for (c, r), v in cells.items()} if "Row" in str(a.format_) else cells


def _canonical(pb) -> dict:
    m = pb.canonicalise()
    return _compressed(m.col_ptr, m.row_idx, m.val)


def _solve(**kw):
    quiet = {"output_flag": False}
    return lambda pb: _of_highs(pb.solve(keep_solver=True, options=quiet, **kw).highs)


def _warm(pb) -> dict:
    wp = WarmProblem(pb)
    wp.solve(options={"output_flag": False})
    return _of_highs(wp._h)


class _Cells(Reducer):
    def init(self):
        self.cells = {}

    def update(self, rid_arr, col_id_arr, coef_arr):
        for r, c, v in zip(rid_arr, col_id_arr, coef_arr):
            self.cells[(int(r), int(c))] = self.cells.get((int(r), int(c)), 0.0) + float(v)

    def finalize(self):
        return self.cells


def _walk(pb) -> dict:
    """The cells that the autoscale coefficient walk reads."""
    out: dict = {}
    ((_name, proto, over),) = pb._cstrs
    for term in proto.expr.terms:
        if not CoefWalkRecipe.is_buildable(term):
            pytest.skip("not a term of the coefficient walk")
        (cells,) = bounded_coefficient_walk(
            over,
            CoefWalkRecipe.from_term(term),
            (None, 0, None),
            [_Cells()],
            batch_rows=3,
            dense_axes=pb._dense_axes,
        )
        for k, v in cells.items():
            out[k] = out.get(k, 0.0) + v
    return out


BUILDS = {
    "canonical": _canonical,
    "streaming": _solve(streaming=True),
    "one_shot": _solve(streaming=False),
    "save_memory": _solve(save_memory=True),
    "warm": _warm,
    "coef_walk": _walk,
}

SHAPES = {
    # One row of ONE: v(n1,d1) in (n1,d1,t1), 0.5 * 0.9.
    "param_after": (
        lambda v: Where(v * A, ONE) * K,
        {("n1/d1/t1", "n1/d1"): 0.45},
    ),
    "param_before": (
        lambda v: Where(v * A * K, ONE),
        {("n1/d1/t1", "n1/d1"): 0.45},
    ),
    # 0.5 / 0.25 = 2.
    "divide": (
        lambda v: Where(v * A, ONE) / _p("ndt", dict.fromkeys(NDT, 0.25)),
        {("n1/d1/t1", "n1/d1"): 2.0},
    ),
    # The Param has only the added dim: -(2 * 0.5 * 3).
    "only_added_dim_negated": (
        lambda v: -(Where(v * 2.0 * A, ONE) * T),
        {("n1/d1/t1", "n1/d1"): -3.0},
    ),
    # Both Params after the Where: 0.9 * 3.
    "two_params_after": (
        lambda v: Where(v, ONE) * K * T,
        {("n1/d1/t1", "n1/d1"): 2.7},
    ),
    # A composite and a scalar Param count too: 0.5 * 0.9 * 2.
    "composite_param": (
        lambda v: Where(v, ONE) * (A * K * Param.scalar(2.0)),
        {("n1/d1/t1", "n1/d1"): 0.9},
    ),
    # The first Where gives n1 the rows t1 and t2, the second keeps t1: 0.5 * 2.
    "filter_on_added_dim": (
        lambda v: Where(Where(v * A * 2.0, N1_T), T1),
        {("n1/d1/t1", "n1/d1"): 1.0, ("n1/d2/t1", "n1/d2"): 1.0},
    ),
    # 0.5 * 2 for d1 and 0.5 * 6 for d2.
    "filter_on_added_dim_two_params": (
        lambda v: Where(Where(v * A * _p("d", {("d1",): 2.0, ("d2",): 6.0}), N1_T), T1),
        {("n1/d1/t1", "n1/d1"): 1.0, ("n1/d2/t1", "n1/d2"): 3.0},
    ),
    # Two frames, the Param on both added dims, g summed away: 0.5 * (3 + 5).
    "two_wheres_param_on_both": (
        lambda v: Sum(
            Where(Where(v * A, ONE), _df("tg", [("t1", "g1"), ("t1", "g2"), ("t2", "g1")]))
            * _p("tg", {("t1", "g1"): 3.0, ("t1", "g2"): 5.0, ("t2", "g1"): 11.0}),
            over="g",
        ),
        {("n1/d1/t1", "n1/d1"): 4.0},
    ),
    # A frame that adds t and g, a Param on t only: one g, 0.5 * 3.
    "two_added_dims_param_on_one": (
        lambda v: Sum(Where(v * A, _df("ndtg", [("n1", "d1", "t1", "g1")])) * T, over="g"),
        {("n1/d1/t1", "n1/d1"): 1.5},
    ),
    # A frame without a common dim: v(n1,d) in t1 only, 0.5 * 3.
    "frame_without_common_dim": (
        lambda v: Where(v * _p("n", {("n1",): 0.5}), T1) * T,
        {("n1/d1/t1", "n1/d1"): 1.5, ("n1/d2/t1", "n1/d2"): 1.5},
    ),
    # A sum of terms, the second without t: 0.5 * 0.5 * 0.9 in one row, -(4 * 0.9) in both rows of (n2,d1).
    "sum_of_terms": (
        lambda v: (Where(v * A, ONE) - Where(v, _df("nd", [("n2", "d1")]))) * A * K,
        {
            ("n1/d1/t1", "n1/d1"): 0.225,
            ("n2/d1/t1", "n2/d1"): -3.6,
            ("n2/d1/t2", "n2/d1"): -3.6,
        },
    ),
    # Sum over d of the one filtered row: v(n1,d1) in the two rows (n1,*,t1).
    "sum_around": (
        lambda v: Sum(Where(v * A, ONE) * K, over="d"),
        {("n1/d1/t1", "n1/d1"): 0.45, ("n1/d2/t1", "n1/d1"): 0.45},
    ),
    # Sum(where=): only n1's columns, 0.5, in every row with the column's d.
    "sum_where": (
        lambda v: Sum(v * A, over="n", where=_df("n", [("n1",)])),
        {("/".join(row), f"n1/{row[1]}"): 0.5 for row in NDT},
    ),
    # Sum(where=) on a dim that a Where added: (n1,g1) stays, (n1,g2) and (n2,g2) go.
    "sum_where_on_added_dim": (
        lambda v: Sum(
            Where(v * A, _df("ng", [("n1", "g1"), ("n1", "g2"), ("n2", "g2")])),
            over="g",
            where=_df("g", [("g1",)]),
        ),
        {(f"n1/{d}/{t}", f"n1/{d}"): 0.5 for d in ("d1", "d2") for t in ("t1", "t2")},
    ),
    # The Sum adds 0.5 for g1 and for g2; then n1 gets t1 and t2, and t2 is filtered away.
    "map_and_filter_after_sum": (
        lambda v: Where(Where(Sum(Where(v * A, _df("g", [("g1",), ("g2",)])), over="g"), N1_T), T1),
        {("n1/d1/t1", "n1/d1"): 1.0, ("n1/d2/t1", "n1/d2"): 1.0},
    ),
}


@pytest.fixture(params=[True, False], ids=["pushdown", "no_pushdown"])
def pushdown(request, monkeypatch):
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")
    if request.param:
        monkeypatch.delenv("POLAR_HIGH_DISABLE_WHERE_PUSHDOWN", raising=False)
    else:
        monkeypatch.setenv("POLAR_HIGH_DISABLE_WHERE_PUSHDOWN", "1")


@pytest.mark.parametrize("dense", [False, True], ids=["plain", "dense_axes"])
@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_cells_by_hand(pushdown, shape, build, dense):
    term, want = SHAPES[shape]
    assert _named(BUILDS[build](_problem(term, dense=dense))) == pytest.approx(want)


@pytest.mark.parametrize("shape", ["param_after", "filter_on_added_dim_two_params"])
def test_cells_in_a_written_mps(shape, tmp_path):
    import highspy

    term, want = SHAPES[shape]
    _problem(term).write_mps(tmp_path / "m.mps")
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(tmp_path / "m.mps"))
    assert _named(_of_highs(h)) == pytest.approx(want)


def test_term_on_the_right_side():
    """``0 <= Where(...) * k`` moves the term to the left with the opposite sign, in its one row."""
    got = _named(_canonical(_problem(SHAPES["param_after"][0], side="rhs")))
    assert got == pytest.approx({("n1/d1/t1", "n1/d1"): -0.45})


def test_sum_over_a_dim_of_the_constraint(monkeypatch):
    """The Sum is over all n, also over n1 that the constraint has no row for: 0.5 and 4 in the row of d1."""
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")
    pb = Problem(dense_axes=("d",))
    v = pb.add_var("v", ("n", "d"), _df("nd", ND))
    over = _df("nd", [("n2", "d1")])
    pb.add_cstr("c", over=over, sense="<=", lhs_terms={"e": Sum(v * A, over="n")}, rhs_terms={})
    # Columns (n1,d1), (n1,d2), (n2,d1), (n2,d2).
    assert _canonical(pb) == pytest.approx({(0, 0): 0.5, (0, 2): 4.0})


def test_objective_term():
    """The cost of v(n1,d1) is 0.5 * 0.9; the other columns have none."""
    pb = _problem(lambda v: v * 1.0)
    pb.set_objective(Where(pb._vars["v"] * A, ONE) * K, sense="max")
    assert pb.canonicalise().col_obj.tolist() == pytest.approx([0.45, 0.0, 0.0, 0.0])


def test_update_param_of_a_warm_problem():
    """k goes from 0.9 to 2 (t1) and 3 (t2): only the cell in (n1,d1,t1) is there to change, to 0.5 * 2."""
    k = _p("ndt", dict.fromkeys(NDT, 0.9), name="k")
    wp = WarmProblem(_problem(lambda v: Where(v * A, ONE) * k))
    wp.declare_mutable("k")
    wp.solve(options={"output_flag": False})
    wp.update_param("k", _p("ndt", {key: 2.0 if key[2] == "t1" else 3.0 for key in NDT}))
    assert _named(_of_highs(wp._h)) == pytest.approx({("n1/d1/t1", "n1/d1"): 1.0})


def test_pushdown_stays_on(monkeypatch):
    """The term is still rebuilt from its leaves, and the frame is joined before the Param that has only
    the added dim: joining the Param first would be a cross join."""
    plans = []
    real = engine._build_lhs_pruned_plan

    def spy(*args, **kw):
        plan = real(*args, **kw)
        plans.append(plan.explain(optimized=False))
        return plan

    monkeypatch.setattr(engine, "_build_lhs_pruned_plan", spy)
    cells = _canonical(_problem(lambda v: Where(v * A, ONE) * T))
    assert _named(cells) == pytest.approx({("n1/d1/t1", "n1/d1"): 1.5})
    assert len(plans) == 1
    assert "CROSS JOIN" not in plans[0]


@pytest.mark.parametrize("dense", [False, True], ids=["plain", "dense_axes"])
def test_random_expressions(pushdown, dense):
    """80 expressions of Params, Wheres, Sums, signs and sums of terms, seeds 0 to 79."""
    wrong = []
    for seed in range(80):
        rng = random.Random(seed)
        data = oracle.Data(rng, sparse=True)
        prog = oracle.random_program(rng)
        over = oracle.random_rows(rng)
        want = oracle.expected_cells(prog, data, over)
        pb = Problem(dense_axes=("t",) if dense else None)
        term = oracle.build(prog, oracle.add_vars(pb, data))
        pb.add_cstr(
            "c",
            over=oracle._frame(oracle.DIMS, over),
            sense="<=",
            lhs_terms={"e": term},
            rhs_terms={"r": 100.0},
        )
        got = {k: v for k, v in _canonical(pb).items() if abs(v) > 1e-9}
        if got != pytest.approx(want, rel=1e-9):
            wrong.append((seed, prog))
    assert not wrong, f"{len(wrong)} expressions, the first: {wrong[0]}"
