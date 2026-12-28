"""``Solution.dual`` / ``reduced_cost`` where the LP rows come from a ``Where``, a dense axis or a warm update.

``y`` covers any row at cost 5, so the dual of a row is the cost of its cheapest cover.  A cell on a wrong row or
with a value of another label would change the duals written here by hand.
"""

from __future__ import annotations

import highspy
import numpy as np
import polars as pl
import pytest

import polar_high as ph

QUIET = {"output_flag": False}


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch):
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")


def _df(cols: str, rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(cols, pl.String), orient="row")


def _p(cols: str, values: dict, name: str | None = None) -> ph.Param:
    frame = _df(cols, list(values)).with_columns(
        value=pl.Series(list(values.values()), dtype=float)
    )
    return ph.Param(tuple(cols), frame, name=name)


def _from_file(p: ph.Problem, tmp_path) -> ph.Solution:
    index = p.cstr_index()
    path = tmp_path / "lp.mps"
    p.write_mps(str(path), release=True, emit_names=False)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    h.run()
    s = h.getSolution()
    return ph.Solution(
        optimal=True,
        obj=h.getObjectiveValue(),
        col_value=np.asarray(s.col_value),
        row_dual=np.asarray(s.row_dual),
        col_dual=np.asarray(s.col_dual),
        col_names=[],
        row_names=[],
        vars=dict(p._vars),
        constraints=index,
    )


SOLVES = {
    "streaming": lambda p, _dir: p.solve(options=QUIET),
    "one_shot": lambda p, _dir: p.solve(options=QUIET, streaming=False),
    "save_memory": lambda p, _dir: p.solve(options=QUIET, save_memory=True),
    "warm": lambda p, _dir: ph.WarmProblem(p).solve(options=QUIET),
    "from_file": _from_file,
}


def _by_label(frame: pl.DataFrame) -> dict:
    return {"/".join(row[:-1]): pytest.approx(row[-1], abs=1e-9) for row in frame.iter_rows()}


@pytest.mark.parametrize("dense", [False, True], ids=["plain", "dense_axes"])
@pytest.mark.parametrize("solve", SOLVES)
def test_param_after_a_where_that_adds_a_dim(solve, dense, tmp_path) -> None:
    """min 3 x(n) + 5 y(n,t);  need(n,t):  Where(x * 0.5, {(n1,t1)}) * k(t) + y >= 10,  k = 2, 4.

    x(n1) stands in (n1,t1) only, with 0.5 * 2 = 1: dual 3 there, 5 (from y) elsewhere.  Objective 30 + 150.
    Reduced costs: x(n1) 0; x(n2) stands in no row, 3; y(n1,t1) 5 - 3 = 2.
    """
    nt = [(n, t) for n in ("n1", "n2") for t in ("t1", "t2")]
    p = ph.Problem(dense_axes=("t",) if dense else None)
    x = p.add_var("x", ("n",), _df("n", [("n1",), ("n2",)]))
    y = p.add_var("y", ("n", "t"), _df("nt", nt))
    half = _p("n", {("n1",): 0.5, ("n2",): 0.5})
    k = _p("t", {("t1",): 2.0, ("t2",): 4.0})
    p.add_cstr("none", over=_df("n", []), sense=">=", lhs_terms={"x": x}, rhs_terms={"r": 1.0})
    p.add_cstr(
        "need",
        over=_df("nt", nt),
        sense=">=",
        lhs_terms={"x": ph.Where(x * half, _df("nt", [("n1", "t1")])) * k, "y": y},
        rhs_terms={"r": 10.0},
    )
    p.set_objective(ph.Sum(x * 3.0) + ph.Sum(y * 5.0))
    sol = SOLVES[solve](p, tmp_path)
    assert sol.obj == pytest.approx(180.0, abs=1e-9)
    assert _by_label(sol.dual("need")) == {"n1/t1": 3.0, "n1/t2": 5.0, "n2/t1": 5.0, "n2/t2": 5.0}
    assert sol.dual("none").height == 0
    assert _by_label(sol.reduced_cost("x")) == {"n1": 0.0, "n2": 3.0}
    assert _by_label(sol.reduced_cost("y")) == {
        "n1/t1": 2.0,
        "n1/t2": 0.0,
        "n2/t1": 0.0,
        "n2/t2": 0.0,
    }


STEPS = ["t1", "t2", "t3"]
NT = [(n, t) for n in ("n1", "n2") for t in STEPS]


def _dense_problem() -> ph.Problem:
    """min 4 v(n,t) + 5 y(n,t) + 6 w(n1,t) + 4 w(n2,t)

    need(n,t):  v * p(t) + y >= 10          p on t2, t3, t4 = 2, 4, 8: as many steps as v, one other
    tot(n1,t):  Sum(w * c(n), over n) >= 10   c = 1, 2: the rows have the dim n, and only n1
    cap(n):     Sum(v * q(t), over t) <= 1000  slack
    """
    p = ph.Problem(dense_axes=("t",))
    index = _df("nt", NT)
    v, y, w = (p.add_var(name, ("n", "t"), index) for name in "vyw")
    steps = _p("t", {("t2",): 2.0, ("t3",): 4.0, ("t4",): 8.0}, "p")
    q = _p("t", {("t1",): 1.0, ("t2",): 2.0, ("t3",): 3.0}, "q")
    c = _p("n", {("n1",): 1.0, ("n2",): 2.0})
    ten = {"r": 10.0}
    p.add_cstr("need", over=index, sense=">=", lhs_terms={"v": v * steps, "y": y}, rhs_terms=ten)
    p.add_cstr(
        "tot",
        over=_df("nt", NT[:3]),
        sense=">=",
        lhs_terms={"w": ph.Sum(w * c, over="n")},
        rhs_terms=ten,
    )
    p.add_cstr(
        "cap",
        over=_df("n", [("n1",), ("n2",)]),
        sense="<=",
        lhs_terms={"v": ph.Sum(v * q, over="t")},
        rhs_terms={"r": 1000.0},
    )
    w_cost = _p("n", {("n1",): 6.0, ("n2",): 4.0})
    p.set_objective(ph.Sum(v * 4.0) + ph.Sum(y * 5.0) + ph.Sum(w * w_cost))
    return p


def _check_dense(sol: ph.Solution, need: dict[str, float]) -> None:
    """The dual of ``need`` per step: 5 without a coefficient, else 4 / p.  v is not used where it has no
    coefficient (reduced cost 4), y has 5 minus the dual.  ``tot`` is met by w(n2) at 4 / 2 = 2: reduced cost
    0 for w(n2) and 6 - 2 = 4 for w(n1)."""
    nodes = ("n1", "n2")
    assert _by_label(sol.dual("need")) == {f"{n}/{t}": need[t] for n in nodes for t in STEPS}
    assert _by_label(sol.dual("tot")) == dict.fromkeys(["n1/t1", "n1/t2", "n1/t3"], 2.0)
    assert _by_label(sol.dual("cap")) == {"n1": 0.0, "n2": 0.0}
    v = {"t1": 4.0, "t2": 0.0, "t3": 0.0}
    assert _by_label(sol.reduced_cost("v")) == {f"{n}/{t}": v[t] for n in nodes for t in STEPS}
    assert _by_label(sol.reduced_cost("y")) == {
        f"{n}/{t}": 5.0 - need[t] for n in nodes for t in STEPS
    }
    w = {"n1": 4.0, "n2": 0.0}
    assert _by_label(sol.reduced_cost("w")) == {f"{n}/{t}": w[n] for n in nodes for t in STEPS}


@pytest.mark.parametrize("solve", SOLVES)
def test_param_with_other_steps_and_a_sum_over_a_row_dim(solve, tmp_path) -> None:
    """Objective: need 10 * (5 + 2 + 1) for two nodes, tot 10 * 2 for three steps: 160 + 60."""
    sol = SOLVES[solve](_dense_problem(), tmp_path)
    assert sol.obj == pytest.approx(220.0, abs=1e-9)
    _check_dense(sol, {"t1": 5.0, "t2": 2.0, "t3": 1.0})


def test_warm_updates_keep_the_index_of_the_duals() -> None:
    wp = ph.WarmProblem(_dense_problem())
    wp.declare_mutable("p", "q")
    first = wp.solve(options=QUIET)
    before = {"t1": 5.0, "t2": 2.0, "t3": 1.0}
    _check_dense(first, before)

    # An RHS in another order: 20, 30, 40 for t1, t2, t3; need gives 2 * (20*5 + 30*2 + 40*1) = 400, tot 60.
    wp.update_rhs("need", _p("t", {("t3",): 40.0, ("t1",): 20.0, ("t2",): 30.0}))
    sol = wp.solve()
    assert sol.obj == pytest.approx(460.0, abs=1e-9)
    _check_dense(sol, before)

    # A Sum runs over the dim of q: refused, and the LP stays as it is.
    with pytest.raises(ValueError, match="Rebuild the Problem"):
        wp.update_param("q", _p("t", {("t1",): 9.0, ("t2",): 9.0, ("t3",): 9.0}, "q"))
    _check_dense(wp.solve(), before)

    # p = 4, 2 for t2, t3, given in another order: 4 / 4 = 1 and 4 / 2 = 2.
    wp.update_param("p", _p("t", {("t3",): 2.0, ("t2",): 4.0}, "p"))
    first.release_frames()
    _check_dense(wp.solve(), {"t1": 5.0, "t2": 1.0, "t3": 2.0})
