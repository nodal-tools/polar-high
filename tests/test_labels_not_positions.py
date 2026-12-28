"""Values reach the LP by their labels, never by their position in a frame.

With ``dense_axes`` the block builders lay a Param on the dense axes over the Var row by row, and a warm update
writes a Param that is in the row order of the constraint without a join.  Both are right only when the labels
are the same, row by row.  Here the Param's steps are the same, reordered, shifted, fewer or more than the Var's
(or the constraint's), with the row counts equal wherever they can be, so only the labels tell the cases apart.

Expected values are written by hand; the random expressions are compared with ``expr_oracle``.
"""

from __future__ import annotations

import random

import expr_oracle as oracle
import polars as pl
import pytest
from lp_builds import BUILDS, canonical, of_highs

from polar_high import Param, Problem, Sum, WarmProblem
from polar_high.autoscale import ScalingConfig
from polar_high.autoscale._coef_walk import CoefWalkRecipe, bounded_coefficient_walk
from polar_high.autoscale._ranges import _ranges_via_streaming

QUIET = {"output_flag": False}
STEPS = ("t1", "t2", "t3")
NT = [(n, t) for n in ("n1", "n2") for t in STEPS]


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch):
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")


def _df(cols: str, rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(cols, pl.String), orient="row")


def _p(cols: str, values: dict, name: str | None = None) -> Param:
    frame = _df(cols, list(values)).with_columns(
        value=pl.Series(list(values.values()), dtype=float)
    )
    return Param(tuple(cols), frame, name=name)


def _t(steps, name=None) -> Param:
    """A Param over t with the value 10 * (number of the step), rows in the given order."""
    return _p("t", {(s,): 10.0 * int(s[1]) for s in steps}, name)


# The Param's steps, and the steps of the Var (t1, t2, t3) that get a value.
SETS = {
    "same": (("t1", "t2", "t3"), {"t1": 10.0, "t2": 20.0, "t3": 30.0}),
    "reordered": (("t3", "t1", "t2"), {"t1": 10.0, "t2": 20.0, "t3": 30.0}),
    "shifted": (("t2", "t3", "t4"), {"t2": 20.0, "t3": 30.0}),
    "none_in_common": (("t4", "t5", "t6"), {}),
    "subset": (("t1", "t3"), {"t1": 10.0, "t3": 30.0}),
    "superset": (("t1", "t2", "t3", "t4"), {"t1": 10.0, "t2": 20.0, "t3": 30.0}),
}


def _problem(term, over=NT, dense=True) -> Problem:
    pb = Problem(dense_axes=("t",) if dense else None)
    v = pb.add_var("v", ("n", "t"), _df("nt", NT), lower=0.0, upper=10.0)
    over = _df("nt", over)
    pb.add_cstr("c", over=over, sense="<=", lhs_terms={"e": term(v)}, rhs_terms={"r": 100.0})
    pb.set_objective(v, sense="max")
    return pb


@pytest.mark.parametrize("dense", [True, False], ids=["dense_axes", "plain"])
@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("steps", SETS)
def test_var_times_param(steps, build, dense):
    """Row and column (n, t) with the Param's value of t; no cell where the Param has no t."""
    param, want = SETS[steps]
    got = BUILDS[build](_problem(lambda v: v * _t(param), dense=dense))
    assert got == {(i, i): want[t] for i, (_, t) in enumerate(NT) if t in want}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("steps", SETS)
def test_sum_of_var_times_param(steps, build):
    """Sum over n: the row (n, t) has the columns (n1, t) and (n2, t)."""
    param, want = SETS[steps]
    got = BUILDS[build](_problem(lambda v: Sum(v * _t(param), over="n")))
    assert got == {
        (i, j): want[t]
        for i, (_, t) in enumerate(NT)
        for j, (_, t2) in enumerate(NT)
        if t == t2 and t in want
    }


@pytest.mark.parametrize("build", BUILDS)
def test_constraint_on_some_steps(build):
    """The constraint has t2 only, the Param t3 only: one step each, and no cell."""
    assert (
        BUILDS[build](_problem(lambda v: v * _t(["t3"]), over=[("n1", "t2"), ("n2", "t2")])) == {}
    )


@pytest.mark.parametrize("build", BUILDS)
def test_two_dense_axes(build):
    """A Param over (d, t): (d1,t2) is not the Var's (d2,t1), although both frames have three rows."""
    pb = Problem(dense_axes=("d", "t"))
    idx = _df("dt", [("d1", "t1"), ("d2", "t1"), ("d2", "t2")])
    v = pb.add_var("v", ("d", "t"), idx, lower=0.0, upper=10.0)
    k = _p("dt", {("d1", "t1"): 2.0, ("d1", "t2"): 3.0, ("d2", "t2"): 5.0})
    pb.add_cstr("c", over=idx, sense="<=", lhs_terms={"e": v * k}, rhs_terms={"r": 1.0})
    pb.set_objective(v, sense="max")
    assert BUILDS[build](pb) == {(0, 0): 2.0, (2, 2): 5.0}


ENUM = pl.Enum(["t9", "t10"])


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize(
    "var_type, param_type",
    [(ENUM, pl.String), (pl.String, ENUM), (ENUM, ENUM), (pl.String, pl.String)],
)
def test_same_labels_in_another_order(build, var_type, param_type):
    """The Enum has t9 before t10, strings sort t10 before t9: the frames have the same labels and the
    same number of rows, each in the order of its own type."""
    var_steps = ["t9", "t10"] if var_type == ENUM else ["t10", "t9"]
    param_steps = ["t9", "t10"] if param_type == ENUM else ["t10", "t9"]
    value = {"t9": 9.0, "t10": 10.0}
    pb = Problem(dense_axes=("t",))
    rows = [(n, t) for n in ("n1", "n2") for t in var_steps]
    idx = _df("nt", rows).cast({"t": var_type})
    v = pb.add_var("v", ("n", "t"), idx, lower=0.0, upper=10.0)
    k = pl.DataFrame({"t": param_steps, "value": [value[t] for t in param_steps]})
    k = Param(("t",), k.cast({"t": param_type}))
    pb.add_cstr("c", over=idx, sense="<=", lhs_terms={"e": v * k}, rhs_terms={"r": 1.0})
    pb.set_objective(v, sense="max")
    assert BUILDS[build](pb) == {(i, i): value[t] for i, (_, t) in enumerate(rows)}


def test_repeated_key_in_a_grid():
    """(a,t1) twice, (b,t1), (b,t2): four rows, two n and two t, but not two full blocks."""
    pb = Problem(dense_axes=("t",))
    v = pb.add_var("v", ("n", "t"), _df("nt", [("a", "t1"), ("a", "t1"), ("b", "t1"), ("b", "t2")]))
    over = _df("nt", [("a", "t1"), ("b", "t1"), ("b", "t2")])
    pb.add_cstr(
        "c", over=over, sense="<=", lhs_terms={"e": v * _t(("t1", "t2"))}, rhs_terms={"r": 1.0}
    )
    assert canonical(pb) == {(0, 0): 10.0, (0, 1): 10.0, (1, 2): 10.0, (2, 3): 20.0}


# ---- the readers of the autoscaler ----------------------------------- #


def _side_vectors(pb: Problem) -> None:
    """Row and column factors of 1: the readers then take their production branch."""
    import numpy as np

    pb._layer2_row_factor = np.ones(len(NT))
    pb._layer2_col_factor = np.ones(len(NT))


@pytest.mark.parametrize("steps", ["same", "reordered", "shifted", "subset", "superset"])
def test_ranges_of_rhs_and_objective(steps):
    """Smallest and largest |value| of the RHS k(t) * 2 and of the cost k(t) * 3 over the steps of the LP."""
    param, want = SETS[steps]
    pb = Problem(dense_axes=("t",))
    v = pb.add_var("v", ("n", "t"), _df("nt", NT), lower=0.0, upper=10.0)
    rhs = _t(param) * _p("n", {("n1",): 2.0, ("n2",): 2.0})
    pb.add_cstr("c", over=_df("nt", NT), sense="<=", lhs_terms={"v": v}, rhs_terms={"r": rhs})
    pb.set_objective(v * _t(param) * _p("n", {("n1",): 3.0, ("n2",): 3.0}), sense="max")
    _side_vectors(pb)
    report = _ranges_via_streaming(pb, ScalingConfig())
    assert report.rhs == (2.0 * min(want.values()), 2.0 * max(want.values()))
    assert report.cost == (3.0 * min(want.values()), 3.0 * max(want.values()))


@pytest.mark.parametrize("batch_rows", [1, 3, 100])
@pytest.mark.parametrize("steps", SETS)
def test_walk_of_a_rhs(steps, batch_rows):
    """The right side k(t) * 2 per row; 0 where the Param has no t."""
    from lp_builds import Cells

    param, want = SETS[steps]
    rhs = _t(param) * _p("n", {("n1",): 2.0, ("n2",): 2.0})
    (cells,) = bounded_coefficient_walk(
        _df("nt", NT),
        CoefWalkRecipe.from_rhs_chain(rhs),
        (None, 0, None),
        [Cells()],
        batch_rows=batch_rows,
        dense_axes=("t",),
    )
    assert cells == {(i, -1): 2.0 * want.get(t, 0.0) for i, (_, t) in enumerate(NT)}


# ---- WarmProblem ------------------------------------------------------ #


@pytest.mark.parametrize("steps", SETS)
def test_update_param(steps):
    """k starts on t2, t3, t4: only t2 and t3 have cells.  An update sets those, 0 where it has no value."""
    param, want = SETS[steps]
    wp = WarmProblem(_problem(lambda v: v * _t(["t2", "t3", "t4"], name="k")))
    wp.declare_mutable("k")
    wp.solve(options=QUIET)
    wp.update_param("k", _t(param))
    got = {k: v for k, v in of_highs(wp._h).items() if v != 0.0}
    assert got == {(i, i): want[t] for i, (_, t) in enumerate(NT) if t in want and t != "t1"}


def test_later_rhs_and_cost_updates():
    """Every update is matched by its own labels, whatever the update before it looked like."""
    pb = Problem()
    idx = _df("t", [(s,) for s in STEPS])
    v = pb.add_var("v", ("t",), idx, lower=0.0, upper=10.0)
    pb.add_cstr("c", over=idx, sense="<=", lhs_terms={"v": v}, rhs_terms={"r": 1.0})
    pb.set_objective(v, sense="max")
    wp = WarmProblem(pb)
    wp.solve(options=QUIET)
    for steps in ("same", "reordered", "shifted", "same", "none_in_common"):
        param, want = SETS[steps]
        wp.update_rhs("c", _t(param))
        wp.update_obj_coef("v", _t(param))
        lp = wp._h.getLp()
        assert list(lp.row_upper_) == [want.get(s, 0.0) for s in STEPS], steps
        assert list(lp.col_cost_) == [want.get(s, 0.0) for s in STEPS], steps


# ---- random expressions ----------------------------------------------- #


def _dense_param(rng, dims) -> tuple:
    """A Param over ``dims`` whose steps are the grid's own, reordered, shifted, a subset or a superset."""
    steps = {
        "same": ["t1", "t2", "t3"],
        "shifted": ["t2", "t3", "t4"],
        "subset": rng.sample(["t1", "t2", "t3"], rng.randint(1, 2)),
        "superset": ["t0", "t1", "t2", "t3"],
    }[rng.choice(("same", "shifted", "subset", "superset"))]
    rows = [{**r, "t": t} for r in oracle._grid(dims[:-1]) for t in steps]
    if rng.random() < 0.5:
        rng.shuffle(rows)
    return ("leaf", dims, [(r, rng.choice((0.5, 2.0, 3.0, 7.0))) for r in rows])


def _random_program(rng, dense_dims) -> tuple:
    prog = ("var", rng.choice(("v3", "v4")) if dense_dims == ("t",) else "v4")
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(("mul", "mul", "mul", "div", "neg"))
        prog = (kind, prog) if kind == "neg" else (kind, prog, _dense_param(rng, dense_dims))
    if rng.random() < 0.4:
        prog = ("sum", prog, (rng.choice("nd"),), None)
    if rng.random() < 0.3:
        prog = ("mul", prog, _dense_param(rng, dense_dims))
    return prog


@pytest.mark.parametrize("dense_dims", [("t",), ("d", "t")], ids=["t", "dt"])
@pytest.mark.parametrize(
    "build, seeds",
    [("canonical", 100), ("coef_walk", 100)]
    + [(b, 15) for b in BUILDS if b not in ("canonical", "coef_walk")],
)
def test_random_expressions(build, seeds, dense_dims):
    """Products of Params on the dense axes, some summed, in constraints on some of the rows."""
    for seed in range(seeds):
        rng = random.Random(seed)
        data = oracle.Data(rng, sparse=seed % 2 == 0)
        prog = _random_program(rng, dense_dims)
        # Whole steps go missing, so that the Var's grid stays complete.
        steps = rng.sample(STEPS, rng.randint(1, 3))
        over = [r for r in oracle._grid(oracle.DIMS) if r["t"] in steps]
        pb = Problem(dense_axes=dense_dims)
        term = oracle.build(prog, oracle.add_vars(pb, data))
        pb.add_cstr(
            "c",
            over=oracle._frame(oracle.DIMS, over),
            sense="<=",
            lhs_terms={"e": term},
            rhs_terms={"r": 100.0},
        )
        want = oracle.expected_cells(prog, data, over)
        got = {k: v for k, v in BUILDS[build](pb).items() if abs(v) > 1e-9}
        assert got == pytest.approx(want, rel=1e-9), (seed, prog)
