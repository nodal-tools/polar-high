"""``WarmProblem.update_param`` of a Param whose labels a ``Lag`` moved or a ``Sum`` took away.

``Lag(v * k, lag, "t", "tp")`` puts ``v[tp] * k[tp]`` in the row of ``t``.  The expected cells are written by
hand, and random expressions are compared with a fresh build with the new values.  An update that cannot know
the new coefficient raises and changes nothing.
"""

from __future__ import annotations

import random

import expr_oracle as oracle
import polars as pl
import pytest
from lp_builds import of_highs

from polar_high import Lag, Param, Problem, Sum, WarmProblem, Where

QUIET = {"output_flag": False}
DT = [(d, t) for d in ("d1", "d2") for t in ("t1", "t2", "t3")]


def _df(cols, rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(cols, pl.String), orient="row")


def _k(values: dict, dims=("t",)) -> Param:
    frame = _df(dims, list(values)).with_columns(
        value=pl.Series(list(values.values()), dtype=float)
    )
    return Param(tuple(dims), frame, name="k")


OLD = _k({("t1",): 2.0, ("t2",): 3.0, ("t3",): 5.0})
# Not a multiple of the old values: a factor taken from the wrong step would hide in one.
NEW = _k({("t1",): 7.0, ("t2",): 11.0, ("t3",): 13.0})
# The step before, the last one for t1.
CYCLE = _df(["t", "tp"], [("t1", "t3"), ("t2", "t1"), ("t3", "t2")])


def _warm(term, k, rows=DT) -> WarmProblem:
    """``term(v, k) <= 1`` for the (d, t) of ``rows``, ``v(d, t)``."""
    pb = Problem()
    v = pb.add_var("v", ("d", "t"), _df("dt", DT), upper=1.0)
    lhs = {"e": term(v, k)}
    pb.add_cstr("c", over=_df("dt", rows), sense="<=", lhs_terms=lhs, rhs_terms={"r": 1.0})
    pb.set_objective(v, sense="max")
    wp = WarmProblem(pb)
    wp.declare_mutable("k")
    wp.solve(options=QUIET)
    return wp


def _cells(wp) -> dict:
    return {(DT[r], DT[c]): v for (r, c), v in of_highs(wp._h).items() if v != 0.0}


def _updated(term, new=NEW) -> dict:
    wp = _warm(term, OLD)
    wp.update_param("k", new)
    return _cells(wp)


BEFORE = {"t1": "t3", "t2": "t1", "t3": "t2"}
VALUE = {"t1": 7.0, "t2": 11.0, "t3": 13.0}


def test_value_of_the_step_before():
    got = _updated(lambda v, k: Lag(v * k, CYCLE, "t", "tp"))
    assert got == pytest.approx({((d, t), (d, BEFORE[t])): VALUE[BEFORE[t]] for d, t in DT})


def test_state_change():
    """k in both terms of v[t] k[t] - v[tp] k[tp]."""
    got = _updated(lambda v, k: v * k - Lag(v * k, CYCLE, "t", "tp"))
    want = {((d, t), (d, t)): VALUE[t] for d, t in DT}
    want |= {((d, t), (d, BEFORE[t])): -VALUE[BEFORE[t]] for d, t in DT}
    assert got == pytest.approx(want)


def test_param_after_the_lag():
    """The Param has the step of the row, not of the column."""
    got = _updated(lambda v, k: Lag(v, CYCLE, "t", "tp") * k)
    assert got == pytest.approx({((d, t), (d, BEFORE[t])): VALUE[t] for d, t in DT})


def test_divided_and_lagged_twice():
    """Two steps back: t1 <- t2, t2 <- t3, t3 <- t1; the coefficient is 6 / k."""
    got = _updated(lambda v, k: Lag(Lag((v * 6.0) / k, CYCLE, "t", "tp"), CYCLE, "t", "tp"))
    two = {"t1": "t2", "t2": "t3", "t3": "t1"}
    assert got == pytest.approx({((d, t), (d, two[t])): 6.0 / VALUE[two[t]] for d, t in DT})


def test_another_step_in_each_period():
    """In d1 every step looks at t1, in d2 at t3."""
    lag = _df(["d", "t", "tp"], [(d, t, "t1" if d == "d1" else "t3") for d, t in DT])
    got = _updated(lambda v, k: Lag(v * k, lag, "t", "tp"))
    want = {(("d1", t), ("d1", "t1")): 7.0 for t in BEFORE}
    want |= {(("d2", t), ("d2", "t3")): 13.0 for t in BEFORE}
    assert got == pytest.approx(want)


def test_period_summed_away():
    """The same step before in both periods: the sum over d does not hide it."""
    lag = _df(["d", "t", "tp"], [(d, t, BEFORE[t]) for d, t in DT])
    got = _updated(lambda v, k: Sum(Lag(v * k, lag, "t", "tp"), over="d"))
    want = {((d, t), (e, BEFORE[t])): VALUE[BEFORE[t]] for d, t in DT for e in ("d1", "d2")}
    assert got == pytest.approx(want)


def test_enum_steps():
    enum = pl.Enum(["t3", "t2", "t1"])
    lag = CYCLE.with_columns(pl.col("tp").cast(enum))
    new = Param(("t",), NEW.frame.with_columns(pl.col("t").cast(enum)), name="k")
    got = _updated(lambda v, k: v * k - Lag(v * k, lag, "t", "tp"), new)
    want = {((d, t), (d, t)): VALUE[t] for d, t in DT}
    want |= {((d, t), (d, BEFORE[t])): -VALUE[BEFORE[t]] for d, t in DT}
    assert got == pytest.approx(want)


@pytest.mark.parametrize("case", ["two_steps", "period_summed_away"])
def test_step_not_known_is_an_error(case):
    """The row does not tell the step: t1 looks at t2 and t3, or the step depends on a d that is gone."""
    if case == "two_steps":
        lag = _df(["t", "tp"], [("t1", "t2"), ("t1", "t3"), ("t2", "t1")])
        wp = _warm(lambda v, k: Lag(v * k, lag, "t", "tp"), OLD)
    else:
        lag = _df(["d", "t", "tp"], [(d, t, "t1" if d == "d1" else "t3") for d, t in DT])
        wp = _warm(lambda v, k: Sum(Lag(v * k, lag, "t", "tp"), over="d"), OLD)
    before = _cells(wp)
    with pytest.raises(ValueError, match="Rebuild the Problem"):
        wp.update_param("k", NEW)
    assert _cells(wp) == before


def test_other_params_of_the_term_still_update():
    """A Param without the time dimension is right after a Lag that its own step cannot be told from."""
    lag = _df(["t", "tp"], [("t1", "t2"), ("t1", "t3")])
    old, new = _k({("d1",): 2.0, ("d2",): 3.0}, "d"), _k({("d1",): 7.0, ("d2",): 9.0}, "d")
    wp = _warm(lambda v, k: Lag(v * k, lag, "t", "tp"), old)
    wp.update_param("k", new)
    want = {(("d1", "t1"), ("d1", s)): 7.0 for s in ("t2", "t3")}
    assert _cells(wp) == want | {(("d2", "t1"), ("d2", s)): 9.0 for s in ("t2", "t3")}


# ---- labels that the term does not have any more ---------------------- #

SAME = _k({("t1",): 2.0, ("t2",): 2.0, ("t3",): 2.0})
TWO_STEPS = _df(["t", "tp"], [("t1", "t2"), ("t1", "t3")])
SUMMED = {
    # The step of k is summed away, after a Lag, without one, and together with the period.
    "sum_after_lag": lambda v, k: Sum(Lag(v * k, CYCLE, "t", "tp"), over="t"),
    "sum": lambda v, k: Sum(v * k, over="t"),
    "sum_of_all": lambda v, k: Sum(v * k),
    # t1 looks at two steps.
    "two_steps": lambda v, k: Lag(v * k, TWO_STEPS, "t", "tp"),
}


@pytest.mark.parametrize("new", [NEW, 5.0], ids=["param", "scalar"])
@pytest.mark.parametrize("term", SUMMED)
def test_unknown_labels_are_an_error(term, new):
    """The old values differ, so a cell does not tell its part of k; the LP stays as it is."""
    wp = _warm(SUMMED[term], OLD)
    before = _cells(wp)
    assert before
    with pytest.raises(ValueError, match="Rebuild the Problem"):
        wp.update_param("k", new)
    assert _cells(wp) == before


@pytest.mark.parametrize("term", SUMMED)
def test_scalar_update_when_all_old_values_are_equal(term):
    """k was 2 everywhere, so every coefficient is 2 times its own factor, 1 here: 5 after the update.
    A Param of values by step still cannot be placed."""
    wp = _warm(SUMMED[term], SAME)
    before = _cells(wp)
    assert set(before.values()) == {2.0}
    with pytest.raises(ValueError, match="Rebuild the Problem"):
        wp.update_param("k", NEW)
    assert _cells(wp) == before
    wp.update_param("k", 5.0)
    assert _cells(wp) == dict.fromkeys(before, 5.0)
    wp.update_param("k", 8.0)
    assert _cells(wp) == dict.fromkeys(before, 8.0)


def test_scalar_update_of_a_divisor():
    """The coefficient is the sum of 6 / k over the periods d1 and d2 of two rows with one column each."""
    wp = _warm(lambda v, k: Sum((v * 6.0) / k, over="t"), SAME)
    assert set(_cells(wp).values()) == {3.0}
    wp.update_param("k", 4.0)
    assert set(_cells(wp).values()) == {1.5}


def test_known_and_unknown_labels_together():
    """k once with its step and once summed: 2 v[t] - sum of 2 v[t].  The row of t has both in the cell of
    v[t], which a per-cell update cannot express."""
    wp = _warm(lambda v, k: v * k - Sum(v * k, over="t"), SAME)
    with pytest.raises(ValueError, match="more than one tracked"):
        wp.update_param("k", 5.0)


def test_summed_param_without_a_cell_is_no_error():
    """The constraint has no row for the term, so nothing in the LP depends on k."""
    pb = Problem()
    v = pb.add_var("v", ("d", "t"), _df("dt", DT), upper=1.0)
    e = Sum(Where(v * OLD, _df("d", [("d1",)])), over="t") + v
    pb.add_cstr("c", over=_df("dt", [("d2", "t1")]), sense="<=", lhs_terms={"e": e}, rhs_terms={})
    pb.set_objective(v, sense="max")
    wp = WarmProblem(pb)
    wp.declare_mutable("k")
    wp.solve(options=QUIET)
    wp.update_param("k", NEW)
    assert _compact(wp) == {(0, 3): 1.0}


def test_second_warm_problem_of_one_problem():
    """The first build let go of the summed Param; the second one still knows that a cell depends on k."""
    wp = _warm(SUMMED["sum"], SAME)
    again = WarmProblem(wp.problem)
    again.declare_mutable("k")
    again.solve(options=QUIET)
    with pytest.raises(ValueError, match="Rebuild the Problem"):
        again.update_param("k", 5.0)


def test_two_params_of_one_name_and_other_dims():
    pb = Problem()
    v = pb.add_var("v", ("d", "t"), _df("dt", DT), upper=1.0)
    by_d = _k({("d1",): 2.0, ("d2",): 3.0}, "d")
    for i, k in enumerate((OLD, by_d)):
        pb.add_cstr(f"c{i}", over=_df("dt", DT), sense="<=", lhs_terms={"e": v * k}, rhs_terms={})
    pb.set_objective(v, sense="max")
    wp = WarmProblem(pb)
    wp.declare_mutable("k")
    wp.solve(options=QUIET)
    with pytest.raises(ValueError, match="other dims"):
        wp.update_param("k", NEW)


def _compact(wp) -> dict:
    return {k: v for k, v in of_highs(wp._h).items() if v != 0.0}


# ---- random expressions ----------------------------------------------- #


def _random_warm(seed: int, dense: bool):
    """``build(new values?)`` of one random expression with the named Param ``k`` in it."""

    def build(new: bool):
        rng = random.Random(seed)
        pb = Problem(dense_axes=("t",) if dense else None)
        variables = oracle.add_vars(pb, oracle.Data(rng, sparse=False), rng)
        kdims = oracle._dims(rng, 1, 2)
        keys = oracle._grid(kdims)
        old_values = [rng.choice((0.5, 2.0, 3.0)) for _ in keys]
        new_values = [rng.choice((0.25, 5.0, 7.0)) for _ in keys]
        frame = oracle._frame(kdims, keys, rng)
        ks = [
            Param(kdims, frame.with_columns(value=pl.Series(x)), name="k")
            for x in (old_values, new_values)
        ]
        e = variables[rng.choice(sorted(variables))] * 1.0
        at, over_k = rng.randint(0, 3), rng.random() < 0.3
        for i in range(4):
            if i == at:
                e = e / ks[new] if over_k else e * ks[new]
            kind = rng.choice(("mul", "where", "lag", "lag", "sum"))
            if kind == "mul":
                e = e * oracle.build_param(oracle._param(rng), rng)
            elif kind == "where":
                dims, rows = oracle._where_rows(rng)
                e = Where(e, oracle._frame(dims, rows, rng))
            elif kind == "lag":
                dims, rows = oracle._lag_rows(rng)
                e = Lag(e, oracle._frame((*dims, "tp"), rows, rng), "t", "tp")
            else:
                e = Sum(e, over=oracle._dims(rng, 1, 1))
        over = oracle._frame(oracle.DIMS, oracle.random_rows(rng), rng, ordered=True)
        pb.add_cstr("c", over=over, sense="<=", lhs_terms={"e": e}, rhs_terms={"r": 1.0})
        pb.set_objective(variables["v1"], sense="max")
        wp = WarmProblem(pb)
        wp.declare_mutable("k")
        wp.solve(options=QUIET)
        return wp, ks[1]

    return build


@pytest.mark.parametrize("dense", [False, True], ids=["plain", "dense_axes"])
def test_random_updates_equal_a_fresh_build(monkeypatch, dense):
    """Every update gives the LP of a fresh build, or an error; most give the LP."""
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")
    right = refused = 0
    for seed in range(120):
        build = _random_warm(seed, dense)
        wp, new = build(False)
        try:
            wp.update_param("k", new)
        except ValueError as exc:
            assert "Rebuild the Problem" in str(exc)
            refused += 1
            continue
        got = {k: v for k, v in of_highs(wp._h).items() if v != 0.0}
        fresh = {k: v for k, v in of_highs(build(True)[0]._h).items() if v != 0.0}
        assert got == pytest.approx(fresh, rel=1e-9), seed
        right += 1
    assert right > 60, (right, refused)
