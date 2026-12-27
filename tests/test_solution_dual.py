"""``Solution.dual`` / ``Solution.reduced_cost``: duals and reduced costs with index columns.

The LP of :func:`_problem`, solved by hand.  Index (n, t) = ("west, old", 1), ("b", 2).

    min  2 x1 + 3 x2 + 4 y + 1 z1 + 5 z2        x, y >= 0,  0 <= z <= 3
    total:  x1 + x2 + y + z1 + z2 >= 15
    none:   (no rows)
    bal:    x >= 5        over (n, t)
    cap:    x <= 50       over (n)

z1 = 3 (cheapest, at its bound), x2 = 5 (at its minimum), x1 = 7, y = z2 = 0; objective 32.  x1 is the marginal
supply, so the dual of ``total`` is 2, of ``bal`` 0 (slack) and 3 - 2 = 1, of ``cap`` 0.  Reduced costs: y 4 - 2 = 2,
z 1 - 2 = -1 and 5 - 2 = 3, x 0.  Check: 15*2 + 5*1 + 3*(-1) = 32.
"""

import gc
import weakref

import highspy
import numpy as np
import polars as pl
import pytest

import polar_high as ph

N = ["west, old", "b"]
N_TYPE = pl.Enum(N)
INDEX = pl.DataFrame({"n": N, "t": [1, 2]}, schema={"n": N_TYPE, "t": pl.Int64})
QUIET = {"output_flag": False}


def _cost(values: list[float]) -> ph.Param:
    return ph.Param(
        ("n",),
        pl.DataFrame({"n": N, "value": values}, schema={"n": N_TYPE, "value": pl.Float64}),
    )


def _problem(*, only_x: bool = False, integer: bool = False) -> ph.Problem:
    p = ph.Problem()
    p.set_solver_options(QUIET)
    x = p.add_var("x", dims=("n", "t"), index=INDEX, integer=integer)
    cost = ph.Sum(x * _cost([2.0, 3.0]))
    if not only_x:
        y = p.add_var("y", dims=(), index=pl.DataFrame({"_": [0]}))
        z = p.add_var("z", dims=("n",), index=INDEX.select("n"), upper=3.0)
        cost = cost + ph.Sum(z * _cost([1.0, 5.0])) + y * 4.0
        p.add_cstr(
            "total",
            sense=">=",
            lhs_terms={"x": ph.Sum(x), "y": y, "z": ph.Sum(z)},
            rhs_terms={"need": 15.0},
        )
        p.add_cstr("none", over=INDEX.clear(), sense=">=", lhs_terms={"x": x}, rhs_terms={"r": 5.0})
    p.add_cstr("bal", over=INDEX, sense=">=", lhs_terms={"x": x}, rhs_terms={"r": 5.0})
    p.add_cstr(
        "cap",
        over=INDEX.select("n"),
        sense="<=",
        lhs_terms={"x": ph.Sum(x, over=("t",))},
        rhs_terms={"r": 50.0},
    )
    p.set_objective(cost)
    return p


def _check(frame: pl.DataFrame, index: pl.DataFrame | None, name: str, values: list[float]) -> None:
    keys = {} if index is None else dict(index.schema)
    assert dict(frame.schema) == {**keys, name: pl.Float64}
    assert frame.columns == [*keys, name]
    if index is not None:
        assert frame.select(index.columns).equals(index)
    assert frame[name].to_list() == pytest.approx(values, abs=1e-9)


def _check_all(sol: ph.Solution) -> None:
    assert sol.obj == pytest.approx(32.0, abs=1e-9)
    n = INDEX.select("n")
    _check(sol.dual("total"), None, "dual", [2.0])
    _check(sol.dual("none"), INDEX.clear(), "dual", [])
    _check(sol.dual("bal"), INDEX, "dual", [0.0, 1.0])
    _check(sol.dual("cap"), n, "dual", [0.0, 0.0])
    _check(sol.reduced_cost("x"), INDEX, "reduced_cost", [0.0, 0.0])
    _check(sol.reduced_cost("y"), None, "reduced_cost", [2.0])
    _check(sol.reduced_cost("z"), n, "reduced_cost", [-1.0, 3.0])
    with pytest.raises(KeyError, match="nope"):
        sol.dual("nope")
    with pytest.raises(KeyError, match="nope"):
        sol.reduced_cost("nope")


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"streaming": False},
        {"save_memory": True},
        {"highs_names": "auto"},
        {"highs_names": "never"},
        {"streaming": False, "highs_names": "never"},
        {"keep_solver": True},
    ],
    ids=str,
)
def test_cold_solve(kwargs: dict) -> None:
    _check_all(_problem().solve(**kwargs))


@pytest.mark.parametrize("highs_names", ["always", "auto", "never"])
def test_warm_solve(highs_names: str) -> None:
    wp = ph.WarmProblem(_problem(), highs_names=highs_names)
    _check_all(wp.solve())
    _check_all(wp.solve())


def test_constraint_dual_is_unchanged() -> None:
    sol = _problem().solve()
    bal = sol.constraint_dual("bal")
    assert bal.columns == ["key", "dual"]
    assert bal["key"].to_list() == ["west, old,1", "b,2"]
    assert bal["dual"].to_list() == pytest.approx([0.0, 1.0], abs=1e-9)
    assert sol.constraint_dual("total").columns == ["dual"]
    with pytest.raises(KeyError):
        sol.constraint_dual("none")


def test_cstr_index_is_the_families_in_row_order() -> None:
    index = _problem().cstr_index()
    assert [name for name, _over in index] == ["total", "none", "bal", "cap"]
    assert index[0][1] is None
    assert index[2][1].equals(INDEX)


def test_solution_read_back_from_a_generic_mps(tmp_path) -> None:
    """The subprocess route: generic R / C names in the file, the Problem released, no row names."""
    p = _problem()
    index = p.cstr_index()
    path = tmp_path / "lp.mps"
    p.write_mps(str(path), release=True, emit_names=False)
    with pytest.raises(RuntimeError, match="released"):
        p.cstr_index()

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    h.run()
    hs = h.getSolution()

    def build(**changes) -> ph.Solution:
        args = {
            "optimal": True,
            "obj": h.getObjectiveValue(),
            "col_value": np.asarray(hs.col_value, dtype=np.float64),
            "row_dual": np.asarray(hs.row_dual, dtype=np.float64),
            "col_dual": np.asarray(hs.col_dual, dtype=np.float64),
            "col_names": [],
            "row_names": [],
            "vars": dict(p._vars),
            "constraints": index,
        }
        return ph.Solution(**{**args, **changes})

    _check_all(build())

    no_index = build(constraints=None)
    with pytest.raises(RuntimeError, match="constraints="):
        no_index.dual("bal")
    _check(no_index.reduced_cost("y"), None, "reduced_cost", [2.0])

    for nothing in (None, np.empty(0)):
        sol = build(row_dual=nothing, col_dual=nothing)
        with pytest.raises(RuntimeError, match="no duals"):
            sol.dual("bal")
        with pytest.raises(RuntimeError, match="no reduced costs"):
            sol.reduced_cost("z")
        with pytest.raises(KeyError):
            sol.dual("nope")
    # The attribute stays the zero vector it always was without ``col_dual=``.
    assert build(col_dual=None).col_dual.tolist() == [0.0] * 5

    short = build(row_dual=np.zeros(2), col_dual=np.zeros(2))
    with pytest.raises(ValueError, match="row_dual"):
        short.dual("bal")
    with pytest.raises(ValueError, match="col_dual"):
        short.reduced_cost("z")


def test_values_are_read_at_the_call_and_copied() -> None:
    sol = _problem().solve()
    dual, reduced = sol.dual("bal"), sol.reduced_cost("z")
    sol.row_dual, sol.col_dual = sol.row_dual * 10.0, sol.col_dual * 10.0
    scaled_dual, scaled_reduced = sol.dual("bal"), sol.reduced_cost("z")
    sol.row_dual[:] = 99.0
    sol.col_dual[:] = 99.0
    n = INDEX.select("n")
    _check(dual, INDEX, "dual", [0.0, 1.0])
    _check(reduced, n, "reduced_cost", [-1.0, 3.0])
    _check(scaled_dual, INDEX, "dual", [0.0, 10.0])
    _check(scaled_reduced, n, "reduced_cost", [-10.0, 30.0])


def test_appended_and_removed_cut_rows_do_not_shift_a_family() -> None:
    """min 2 x1 + 3 x2, x >= 5: duals 2, 3.  The cut x1 + x2 >= 12 is met by the cheaper x1: cut 2, bal 0, 1."""
    wp = ph.WarmProblem(_problem(only_x=True))
    sol = wp.solve()
    _check(sol.dual("bal"), INDEX, "dual", [2.0, 3.0])
    _check(sol.reduced_cost("x"), INDEX, "reduced_cost", [0.0, 0.0])

    x_ids = [int(c) for c in wp.col_id_of_var("x")]
    cut = wp.add_cut_row(x_ids, [1.0, 1.0], 12.0)
    wp.add_cut_row(x_ids, [1.0, 1.0], 1.0)  # slack
    sol = wp.solve()
    _check(sol.dual("bal"), INDEX, "dual", [0.0, 1.0])
    assert sol.row_dual[cut] == pytest.approx(2.0, abs=1e-9)

    assert wp.compact_cuts(sol)["dropped"] == 1
    sol = wp.solve()
    _check(sol.dual("bal"), INDEX, "dual", [0.0, 1.0])
    _check(sol.dual("cap"), INDEX.select("n"), "dual", [0.0, 0.0])


def test_integer_model_gives_the_zeros_of_highs() -> None:
    sol = _problem(integer=True).solve()
    assert sol.obj == pytest.approx(32.0, abs=1e-9)
    _check(sol.dual("bal"), INDEX, "dual", [0.0, 0.0])
    _check(sol.reduced_cost("z"), INDEX.select("n"), "reduced_cost", [0.0, 0.0])


def test_index_column_with_the_name_of_the_value_column_is_refused() -> None:
    p = ph.Problem()
    p.set_solver_options(QUIET)
    x = p.add_var("x", dims=("dual",), index=pl.DataFrame({"dual": [1, 2]}))
    w = p.add_var("w", dims=("reduced_cost",), index=pl.DataFrame({"reduced_cost": [1]}))
    p.add_cstr(
        "c", over=pl.DataFrame({"dual": [1, 2]}), sense=">=", lhs_terms={"x": x}, rhs_terms={"r": 1}
    )
    p.set_objective(ph.Sum(x) + ph.Sum(w))
    sol = p.solve()
    with pytest.raises(ValueError, match="'dual'"):
        sol.dual("c")
    with pytest.raises(ValueError, match="'reduced_cost'"):
        sol.reduced_cost("w")


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_readers_of_a_scalar_variable(warm: bool) -> None:
    """min 4 y, 2 y >= 5: y = 2.5; the row's dual is 4 / 2 = 2, so the reduced cost is 4 - 2 * 2 = 0."""
    p = ph.Problem()
    p.set_solver_options(QUIET)
    y = p.add_var("y", dims=(), index=pl.DataFrame({"_": [0]}))
    p.add_cstr("need", sense=">=", lhs_terms={"y": y * 2.0}, rhs_terms={"r": 5.0})
    p.set_objective(y * 4.0)
    sol = ph.WarmProblem(p).solve() if warm else p.solve()
    assert sol.obj == pytest.approx(10.0, abs=1e-9)
    _check(sol.value("y"), None, "value", [2.5])
    _check(sol.value_wide("y"), None, "value", [2.5])
    _check(sol.value_wide("y", time_dims=()), None, "value", [2.5])
    _check(sol.reduced_cost("y"), None, "reduced_cost", [0.0])
    _check(sol.dual("need"), None, "dual", [2.0])


def _check_released(sol: ph.Solution) -> None:
    for read in (sol.value, sol.value_wide, sol.reduced_cost):
        for name in ("z", "nope"):
            with pytest.raises(RuntimeError, match="release_frames"):
                read(name)
    for name in ("bal", "nope"):
        with pytest.raises(RuntimeError, match="release_frames"):
            sol.dual(name)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_release_frames_keeps_the_numbers(warm: bool) -> None:
    sol = ph.WarmProblem(_problem()).solve() if warm else _problem().solve(keep_solver=True)
    before = [sol.col_value.copy(), sol.col_dual.copy(), sol.row_dual.copy()]
    names = list(sol.col_names), list(sol.row_names)
    sol.release_frames()
    sol.release_frames()  # a second call does nothing
    _check_released(sol)
    assert sol.optimal and sol.obj == pytest.approx(32.0, abs=1e-9)
    for now, then in zip([sol.col_value, sol.col_dual, sol.row_dual], before, strict=True):
        assert np.array_equal(now, then)
    assert (sol.col_names, sol.row_names) == names
    assert sol.constraint_dual("bal")["dual"].to_list() == pytest.approx([0.0, 1.0], abs=1e-9)
    assert sol.solve_diagnostics().primal_feasible
    assert sol.get_named_basis().col_status.keys() == set(sol.col_names)


def test_release_frames_frees_the_frames() -> None:
    p = ph.Problem()
    p.set_solver_options(QUIET)
    x = p.add_var("x", dims=("i",), index=pl.DataFrame({"i": [1, 2]}))
    over = pl.DataFrame({"i": [1, 2]})
    p.add_cstr("c", over=over, sense=">=", lhs_terms={"x": x}, rhs_terms={"r": 1.0})
    p.set_objective(ph.Sum(x))
    sol = p.solve(keep_solver=True, highs_names="auto")
    frames = [weakref.ref(x.frame), weakref.ref(over)]
    del p, x, over
    gc.collect()
    assert all(f() is not None for f in frames)
    sol.release_frames()
    gc.collect()
    assert all(f() is None for f in frames)


def test_release_frames_leaves_the_warm_problem_and_other_solutions_alone() -> None:
    p = _problem()
    wp = ph.WarmProblem(p)
    first, second = wp.solve(), wp.solve()
    first.release_frames()
    _check_released(first)
    _check_all(second)
    _check_all(wp.solve())
    wp.update_rhs("bal", 5.5)  # z1 = 3, x2 = 5.5, x1 = 6.5: 3 + 13 + 16.5 = 32.5, the same duals
    third = wp.solve()
    assert third.obj == pytest.approx(32.5, abs=1e-9)
    assert third.value("x")["value"].to_list() == pytest.approx([6.5, 5.5], abs=1e-9)
    assert third.reduced_cost("z")["reduced_cost"].to_list() == pytest.approx([-1.0, 3.0])
    assert [name for name, _over in p.cstr_index()] == ["total", "none", "bal", "cap"]
