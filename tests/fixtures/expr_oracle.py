"""Random small linear expressions with an evaluator that does not use polar-high.

A program is a nested tuple (see :func:`random_program`).  :func:`build` turns it into a polar-high ``Expr``;
:func:`evaluate` computes its terms with plain Python loops over dicts, as natural joins:

* ``Param`` multiply / divide: every pair of term row and Param row that agree on their common dims;
* ``Where``: the same with the frame's rows (a frame that adds no dim only filters);
* ``Lag``: the row of step ``t`` is the term's row of step ``tp``, for each row of the lag frame;
* ``Sum``: add up the rows that agree on the dims left and on the column.

The frames can repeat rows or be empty, the rows of a Var can share a column, and with ``rng`` given to
:func:`build` the labels are strings or Enums, whose categories can stand in another order.

:func:`expected_cells` attaches the terms to the constraint's rows, which gives the LP's ``(row, column)``
coefficients to compare a build with.
"""

from __future__ import annotations

import itertools
import random

import polars as pl

from polar_high import Lag, Param, Problem, Sum, Where
from polar_high.engine import Var

DIMS = ("n", "d", "t", "g")
VALUES = {k: [f"{k}{i}" for i in range(1, 4 if k == "t" else 3)] for k in DIMS}
VAR_DIMS = {"v1": ("n",), "v2": ("n", "d"), "v3": ("n", "t"), "v4": ("d", "t")}


class Data:
    """The Vars of one model: ``{name: [(row dict, column number)]}``."""

    def __init__(self, rng: random.Random, sparse: bool):
        self.var_rows: dict[str, list[dict]] = {}
        for name, dims in VAR_DIMS.items():
            rows = _grid(dims)
            if sparse and rng.random() < 0.5:
                rows = _some(rng, rows)
            self.var_rows[name] = rows
        self.col_of = {}
        for name, rows in self.var_rows.items():
            first = sum(len(r) for n, r in self.var_rows.items() if n < name)
            per_col = 2 if sparse and rng.random() < 0.15 else 1
            for i, r in enumerate(rows):
                self.col_of[(name, *r.values())] = first + i // per_col


def _grid(dims):
    return [dict(zip(dims, k)) for k in itertools.product(*(VALUES[d] for d in dims))]


def _some(rng, rows):
    k = rng.randint(1, len(rows))
    keep = sorted(rng.sample(range(len(rows)), k))
    return [rows[i] for i in keep]


def _dims(rng, lo, hi):
    pick = rng.sample(DIMS, rng.randint(lo, hi))
    return tuple(d for d in DIMS if d in pick)


def _param(rng, depth=0):
    if depth == 0 and rng.random() < 0.25:
        op = rng.choice(("mul", "mul", "div", "add"))
        a, b = _param(rng, 1), _param(rng, 1)
        if op == "add":  # over other dims, a row without a partner would have no label
            b = ("leaf", a[1], [(r, 1.5) for r in _some(rng, _grid(a[1]))])
        return (op, a, b)
    if rng.random() < 0.1:
        return ("leaf", (), [({}, rng.choice((0.5, 2.0, 3.0)))])
    dims = _dims(rng, 1, 2)
    rows = _grid(dims) if rng.random() < 0.6 else _spoil(rng, _some(rng, _grid(dims)))
    return ("leaf", dims, [(r, rng.choice((0.25, 0.5, 2.0, 3.0, 5.0, 7.0))) for r in rows])


def random_rows(rng, dims=DIMS) -> list[dict]:
    """The rows of a constraint over ``dims``, some of them missing."""
    return _some(rng, _grid(dims))


def _where_rows(rng):
    dims = _dims(rng, 1, 3)
    return dims, _spoil(rng, _some(rng, _grid(dims)))


def _spoil(rng, rows: list) -> list:
    """Now and then no rows at all, or one of them twice."""
    x = rng.random()
    return [] if x < 0.04 else [*rows, rng.choice(rows)] if x < 0.2 else rows


def _lag_rows(rng):
    dims = rng.choice((("t",), ("d", "t")))
    return dims, [{**r, "tp": rng.choice(VALUES["t"])} for r in _some(rng, _grid(dims))]


def random_program(rng: random.Random, max_ops: int = 6, depth: int = 0) -> tuple:
    prog: tuple = ("var", rng.choice(tuple(VAR_DIMS)))
    for _ in range(rng.randint(2, max_ops)):
        kind = rng.choices(
            ("mul", "div", "scale", "neg", "where", "sum", "lag", "add", "sub"),
            weights=(8, 3, 1, 1, 8, 2, 1, 1 if depth == 0 else 0, 1 if depth == 0 else 0),
        )[0]
        if kind in ("mul", "div"):
            prog = (kind, prog, _param(rng))
        elif kind == "scale":
            prog = ("scale", prog, rng.choice((-2.0, 0.5, 4.0)))
        elif kind == "neg":
            prog = ("neg", prog)
        elif kind == "where":
            prog = ("where", prog, *_where_rows(rng))
        elif kind == "lag":
            prog = ("lag", prog, *_lag_rows(rng))
        elif kind == "sum":
            where = _where_rows(rng) if rng.random() < 0.3 else None
            prog = ("sum", prog, _dims(rng, 0, 2), where)
        else:
            prog = (kind, prog, random_program(rng, 3, depth + 1))
    return prog


# --------------------------------------------------------------------- #
# The program as a polar-high expression                                #
# --------------------------------------------------------------------- #


def _frame(dims, rows, rng=None, ordered=False, apart=False):
    """``rng`` picks the type of each label column; ``ordered`` keeps to types that sort like strings,
    ``apart`` adds Enums that do not hold each other's categories."""
    frame = pl.DataFrame(
        {d: [r[d] for r in rows] for d in dims}, schema=dict.fromkeys(dims, pl.String)
    )
    if rng is None:
        return frame
    types = {}
    for d in dims:
        labels = VALUES["t" if d == "tp" else d]
        types[d] = rng.choice(
            [pl.String, pl.Enum(labels), pl.Enum([*labels, "z"])]
            + ([pl.Enum([*labels, "y"]), pl.Enum([*labels, "y", "z"])] if apart else [])
            + ([] if ordered else [pl.Enum(labels[::-1])])
        )
    return frame.cast(types)


def build_param(p, rng=None, apart=False) -> Param:
    if p[0] == "leaf":
        _, dims, rows = p
        if not dims:
            return Param.scalar(rows[0][1])
        value = pl.Series("value", [v for _, v in rows], dtype=pl.Float64)
        return Param(dims, _frame(dims, [r for r, _ in rows], rng, apart=apart).with_columns(value))
    a, b = build_param(p[1], rng, apart=apart), build_param(p[2], rng, apart=apart)
    return {"mul": lambda: a * b, "div": lambda: a / b, "add": lambda: a + b}[p[0]]()


def build(prog, variables, rng=None, apart=False):
    kind = prog[0]
    if kind == "var":
        return variables[prog[1]]
    e = build(prog[1], variables, rng, apart=apart)
    if kind == "mul":
        return e * build_param(prog[2], rng, apart=apart)
    if kind == "div":
        return (e * 1.0) / build_param(prog[2], rng, apart=apart)
    if kind == "scale":
        return e * prog[2]
    if kind == "neg":
        return -e
    if kind == "where":
        return Where(e, _frame(prog[2], prog[3], rng, apart=apart))
    if kind == "lag":
        return Lag(e, _frame((*prog[2], "tp"), prog[3], rng, apart=apart), "t", "tp")
    if kind == "sum":
        where = None if prog[3] is None else _frame(*prog[3], rng, apart=apart)
        return Sum(e, over=prog[2], where=where)
    other = build(prog[2], variables, rng, apart=apart)
    return e + other if kind == "add" else e - other


def add_vars(pb: Problem, data: Data, rng=None) -> dict:
    out = {}
    for name, rows in data.var_rows.items():
        dims = VAR_DIMS[name]
        v = pb.add_var(name, dims, _frame(dims, rows, rng, ordered=True), lower=0.0, upper=10.0)
        cols = [data.col_of[(name, *r.values())] for r in rows]
        if len(set(cols)) < len(cols):
            frame = v.frame.with_columns(col_id=pl.Series(cols, dtype=v.frame["col_id"].dtype))
            v = Var(name, dims, frame, 0.0, 10.0)
        out[name] = v
    return out


# --------------------------------------------------------------------- #
# The program by hand                                                   #
# --------------------------------------------------------------------- #


def _agree(a: dict, b: dict) -> bool:
    return all(b[k] == v for k, v in a.items() if k in b)


def eval_param(p) -> tuple[tuple, list]:
    if p[0] == "leaf":
        return p[1], p[2]
    (da, ra), (db, rb) = eval_param(p[1]), eval_param(p[2])
    dims = tuple(dict.fromkeys(da + db))
    if p[0] == "add":  # full outer join, a missing side counts as 0
        out = [({**x, **y}, u + v) for x, u in ra for y, v in rb if _agree(x, y)]
        out += [(x, u) for x, u in ra if not any(_agree(x, y) for y, _ in rb)]
        out += [(y, v) for y, v in rb if not any(_agree(x, y) for x, _ in ra)]
        return dims, out
    f = {"mul": lambda u, v: u * v, "div": lambda u, v: u / v}[p[0]]
    return dims, [({**x, **y}, f(u, v)) for x, u in ra for y, v in rb if _agree(x, y)]


def evaluate(prog, data: Data) -> list[tuple[tuple, list]]:
    """The expression's terms, each ``(dims, [(row, column, coefficient)])``."""
    kind = prog[0]
    if kind == "var":
        name = prog[1]
        rows = data.var_rows[name]
        return [(VAR_DIMS[name], [(r, data.col_of[(name, *r.values())], 1.0) for r in rows])]
    terms = evaluate(prog[1], data)
    if kind in ("add", "sub"):
        s = 1.0 if kind == "add" else -1.0
        return terms + [
            (d, [(r, c, s * v) for r, c, v in rows]) for d, rows in evaluate(prog[2], data)
        ]
    return [_eval_term(prog, dims, rows) for dims, rows in terms]


def _eval_term(prog, dims, rows):
    kind = prog[0]
    if kind in ("scale", "neg"):
        s = -1.0 if kind == "neg" else prog[2]
        return dims, [(r, c, v * s) for r, c, v in rows]
    if kind in ("mul", "div"):
        pdims, prows = eval_param(prog[2])
        return tuple(dict.fromkeys(dims + pdims)), [
            ({**r, **q}, c, v * w if kind == "mul" else v / w)
            for r, c, v in rows
            for q, w in prows
            if _agree(r, q)
        ]
    if kind == "lag":
        _, _, ldims, lrows = prog
        if "t" not in dims:
            return dims, rows
        on = [d for d in ldims if d != "t" and d in dims]
        return dims, [
            ({**r, "t": q["t"]}, c, v)
            for r, c, v in rows
            for q in lrows
            if r["t"] == q["tp"] and all(r[d] == q[d] for d in on)
        ]
    if kind == "where":
        _, _, fdims, frows = prog
        if not set(fdims) - set(dims):
            return dims, [x for x in rows if any(_agree(x[0], q) for q in frows)]
        return tuple(dict.fromkeys(dims + fdims)), [
            ({**r, **q}, c, v) for r, c, v in rows for q in frows if _agree(r, q)
        ]
    _, _, over, where = prog
    if where is not None and set(where[0]) & set(dims):
        rows = [x for x in rows if any(_agree(x[0], q) for q in where[1])]
    keep = tuple(d for d in dims if d not in over)
    acc: dict = {}
    for r, c, v in rows:
        key = (tuple(r[d] for d in keep), c)
        acc[key] = acc.get(key, 0.0) + v
    return keep, [(dict(zip(keep, k)), c, v) for (k, c), v in acc.items()]


def expected_cells(prog, data: Data, over: list[dict]) -> dict[tuple[int, int], float]:
    """``{(constraint row, column): coefficient}`` without the zero coefficients."""
    cells: dict = {}
    for _, rows in evaluate(prog, data):
        for i, o in enumerate(over):
            for r, c, v in rows:
                if _agree(r, o):
                    cells[(i, c)] = cells.get((i, c), 0.0) + v
    return {k: v for k, v in cells.items() if abs(v) > 1e-9}
