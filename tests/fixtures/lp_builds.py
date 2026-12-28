"""The LP cells ``{(row, column): value}`` of a one-constraint ``Problem``, read from every build path."""

from __future__ import annotations

import numpy as np
import pytest

from polar_high import WarmProblem
from polar_high.autoscale._coef_walk import CoefWalkRecipe, Reducer, bounded_coefficient_walk


def compressed(ptr, idx, val) -> dict:
    major = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    out: dict = {}
    for i, j, x in zip(idx, major, val):
        out[(int(i), int(j))] = out.get((int(i), int(j)), 0.0) + float(x)
    return out


def of_highs(h) -> dict:
    a = h.getLp().a_matrix_
    cells = compressed(a.start_, a.index_, a.value_)
    return {(r, c): v for (c, r), v in cells.items()} if "Row" in str(a.format_) else cells


def canonical(pb) -> dict:
    m = pb.canonicalise()
    return compressed(m.col_ptr, m.row_idx, m.val)


def solve(**kw):
    quiet = {"output_flag": False}
    return lambda pb: of_highs(pb.solve(keep_solver=True, options=quiet, **kw).highs)


def warm(pb) -> dict:
    wp = WarmProblem(pb)
    wp.solve(options={"output_flag": False})
    return of_highs(wp._h)


class Cells(Reducer):
    def init(self):
        self.cells = {}

    def update(self, rid_arr, col_id_arr, coef_arr):
        for r, c, v in zip(rid_arr, col_id_arr, coef_arr):
            self.cells[(int(r), int(c))] = self.cells.get((int(r), int(c)), 0.0) + float(v)

    def finalize(self):
        return self.cells


def walk(pb) -> dict:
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
            [Cells()],
            batch_rows=3,
            dense_axes=pb._dense_axes,
        )
        for k, v in cells.items():
            out[k] = out.get(k, 0.0) + v
    return out


BUILDS = {
    "canonical": canonical,
    "streaming": solve(streaming=True),
    "one_shot": solve(streaming=False),
    "save_memory": solve(save_memory=True),
    "warm": warm,
    "coef_walk": walk,
}
