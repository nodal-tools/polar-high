# Duals and bases

polar-high exposes the full HiGHS post-solve surface, not just
the primal solution.

## Constraint duals

```python
sol = p.solve()
duals = sol.dual("balance")
# polars frame: (*over_columns, dual)
```

The frame's index columns mirror the `over=` frame you supplied to
`add_cstr`, so you can join duals against parameters or other
solution frames directly. A constraint without `over=` gives a one-row
frame `(dual,)`.

`sol.constraint_dual("balance")` finds the rows by name instead and
returns `(key, dual)`, where `key` is the index as one comma-joined
string. It scans every row name of the LP on each call, so prefer
`dual`.

## Reduced costs (column duals)

```python
sol.reduced_cost("v")     # polars frame: (*dims, reduced_cost)
sol.col_dual              # the raw numpy array, one value per LP column
```

A model with integer variables has no duals: HiGHS reports zeros for
both.

## The live HiGHS handle

```python
sol.highs                  # highspy.Highs — kept alive across solves
sol.highs.getInfo()
sol.highs.getModelStatus()
sol.highs.getBasis()
sol.highs.writeModel("debug.mps")
```

Whatever `highspy` exposes is yours. This is also how
[`WarmProblem`](../guide/warm-starting.md) re-uses the basis between
solves: it holds onto the same `Highs` instance and feeds it
`changeRowBound` / `changeCoeff` / `changeObjectiveCoef` calls
between solves.

## When you need duals during build

Duals are only available after `solve()`. If you need them inside an
iterative scheme (e.g. column generation, Benders), see the
[decomposition building blocks](../guide/decomposition.md) — the
cut-append / warm-restart / parallel primitives wired to `WarmProblem`.
