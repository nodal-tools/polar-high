# Performance

A short list of things that move the needle on real models.

## Threading

`polar_high` defaults `POLARS_MAX_THREADS=1` at import time. Raising
the thread count *does* speed up the build — polars parallelises the
joins and group-bys that matrix assembly leans on — but the gain comes
with two trade-offs:

- **A bit more memory.** Each Rayon worker carries its own scratch
  buffers, so peak RSS rises with the thread count even when the LP
  itself is unchanged.
- **Fewer parallel runs.** If you launch many models at once (a
  parameter sweep, a rolling horizon farmed across processes), every
  process grabbing many threads contends for the same cores and the
  same memory ceiling, cutting how many you can run concurrently.
  Single-thread-per-process is usually the better total-throughput
  choice in that mode.

So the default of 1 thread is tuned for the common "many independent
solves" deployment, not because threading never helps. For a single
large model on an otherwise idle box, raising it is often a win.

To override:

```bash
# before launching python
export POLARS_MAX_THREADS=8
```

```python
# or programmatically, BEFORE importing polar_high
import os
os.environ["POLARS_MAX_THREADS"] = "8"

import polar_high  # picks up your override; setdefault no-ops
```

The env var must be set before *any* import of polars (or anything
that imports polars) — polars reads it once at module load. If
you've already imported polars elsewhere in your process, the
default is locked in.

## Solver options dominate

For LPs of meaningful size, **HiGHS options matter more than
build-side micro-optimizations**. Two switches that have moved
end-to-end runtime by 2–3× on real models:

```python
p.set_solver_options({"presolve": "off"})       # for warm chains
p.set_solver_options({"solver": "simplex"})     # for LPs with simplex-friendly structure
```

- Default `presolve=on` is great for cold solves but discards basis
  information. If you are warm-starting via [`WarmProblem`](warm-starting.md),
  turning presolve off is usually a win.
- `solver=ipm` (interior point) can be much faster on large LPs
  without warm starts, but provides no basis to re-use.
- **Scaling** matters when coefficients span many decades — a badly
  scaled LP can stall the simplex or come back falsely infeasible. Let
  [`polar_high.autoscale`](scaling.md) pick `user_bound_scale` /
  `user_objective_scale`, or set HiGHS' `simplex_scale_strategy`
  directly.

Always benchmark your specific model — these are starting points,
not rules.

## Build path

The kernel goes index frames → polars joins → coordinate-format
(COO) triples → compressed-sparse-column (CSC) → HiGHS `passModel`.
The hot loops are:

1. **Constraint loop** (`Problem.solve` walks `_cstrs`, joining row
   indices with each LHS term, building COO triples).
2. **COO → CSC** (`numpy` lexsort + cumsum + populating the
   `HighsLp` struct).
3. **`passModel`** (a single C call into HiGHS).

For models in the 10⁴–10⁵ row range, the constraint loop dominates;
beyond that, HiGHS run time is more likely to dominate, but it
depends on model and data.

## `dense_axes`: block-COO arm

For a model whose Vars share a common pre-sorted trailing axis (think
`t` for time, or `(d, t)` for invest_period × hour), the kernel ships
an opt-in evaluation path that **slices the dense suffix of each
Var's frame as a contiguous numpy view and multiplies in ufuncs**,
skipping the polars join entirely on the LHS of `Param * Var` (and
`Sum`-wrapped chains). Coefficient bytes never have to leave their
Arrow block. On a dense Sum-heavy family this typically halves the
build-side wall time and trims a few GB of peak.

You opt in once, on the `Problem` constructor:

```python
p = Problem(dense_axes=("d", "t"))
```

This is **a binding promise about every frame you pass that contains
those columns**: it must be lexicographically sorted by
`(other_dims_in_declared_order…, *dense_axes)`. In other words, the
declared dense axes are the trailing sort keys and the leading dims
form a sorted prefix. polar-high verifies this cheaply (a single-pass
monotonic scan, no re-sort) on every Var the block-COO arm fires on,
and raises a clear `ValueError` naming the Var on violation. Frames
that don't carry the dense axes (e.g. an investment Var indexed by
`("p", "d")` when `dense_axes=("d", "t")`) simply do not fire the
arm — there's no penalty for mixing.

In practice the sort usually comes for free: index frames built from
`pl.DataFrame({"d": np.repeat(...), "t": np.tile(...)})` patterns,
or a `cross`-join of `entity × timesteps`, are already in the
required order. If you build a frame in some other order, sort it
once at construction (`.sort(["entity", "d", "t"])`) before passing
it in.

Two practical knobs:

* **What you declare**: the `dense_axes` tuple is **strictly
  suffix-matched** against each Var's dims. A Var with dims
  `("e", "t")` matches `dense_axes=("t",)`; a Var with dims
  `("p", "d", "t")` matches both `("t",)` and `("d", "t")`. Pick the
  longest dense suffix your problem shares — more dense axes ⇒ more
  ufunc-friendly blocks ⇒ bigger win.
* **A/B rollback**: `POLAR_HIGH_DISABLE_BLOCK_COO=1` falls every term
  back to the polars path with no other change — useful when
  bisecting a numerical regression to confirm the arm isn't involved.

The benchmark page covers the dense and network LP cells under both
the block-COO and the legacy polars-join paths.

## polars patterns that help

- **Use `LazyFrame`s** for derived Params. The kernel internally
  stores Params lazily; if you compute composite Params with
  `Param * Param / Param`, that chain stays lazy until consumption.
- **Pre-build index frames once**, reuse them for every constraint
  that shares an index. Building the same `(n, d, t)` frame 30 times
  is cheap individually but adds up.
- **Densify Params at the boundary**, not inside the kernel. Inner-
  joins drop missing cells (see [warning](../concepts/vars-and-params.md#param-param)),
  so if you need zero-fill, do the `left_join`/`fill_null(0)` once
  before constructing the Param.
- **Use `pl.Categorical` or `pl.Enum` on string-valued dim columns**.
  Same join semantics, fewer bytes per row, faster hashing — the
  Loading-data guide covers the dtype choice and how polar-high
  reconciles mismatched [`Enum` vocabularies](loading-data.md#enum-dtype-alignment)
  across `Param` frames automatically.

## Writing MPS without HiGHS

For very large LPs the canonical "write the model to disk and shell
out to another solver" pattern goes through HiGHS' own
`Highs.writeModel(path)` — which serialises the in-memory LP into MPS
form. On models in the ~10 M-row / 5 M-col / 20 M-nz range, that
serialiser allocates **~20×** the steady-state LP footprint in
transient buffers (~45 GB on the LP just cited), and a workstation
that comfortably runs the actual solve out-of-process can OOM on the
MPS write step alone.

`Problem.write_mps` is a direct polars→MPS writer that never
constructs a `highspy.Highs` instance. It walks the same per-family
streaming pattern the kernel uses internally, then performs one
streaming sort by `(col_id, row_id)` and emits the COLUMNS section
in chunks. Peak transient memory is **~2–3 GB** on the LP above:

```python
p = Problem()
# … add vars, params, objective, constraints …

p.write_mps("model.mps")                 # default: free format, named
p.write_mps("model.mps", emit_names=False)   # smaller file, no names
p.write_mps("model.mps", release=True)   # drops polar-side LP source
```

`release=True` calls the same internal teardown as
`Problem.solve(save_memory=True)`: every `_Term.lazy` plan and
constraint RHS reference is dropped before `write_mps` returns. The
per-`Var` `col_id` frames stay alive so a caller can later reconstruct
a `Solution` from externally-produced `col_value` / `row_dual` arrays
(via `Solution(..., vars=dict(problem._vars), constraints=index, ...)`,
with `index = problem.cstr_index()` taken before the release;
`Solution.dual` needs it). After
`release=True` the `Problem` is in `_released` state and further
`solve()` calls raise.

Intended use: drive a subprocess HiGHS (or any external solver) from
the written MPS file when the parent process must stay under a peak
RSS ceiling. The MPS is spec-compliant free-format and reads back
into HiGHS, Gurobi, CPLEX, and Xpress in the wrapper-driven roundtrip
tests under `tests/test_mps_fallback_wrapper.py`.

For diagnosing memory hot spots in `write_mps` itself, set
`POLAR_HIGH_WRITE_MPS_PROFILE=1`: per-phase and per-constraint-family
RSS deltas are emitted to stderr. Zero overhead when unset.

`Problem.solve(save_memory=True)` also writes a spill MPS during its
disk-roundtrip (item 2 above). It lands in the system temp dir
(`$TMPDIR` / `/tmp`) by default; pass `tmp_dir=` to redirect it to a
specific volume (e.g. the same filesystem as the workspace, or a
per-job scratch directory). The argument is ignored when
`save_memory=False`.

## Keeping LP names out of HiGHS

HiGHS keeps its own copy of every column and row name, plus a name
hash, for the life of the instance. On a 6 M-column / 7.5 M-row LP that
is about 3 GB. HiGHS never reads the names while solving; only its own
file writers use them. Python keeps the same names on
`Solution.col_names` / `row_names`, so they are not needed in HiGHS
unless HiGHS writes a file.

`highs_names` on `Problem.solve(...)` and `WarmProblem(...)` chooses
when the names go to HiGHS:

- `"always"` (default): right after the LP is loaded, as before.
- `"auto"`: just before `run()`, and only if a HiGHS option that writes
  names is on (`polar_high.engine.HIGHS_NAME_OPTIONS`:
  `write_solution_to_file`, `write_model_to_file`,
  `write_presolved_model_to_file`, `write_basis_file`,
  `write_iis_model_file`). The check reads the live instance's options,
  so it sees options from any source.
- `"never"`: only when you ask.

The solution is the same in every mode. `Solution.highs_names_passed`
says whether the kept HiGHS instance has the names, and
`Solution.pass_names_to_highs()` / `WarmProblem.pass_names_to_highs()`
pass them on demand, for example before `sol.highs.writeModel(...)`.
Without them, HiGHS reports no names and writes its own `c0`, `r0`, ….
`save_memory=True` always passes the names, because its MPS round trip
goes through HiGHS. `Problem.write_mps` renders names from Python, so
it does not depend on this setting.

## Profiling

`Problem.solve()` is straightforward to profile with `cProfile` or
`py-spy`. The two phases worth timing separately are:

- *build* — everything before `h.run()`;
- *run* — HiGHS itself.

If HiGHS dominates, your time is best spent on solver options. If
build dominates, look at the constraint loop and at any Param chains
that are accidentally re-collected on each access.

## Releasing memory between solves

In a long-running rolling-horizon or parameter-sweep loop, intermediate
polars frames can stick around longer than you expect. The kernel does
not call `gc.collect()` for you — that would pay a full mark-and-sweep
without freeing the polars/Arrow buffers, which are released when their
owning Python references drop. The right pattern is at the call site:

```python
for window in windows:
    p = build_problem(window)
    sol = p.solve()
    write_outputs(sol)
    del p, sol      # drop refs to LP, intermediates, Solution
    gc.collect()    # optional; only useful if reference cycles linger
```

`del`-then-`gc.collect()` is most useful when you've observed RSS
growing across iterations; in plain loops the refcount drop on
re-binding is usually enough.
