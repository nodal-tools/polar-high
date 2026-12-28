"""Generic polars-backed LP kernel.

Three primitives — ``Var``, ``Param``, ``Sum`` — and one container
(``Problem``).  Knows nothing about flextool, energy systems, or any
specific model.  A constraint is built as either:

  1. an ``Expr`` produced by overloaded operators (``v <= cap``,
     ``Sum(...) >= rhs``, ``lhs.eq(rhs)``), passed positionally to
     ``Problem.add_cstr``; or

  2. a labelled ``terms`` dict, summed across all entries, with an
     explicit ``sense`` and ``rhs``.  Use this when a constraint is
     naturally a sum of named contributions (storage transitions, sink
     flow, source flow, slack — like flextool's nodeBalance_eq).

A variable is a polars frame ``(*dims, col_id)`` — one LP column per
row.  A parameter is a polars frame ``(*dims, value)``.  ``Var * Param``
joins on shared dims and emits an ``Expr`` term ``(*union_dims, col_id,
coef)``.  ``Sum(expr, over=…)`` group-by-sums one or more dims; the
remaining dims become the constraint's row dims when the term is bound
to ``over=`` at ``add_cstr`` time.
"""

from __future__ import annotations

import ctypes
import logging
import math
import numbers
import os
import sys
import tempfile
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import highspy
import numpy as np
import polars as pl

from ._collect import collect_in_join_order, collect_in_memory, collect_streaming_in_join_order
from ._log_routing import route_highs_log_to_stdout
from ._warm_basis import (
    NamedBasis,
    basis_fingerprint,
    build_highs_basis,
    is_synthetic_row,
)

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stream-time LP-range helpers
#
# Used inside ``_solve_streaming`` to accumulate the four coefficient-range
# tuples (matrix / cost / col_bound / row_bound) at near-zero cost (a
# handful of O(n) numpy scans on arrays we already build), and to derive a
# col_bound-only ``user_bound_scale`` recommendation that mirrors flextool's
# ``recommend_user_bound_scale_from_lp``.
# ---------------------------------------------------------------------------


class _StreamGuardPools:
    """Scaling-check pools a solve builds for ``pre_run_check``: the
    continuous-column bounds and the row bounds HiGHS receives, each paired
    with its model-unit magnitude (column bound × inverse column factor; the
    row bound before the row factor), with the residue floor and the
    infinite bound of the effective options; and the matrix terms, costs
    and bounds split by column integrality (HiGHS scales the matrix entries
    and costs of integer columns by ``2**user_bound_scale``).  O(rows + cols
    + nnz) vectorised, no extra walk."""

    def __init__(self, opts: Mapping[str, Any] | None, col_int: np.ndarray | None) -> None:
        from .autoscale._coef_walk import FlooredMinMax
        from .autoscale._config import RESIDUE_FLOOR_FACTOR
        from .autoscale._precedence import (
            feasibility_tolerances_from_options,
            infinite_bound_from_options,
        )

        tol_p, _tol_d = feasibility_tolerances_from_options(opts, kkt_override=False)
        self.floor = RESIDUE_FLOOR_FACTOR * tol_p
        self.infinite = infinite_bound_from_options(opts)
        self.cols = FlooredMinMax()
        self.rows = FlooredMinMax()
        # Boolean ``col_id -> integer`` (``None``: every column continuous).
        self.int_mask = None
        if col_int is not None and col_int.any():
            self.int_mask = np.asarray(col_int, dtype=bool).copy()
        # (lo, hi) running pairs, seeded as in ``_running_finite_nonzero_min_max``.
        self._mx = {k: (math.inf, 0.0) for k in ("mc", "mi", "cc", "ci", "bi")}

    def _fold(self, out, post: np.ndarray, model: np.ndarray) -> None:
        from .autoscale._coef_walk import fold_pools

        fold_pools(
            out,
            np.abs(post),
            np.abs(model),
            None,
            None,
            floor=self.floor,
            infinite=self.infinite,
            integer_cols=None,
        )

    def _run(self, key: str, arr: np.ndarray) -> None:
        lo, hi = self._mx[key]
        self._mx[key] = _running_finite_nonzero_min_max(arr, lo, hi)

    def fold_columns(
        self,
        col_lb: np.ndarray,
        col_ub: np.ndarray,
        l2_cf: np.ndarray | None,
    ) -> None:
        """Continuous-column bounds into the pool (model magnitude =
        bound × ``|l2_cf|``); integer-column bounds into their own range
        (below the solver infinity)."""
        cont = None if self.int_mask is None else ~self.int_mask
        factor = None if l2_cf is None else np.abs(l2_cf)
        for b in (col_lb, col_ub):
            post = b if cont is None else b[cont]
            if factor is None:
                model = post
            else:
                model = post * (factor if cont is None else factor[cont])
            self._fold(self.cols, post, model)
            if self.int_mask is not None:
                ib = np.abs(b[self.int_mask])
                self._run("bi", ib[ib < self.infinite])

    def fold_rows(self, post: np.ndarray, model: np.ndarray) -> None:
        self._fold(self.rows, post, model)

    def fold_costs(self, col_obj: np.ndarray) -> None:
        """Objective coefficients as HiGHS receives them, split by
        integrality."""
        if self.int_mask is None:
            self._run("cc", col_obj)
            return
        self._run("cc", col_obj[~self.int_mask])
        self._run("ci", col_obj[self.int_mask])

    def fold_matrix(self, col_idx: np.ndarray, vals: np.ndarray) -> None:
        """Matrix terms (``vals`` on columns ``col_idx``), split by
        integrality."""
        if vals.size == 0:
            return
        if self.int_mask is None:
            self._run("mc", vals)
            return
        on_int = self.int_mask[col_idx]
        self._run("mc", vals[~on_int])
        self._run("mi", vals[on_int])

    def fold_matrix_csc(self, col_ptr: np.ndarray, vals: np.ndarray) -> None:
        """Matrix terms of a column-wise (CSC) matrix, split by integrality
        without a per-term column-index array."""
        if vals.size == 0:
            return
        if self.int_mask is None:
            self._run("mc", vals)
            return
        ptr = np.asarray(col_ptr, dtype=np.int64)
        if ptr.size == self.int_mask.size:  # no trailing entry
            ptr = np.append(ptr, int(vals.size))
        on_int = np.repeat(self.int_mask, np.diff(ptr))
        self._run("mc", vals[~on_int])
        self._run("mi", vals[on_int])

    def fields(self) -> dict[str, Any]:
        def _pair(r) -> tuple[float, float] | None:
            m = r.meaningful
            if m.lo is None or m.hi is None:
                return None
            return (m.lo.post, m.hi.post)

        def _mx(key: str) -> tuple[float, float] | None:
            lo, hi = self._mx[key]
            return None if hi == 0.0 else (lo, hi)

        largest = 0.0
        for r in (self.cols, self.rows):
            if r.residue.hi is not None:
                largest = max(largest, r.residue.hi.model)
        return {
            "col_bound_meaningful": _pair(self.cols),
            "row_bound_meaningful": _pair(self.rows),
            "bound_rhs_residue": (self.cols.residue_count + self.rows.residue_count, largest),
            "bound_rhs_beyond_infinite": self.cols.beyond_infinite + self.rows.beyond_infinite,
            "residue_floor": self.floor,
            "infinite_bound": self.infinite,
            "matrix_continuous": _mx("mc"),
            "integer_matrix": _mx("mi"),
            "cost_continuous": _mx("cc"),
            "integer_cost": _mx("ci"),
            "integer_bound": _mx("bi"),
        }


def _option_record(h: highspy.Highs) -> dict[str, Any]:
    """The values in highspy's ``HighsOptions`` record of ``h`` (the options
    it exposes as attributes)."""
    rec = h.getOptions()
    out: dict[str, Any] = {}
    for name in dir(rec):
        if name.startswith("_"):
            continue
        try:
            val = getattr(rec, name)
        except Exception:  # noqa: BLE001 — an attribute highspy cannot read
            continue
        if not callable(val):
            out[name] = val
    return out


def _call_pre_run_check(
    pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None],
    ranges: Mapping[str, Any],
    h: highspy.Highs,
    *,
    track_changes: bool = False,
) -> dict[str, Any]:
    """Call ``pre_run_check(ranges, h)`` and set the options it returns on
    ``h``.  Returns the options it returned; with ``track_changes`` also the
    ones it set on ``h`` directly (read back from the options record), so a
    caller that does not run ``h`` itself can carry them.  An exception from
    the hook propagates."""
    import warnings

    before = _option_record(h) if track_changes else None
    returned = dict(pre_run_check(dict(ranges), h) or {})
    _ok = getattr(highspy.HighsStatus, "kOk", None)
    for _k, _v in returned.items():
        _st = h.setOptionValue(_k, _v)
        if _ok is not None and _st != _ok:
            warnings.warn(
                f"HiGHS rejected option {_k}={_v!r} from pre_run_check (status={_st!r})",
                stacklevel=3,
            )
    if before is None:
        return returned
    changed = {k: v for k, v in _option_record(h).items() if before.get(k) != v}
    changed.update(returned)
    return changed


def _running_finite_nonzero_min_max(
    arr: np.ndarray,
    cur_lo: float,
    cur_hi: float,
    *,
    chunk: int = 1_048_576,
) -> tuple[float, float]:
    """Update ``(cur_lo, cur_hi)`` with the finite, non-zero ``|arr|``.

    Scans ``arr`` in slices so the transient working set stays bounded at
    ``chunk`` float64s (~16 MB at the default), regardless of how big the
    family-level coefficient array gets.  The old single-pass version
    materialised two full-size temporaries (``arr[finite]`` and
    ``np.abs(...)``); on a 36 M-nonzero family that was ~576 MB peak per
    call for what should be a streaming reduction.

    ``cur_lo`` is seeded with ``math.inf`` and ``cur_hi`` with ``0.0`` so
    that an entirely-empty category leaves the sentinels untouched and is
    later packaged as ``None``.
    """
    if arr.size == 0:
        return cur_lo, cur_hi
    lo, hi = cur_lo, cur_hi
    for start in range(0, arr.size, chunk):
        c = arr[start : start + chunk]
        mask = np.isfinite(c) & (c != 0)
        if not mask.any():
            continue
        a = np.abs(c[mask])
        lo = min(lo, float(a.min()))
        hi = max(hi, float(a.max()))
    return (lo, hi)


def _floor_small_coefs(
    arr: np.ndarray,
    threshold: float,
    unscale: np.ndarray | float | None = None,
) -> np.ndarray:
    """Return ``arr`` with every entry whose **user-space** ``abs`` is
    strictly below ``threshold`` replaced by exactly ``0.0``.

    The cutoff is information-preserving on the small end only: values
    with user-space ``abs(value) == threshold`` are kept, and large
    values are untouched.  ``threshold <= 0.0`` is a no-op (returns
    ``arr`` unchanged, no copy).  ``±inf`` and ``NaN`` are never floored
    — ``abs(inf) < threshold`` and ``abs(nan) < threshold`` are both
    ``False`` — so one-sided row-bound sentinels survive verbatim.

    ``unscale`` maps ``arr`` back to its user-space magnitude so the
    cutoff is **scale-invariant** under Layer-2 autoscaling: the floor
    decision is made on ``abs(arr) * unscale`` (the coefficient's
    magnitude in the ORIGINAL, un-scaled problem), but the surviving
    entry keeps its scaled value.  ``None`` (default) means ``arr`` is
    already in user space (no Layer-2 factors) — the exact pre-Layer-2
    behaviour, byte-identical.  For a Layer-2-scaled matrix entry
    ``scaled = user * row_factor * col_factor``, pass
    ``unscale = 1/(row_factor*col_factor)`` (see
    :func:`_layer2_matrix_unscale`); for a row-bound/RHS scaled by
    ``row_factor`` pass ``unscale = 1/row_factor``.

    Rationale: Layer 2 is a lossless power-of-two conditioning
    transform, so "is this coefficient negligible" must be judged on the
    model's TRUE coefficient — not on the numerical-conditioning
    artifact.  Flooring a scaled magnitude with a user-space threshold
    silently drops structurally-essential coefficients that only *look*
    small after scaling (e.g. a ``1`` scaled to ``2**-14``), corrupting
    the LP.

    The replacement keeps array shape/length intact (it sets cells to
    ``0.0`` rather than dropping them), so downstream COO/CSC structure
    and ordering are preserved.
    """
    if threshold <= 0.0 or arr.size == 0:
        return arr
    mag = np.abs(arr) if unscale is None else np.abs(arr) * unscale
    out = np.where(mag < threshold, 0.0, arr)
    return out.astype(np.float64, copy=False)


def _objective_zero_floor(abs_threshold: float, rel_threshold: float, ref_max: float) -> float:
    """The user-space cutoff below which an objective coefficient is zeroed.

    ``max(abs_threshold, 2**floor(log2(rel_threshold * ref_max)))``, where
    ``ref_max`` is the largest user-space ``|coefficient|`` of any objective
    term (see :meth:`Problem.obj_coef_zero_threshold`).  The relative part is
    rounded DOWN to a power of two so that a binade-histogram range readout
    (:mod:`polar_high.autoscale._ranges`) reproduces the cut exactly without
    a second pass.  A non-positive threshold disables its part; ``0.0`` when
    both are off (or ``ref_max`` is not a positive finite number).
    """
    floor = abs_threshold if abs_threshold > 0.0 else 0.0
    if rel_threshold > 0.0 and math.isfinite(ref_max) and ref_max > 0.0:
        x = rel_threshold * ref_max
        if math.isfinite(x) and x > 0.0:
            _, e = math.frexp(x)  # x = m·2**e, m ∈ [0.5, 1)
            floor = max(floor, math.ldexp(0.5, e))  # 2**(e-1) <= x
    return floor


def _abs_finite_max(vals: np.ndarray, cur: float) -> float:
    """``max(cur, max |vals|)`` over the finite entries of ``vals``."""
    if vals.size == 0:
        return cur
    a = np.abs(vals)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return cur
    return max(cur, float(a.max()))


def _layer2_matrix_unscale(
    rows: np.ndarray,
    cols: np.ndarray,
    row_factor: np.ndarray | None,
    col_factor: np.ndarray | None,
) -> np.ndarray | None:
    """Per-entry user-space unscale multiplier ``1/(rf[row]*cf[col])``
    for a matrix given in ``(rows, cols)`` COO/CSC order, for use with
    :func:`_floor_small_coefs`'s ``unscale`` argument.

    ``rows`` / ``cols`` are the ABSOLUTE row / column ids of each entry
    (same length as the value array).  ``row_factor`` / ``col_factor``
    are the Layer-2 side vectors (``None`` when inactive).  Returns
    ``None`` when neither factor is active, so the caller floors on the
    raw (already user-space) magnitude with zero overhead.
    """
    if row_factor is None and col_factor is None:
        return None
    uns = np.ones(rows.shape[0], dtype=np.float64)
    if row_factor is not None:
        uns = uns / row_factor[rows]
    if col_factor is not None:
        uns = uns / col_factor[cols]
    return uns


# ---------------------------------------------------------------------------
# Solve-path memory profiling helper
#
# Activated by ``POLAR_HIGH_SOLVE_PROFILE=1``.  Mirrors the
# ``POLAR_HIGH_WRITE_MPS_PROFILE`` precedent in :meth:`Problem.write_mps`:
# tab-separated stderr lines, zero overhead when the env var is unset
# (one ``os.environ.get`` per :meth:`Problem.solve` call, no psutil
# import, no time.monotonic calls, no stderr output).
# ---------------------------------------------------------------------------


def _make_solve_profile_emitter():
    """Return ``(emit, enabled)`` where ``emit(phase, **extras)`` writes
    a ``[solve profile]`` tab-separated line to stderr, or ``(None, False)``
    when ``POLAR_HIGH_SOLVE_PROFILE`` is unset / psutil is missing.

    Shared by :meth:`Problem._solve_streaming` and
    :meth:`Problem._build_canonical_matrix` (when the latter is reached
    via :meth:`Problem._build_lp_arrays` on the non-streaming path).
    """
    if os.environ.get("POLAR_HIGH_SOLVE_PROFILE") != "1":
        return None, False
    try:
        import psutil as _ps
    except ImportError:
        sys.stderr.write(
            "[solve profile] psutil not installed — "
            "profiling disabled (install psutil to enable).\n"
        )
        sys.stderr.flush()
        return None, False
    _proc = _ps.Process()
    _state = {
        "t0": time.monotonic(),
        "prev_rss_gb": _proc.memory_info().rss / (1024**3),
    }

    def emit(phase: str, **extras: object) -> None:
        rss_gb = _proc.memory_info().rss / (1024**3)
        delta_gb = rss_gb - _state["prev_rss_gb"]
        _state["prev_rss_gb"] = rss_gb
        wall_s = time.monotonic() - _state["t0"]
        parts = [
            "[solve profile]",
            f"phase={phase}",
            f"rss_gb={rss_gb:.2f}",
            f"delta_gb={delta_gb:+.2f}",
            f"wall_s={wall_s:.2f}",
        ]
        for k, v in extras.items():
            parts.append(f"{k}={v}")
        sys.stderr.write("\t".join(parts) + "\n")
        sys.stderr.flush()

    return emit, True


# ---------------------------------------------------------------------------
# LP names in HiGHS
#
# HiGHS keeps its own copy of every column and row name (plus a name hash)
# for the life of the instance.  Solving never reads them; HiGHS' file
# writers do.  ``highs_names`` on :meth:`Problem.solve` / :class:`WarmProblem`
# chooses when the names are passed: ``"always"`` (right after the model is
# loaded), ``"auto"`` (just before ``run()``, only when an option in
# :data:`HIGHS_NAME_OPTIONS` is on) or ``"never"`` (only on an explicit
# ``pass_names_to_highs()`` call).  The Python-side ``Solution.col_names`` /
# ``row_names`` are the same in every mode.

#: HiGHS options that make ``run()`` write a file carrying LP names (the
#: solution, model, presolved model, basis and IIS model files).  A bool
#: option counts when ``True``, a file-name option when non-empty.
HIGHS_NAME_OPTIONS: tuple[str, ...] = (
    "write_solution_to_file",
    "write_model_to_file",
    "write_presolved_model_to_file",
    "write_basis_file",
    "write_iis_model_file",
)

_HIGHS_NAMES_MODES = ("always", "auto", "never")


def _check_highs_names(mode: str) -> str:
    if mode not in _HIGHS_NAMES_MODES:
        raise ValueError(f"highs_names must be one of {_HIGHS_NAMES_MODES}, got {mode!r}")
    return mode


def _highs_objective_factor(options: dict | None) -> float:
    """``2**N`` for the HiGHS ``user_objective_scale = N`` in ``options``
    (1.0 when it is not set).  ``N`` may be given as an int, a float or a
    numeric string, as HiGHS accepts it."""
    if not options or "user_objective_scale" not in options:
        return 1.0
    raw = options["user_objective_scale"]
    try:
        n = int(float(raw))
    except (TypeError, ValueError):
        # HiGHS rejects the value itself at setOptionValue; no factor.
        return 1.0
    return 2.0**n


def _highs_objective_options(problem: Problem, options: dict | None, n_options: dict | None = None):
    """``options`` with HiGHS' objective-valued options mapped from user
    units to what HiGHS compares (see
    :mod:`polar_high.objective_options`).

    ``n_options``: the dict whose ``user_objective_scale`` HiGHS will run
    with (default ``options``, the dict being applied).  Returns a new dict
    when an option changed, else ``options`` itself; never writes back into
    the Problem, so a re-solve translates the stored options afresh.
    """
    from .solvers._objective_options import has_objective_options, translate_objective_options

    if not has_objective_options("highs", options):
        return options
    transform = problem.objective_transform(
        "highs", "direct", n_options if n_options is not None else options
    )
    translated, _records = translate_objective_options("highs", options, transform)
    return translated


def highs_options_need_names(h: highspy.Highs) -> bool:
    """``True`` when an option in :data:`HIGHS_NAME_OPTIONS` is on in ``h``.

    Reads the instance's effective option values, so options set by any
    route (a stored options dict, a per-call dict, ``setOptionValue`` on
    the live handle) are seen.  An option this HiGHS build does not know
    is ignored."""
    ok = getattr(highspy.HighsStatus, "kOk", None)
    for key in HIGHS_NAME_OPTIONS:
        try:
            got = h.getOptionValue(key)
        except Exception:  # noqa: BLE001 — unknown option on this build
            continue
        if isinstance(got, tuple):
            status, val = got
            if ok is not None and status != ok:
                continue
        else:
            val = got
        if val:
            return True
    return False


# ---------------------------------------------------------------------------
# Enum-dtype-aware join helpers
#
# polars 1.40 refuses to join two columns of dtype ``pl.Enum`` when the
# Enums carry different categorical vocabularies — even when the values
# present in the rows would coerce cleanly.  Linear-programming DSLs
# routinely have this pattern: one Param defined on a subset of an
# axis, another on the superset, both named ``p`` (process), ``n``
# (node), etc.  The kernel can fix this automatically without losing
# the categorical semantics — we pick the wider Enum and cast the
# narrower side into it before the join.
#
# These helpers are intentionally generic — no domain assumptions
# (axis names, vocab contents, etc).  They sit at every internal
# ``.join`` site that takes axis-aware keys.
# ---------------------------------------------------------------------------


_Frame = pl.DataFrame | pl.LazyFrame


def _column_dtype(frame: _Frame, name: str) -> pl.DataType | None:
    """Return the dtype of column ``name`` in ``frame`` (eager or lazy),
    or ``None`` if the column is absent.  Uses ``collect_schema`` so
    lazy plans don't need to be materialised.
    """
    schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
    return schema.get(name)


def _align_enum_join_keys(
    left: _Frame,
    right: _Frame,
    on: list[str] | tuple[str, ...],
) -> tuple[_Frame, _Frame]:
    """Align dtypes of shared join keys so polars's strict Enum check
    doesn't reject otherwise-compatible joins.

    For each key in ``on``:

    * If both sides have the same dtype, no change.
    * If both are ``pl.Enum`` and one's categories ⊆ the other's,
      cast the narrower side to the wider Enum dtype (``strict=False``
      — values outside the wider vocab become null, which inner / left
      joins drop or surface naturally).
    * If both are ``pl.Enum`` but neither vocab is a subset of the
      other, raise a clear ``ValueError`` pointing the caller to align
      explicitly (e.g. cast both sides to ``pl.Utf8`` or to a
      pre-built union Enum).
    * If one side is ``pl.Enum`` and the other is ``pl.Utf8`` /
      ``pl.String``, cast the string side to the Enum dtype
      (``strict=False``).
    * Other dtype mismatches are left untouched; polars's normal
      coercion rules apply (typically a clear error from polars).

    Returns the (possibly transformed) ``(left, right)`` pair.  Both
    eager and lazy frames are supported and the same kind is returned
    as was passed in.
    """
    if not on:
        return left, right
    left_out = left
    right_out = right
    for key in on:
        lt = _column_dtype(left_out, key)
        rt = _column_dtype(right_out, key)
        if lt is None or rt is None or lt == rt:
            continue
        l_is_enum = isinstance(lt, pl.Enum)
        r_is_enum = isinstance(rt, pl.Enum)
        if l_is_enum and r_is_enum:
            l_cats = set(lt.categories.to_list())
            r_cats = set(rt.categories.to_list())
            if l_cats <= r_cats:
                left_out = left_out.with_columns(pl.col(key).cast(rt, strict=False))
            elif r_cats <= l_cats:
                right_out = right_out.with_columns(pl.col(key).cast(lt, strict=False))
            else:
                raise ValueError(
                    f"cannot align Enum dtypes on join key {key!r}: "
                    f"left categories {sorted(l_cats)} and right "
                    f"categories {sorted(r_cats)} have no subset "
                    "relation. Cast one or both sides to a common "
                    "dtype before joining (e.g. pl.Utf8, or build a "
                    "union Enum and cast both sides to it)."
                )
        elif l_is_enum and rt in (pl.Utf8, pl.String):
            right_out = right_out.with_columns(pl.col(key).cast(lt, strict=False))
        elif r_is_enum and lt in (pl.Utf8, pl.String):
            left_out = left_out.with_columns(pl.col(key).cast(rt, strict=False))
        # else: leave untouched; polars's normal coercion handles it.
    return left_out, right_out


def _aligned_join(
    left: _Frame,
    right: _Frame,
    *,
    on: list[str] | tuple[str, ...] | None = None,
    left_on: list[str] | tuple[str, ...] | None = None,
    right_on: list[str] | tuple[str, ...] | None = None,
    how: str = "inner",
    suffix: str = "_right",
    coalesce: bool | None = None,
) -> _Frame:
    """Wrap ``polars.DataFrame.join`` / ``LazyFrame.join`` with
    automatic Enum-dtype alignment on shared keys.  See
    :func:`_align_enum_join_keys` for the alignment rules.

    Only ``on`` joins are alignment-aware (the common case in the
    kernel — symmetric join keys).  ``left_on`` / ``right_on`` joins
    pass through unchanged: by definition their key columns are named
    differently, so polars's strict Enum check fires per-column and a
    caller-side cast is the only consistent fix.
    """
    if on is not None:
        on_list = [on] if isinstance(on, str) else list(on)
        left, right = _align_enum_join_keys(left, right, on_list)
        kwargs: dict = {"on": on_list, "how": how, "suffix": suffix}
        if coalesce is not None:
            kwargs["coalesce"] = coalesce
        return left.join(right, **kwargs)
    kwargs = {"left_on": left_on, "right_on": right_on, "how": how, "suffix": suffix}
    if coalesce is not None:
        kwargs["coalesce"] = coalesce
    return left.join(right, **kwargs)


# ---------------------------------------------------------------------------
# Core types


def _dedup_sum_coo(
    r: np.ndarray, c: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum the values of duplicate ``(r, c)`` pairs of a COO triple list.

    Deterministic: the triples are stably sorted by ``(r, c)`` and each group is summed in its production
    order (``np.add.reduceat``), so a group of three or more coefficients (e.g. ``+a``, ``−a``, ``ε`` on one
    column, whose float sum depends on the order) gives the same bits in every process — unlike a hash
    ``group_by``, whose within-group order is not fixed.  Returns ``(r, c, v)`` sorted by ``(r, c)``,
    ``v`` float64."""
    if r.size == 0:
        return r, c, np.asarray(v, dtype=np.float64)
    order = np.lexsort((c, r))  # stable: ties keep production order
    rs, cs = r[order], c[order]
    vs = np.asarray(v, dtype=np.float64)[order]
    new_group = np.empty(rs.size, dtype=bool)
    new_group[0] = True
    new_group[1:] = (rs[1:] != rs[:-1]) | (cs[1:] != cs[:-1])
    starts = np.flatnonzero(new_group)
    return rs[starts], cs[starts], np.add.reduceat(vs, starts)


class Param:
    """A parameter table.  ``frame`` carries columns ``*dims, value``.

    Stored internally as a ``polars.LazyFrame`` so that chained algebra
    ops (``Param * Param``, ``Param + Param`` etc.) defer materialization
    until a consumer reads ``.frame`` or the engine collects in
    ``Problem.solve``.  The ``.frame`` property caches the eager
    DataFrame on first read — flextool reads ``.frame.rename(...)``
    repeatedly off the same Param so we want that to be cheap.

    ``name`` (optional) is a logical Param identifier (e.g. "p_inflow").
    It is opt-in metadata used by :class:`WarmProblem`'s Param-tracked
    auto-update (``declare_mutable`` / ``update_param``).  When unset,
    Params are anonymous and carry no tracking overhead.

    ``_sources`` records constituent named Params for composite results
    of ``Param * Param`` / ``Param / Param``.  Each entry is
    ``(param_name, dims_tuple, direction)`` where direction is +1 if the
    Param contributes to the numerator and -1 if to the denominator.
    Anonymous-only chains have ``_sources is None``.

    ``_op`` records the operation tree of a ``Param ⊗ Param`` composite
    and of scalar multiples / quotients (see :func:`_param_tree`); ``None``
    for a leaf — a frame-constructed Param or a ``Param + Param`` /
    ``Param + float`` result.  :func:`_prune_composite_lazy` uses it to
    rebuild an expanding product with every leaf semi-joined to a consuming
    term's keys (same association, same per-cell arithmetic).
    """

    __slots__ = ("dims", "lazy", "_frame_cache", "name", "_sources", "_value_scalar", "_op")

    def __init__(
        self,
        dims: tuple[str, ...],
        frame: pl.DataFrame | pl.LazyFrame,
        name: str | None = None,
        _sources: list[tuple[Param, int]] | None = None,
        _value_scalar: float = 1.0,
        _op: tuple | None = None,
    ):
        # accept either eager or lazy; store as lazy
        if isinstance(frame, pl.LazyFrame):
            lf = frame
            cols = lf.collect_schema().names()
        else:
            lf = frame.lazy()
            cols = frame.columns
        if "value" not in cols:
            raise ValueError(f"Param frame missing 'value' column; got {cols}")
        for d in dims:
            if d not in cols:
                raise ValueError(f"Param frame missing dim column {d!r}")
        self.dims = tuple(dims)
        self.lazy = lf.select(*dims, "value")
        self._frame_cache = None
        self.name = name
        self._sources = _sources
        # ``_value_scalar`` records the cumulative constant scalar
        # multiplied into / divided out of ``self.lazy``'s value column
        # outside the Param-chain factorisation.  Mirrors
        # :class:`_Term`'s ``coef_scalar``: when a Param composite is
        # rebuilt by the RHS prune-down by walking ``_sources`` and
        # joining each atomic Param's ``.lazy``, the scalar accumulated
        # by ``Param.__mul__(int/float)`` / ``Param.__truediv__
        # (int/float)`` / ``Param.__neg__`` is folded into the running
        # value via this field rather than re-walking the source list.
        # Atomic Params start at 1.0; composite chains multiply scalars
        # together (or invert for division).
        self._value_scalar = float(_value_scalar)
        self._op = _op

    def _own_sources(self) -> list[tuple[Param, int]] | None:
        """Return the list of ``(Param, direction)`` sources that this
        Param contributes when multiplied into a Var/Expr.  An anonymous
        composite uses ``_sources``; a named atomic Param contributes
        ``[(self, +1)]``.  Returns None when there is nothing to
        track."""
        if self._sources is not None:
            return self._sources
        if self.name is not None:
            return [(self, 1)]
        return None

    @property
    def frame(self) -> pl.DataFrame:
        """Eager DataFrame view; collects on first read, then caches."""
        if self._frame_cache is None:
            self._frame_cache = collect_in_join_order(self.lazy)
        return self._frame_cache

    @classmethod
    def scalar(cls, value: float) -> Param:
        return cls((), pl.DataFrame({"value": [float(value)]}))

    def __repr__(self) -> str:
        return f"Param(dims={self.dims}, n={self.frame.height})"

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Param(
                self.dims,
                _param_scalar_lazy(self.lazy, "smul", float(other)),
                _sources=self._sources_for_propagation(),
                _value_scalar=self._value_scalar * float(other),
                _op=_param_scalar_node(self, "smul", float(other)),
            )
        if isinstance(other, Param):
            lazy, new_dims = _param_binop_lazy(self.lazy, self.dims, other.lazy, other.dims, "mul")
            merged = _merge_param_sources(
                self._sources_for_propagation(), other._sources_for_propagation(), flip_other=False
            )
            return Param(
                new_dims,
                lazy,
                _sources=merged,
                _value_scalar=self._value_scalar * other._value_scalar,
                _op=_param_binop_node(self, other, "mul", new_dims),
            )
        if isinstance(other, (Var, Expr)):
            return other * self
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return Param(
                self.dims,
                _param_scalar_lazy(self.lazy, "sdiv", float(other)),
                _sources=self._sources_for_propagation(),
                _value_scalar=self._value_scalar / float(other),
                _op=_param_scalar_node(self, "sdiv", float(other)),
            )
        if isinstance(other, Param):
            lazy, new_dims = _param_binop_lazy(self.lazy, self.dims, other.lazy, other.dims, "div")
            merged = _merge_param_sources(
                self._sources_for_propagation(), other._sources_for_propagation(), flip_other=True
            )
            return Param(
                new_dims,
                lazy,
                _sources=merged,
                _value_scalar=self._value_scalar / other._value_scalar,
                _op=_param_binop_node(self, other, "div", new_dims),
            )
        return NotImplemented

    def _sources_for_propagation(self) -> list[tuple[Param, int]] | None:
        """Return the constituent ``(Param, direction)`` list that this
        Param should contribute when merged into a chain via
        :meth:`__mul__` / :meth:`__truediv__`.

        Both named and anonymous atomic Params return ``[(self, +1)]``
        so the chain rebuild in the prune-down branches (RHS in
        :meth:`Problem._build_canonical_matrix`; LHS via
        :func:`_build_lhs_pruned_plan`) walks every constituent.
        Previously anonymous atomic Params returned ``None`` and were
        silently dropped by :func:`_merge_param_sources` — the
        composite's ``.lazy`` still carried their contribution, but the
        prune-down rebuilt the chain without them, producing the wrong
        coefficient/RHS value (off by the anonymous Param's value).

        Returns ``None`` only when ``_sources`` is explicitly ``None``
        AND ``self`` has nothing to contribute — currently never (the
        anonymous case now returns ``[(self, +1)]``).  Composite Params
        already carry their merged ``_sources``."""
        if self._sources is not None:
            return self._sources
        return [(self, 1)]

    def __neg__(self) -> Param:
        return self * -1.0

    def __add__(self, other):
        if isinstance(other, (int, float)):
            return Param(self.dims, self.lazy.with_columns(value=pl.col("value") + float(other)))
        if isinstance(other, Param):
            shared = [d for d in self.dims if d in other.dims]
            new_dims = tuple(dict.fromkeys(self.dims + other.dims))
            # Param + Param uses a full-outer join with 0-fill so a sparse
            # Param added to a dense Param does not drop the dense rows
            # outside the sparse key set.  (Cf. __mul__ / __truediv__ which
            # keep inner-join semantics — multiplying by a sparse Param IS
            # a legitimate "apply where defined" filter.)
            if shared:
                left_lf, right_lf = _align_enum_join_keys(self.lazy, other.lazy, shared)
                j = left_lf.join(right_lf, on=shared, how="full", suffix="__r", coalesce=True)
            else:
                j = self.lazy.join(other.lazy, how="cross", suffix="__r")
            return Param(
                new_dims,
                j.with_columns(
                    value=(pl.col("value").fill_null(0.0) + pl.col("value__r").fill_null(0.0))
                ).select(*new_dims, "value"),
            )
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other if isinstance(other, Param) else -float(other))

    def __rsub__(self, other):
        return (-self) + other


# ---------------------------------------------------------------------------
# Composite-Param operation tree and its pruned rebuild
#
# A node is ``(kind, dims, a, b, expanding, has_div)``:
#   * ``("leaf", dims, lazy, None, False, False)`` — a Param without an op tree;
#   * ``("mul"|"div", dims, left_node, right_node, expanding, has_div)``;
#   * ``("smul"|"sdiv", dims, child_node, scalar, expanding, has_div)``.
# ``expanding`` is True when some node of the tree is a cross join of two
# dimensioned children or a join whose output dims equal neither child's
# dims — the shapes polars cannot narrow by pushing the consuming term's keys
# through the plan.  ``has_div`` is True when some node divides: polars picks
# its float-division kernel by operand length (a length-1 / broadcast divisor
# is applied as a multiply by its reciprocal, ≠ the quotient in the last bit),
# so a quotient is only reproducible bit for bit on operands of the original
# length, and a tree that divides is never pruned.  Products are exact under
# either kernel.  A node holds the leaves' ``lazy`` plans (already referenced
# by the composite's own plan), never the Param objects, so an intermediate
# Param's cached ``.frame`` is not kept alive by the tree.


def _param_binop_lazy(
    l_lf: pl.LazyFrame,
    l_dims: tuple[str, ...],
    r_lf: pl.LazyFrame,
    r_dims: tuple[str, ...],
    op: str,
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """Join two Param plans and combine their values: ``value * value__r``
    (``op == "mul"``) or ``value / value__r`` (``op == "div"``).

    Inner join on the shared dims (Enum keys aligned), cross join when there
    are none.  Shared by ``Param.__mul__`` / ``Param.__truediv__`` and by
    :func:`_prune_composite_lazy`, so a pruned rebuild combines exactly the
    same operands in exactly the same left/right roles.  Returns
    ``(lazy, new_dims)``.
    """
    shared = [d for d in l_dims if d in r_dims]
    new_dims = tuple(dict.fromkeys(tuple(l_dims) + tuple(r_dims)))
    if shared:
        left_lf, right_lf = _align_enum_join_keys(l_lf, r_lf, shared)
        j = left_lf.join(right_lf, on=shared, how="inner", suffix="__r")
    else:
        j = l_lf.join(r_lf, how="cross", suffix="__r")
    if op == "mul":
        val = pl.col("value") * pl.col("value__r")
    else:
        val = pl.col("value") / pl.col("value__r")
    return j.with_columns(value=val).select(*new_dims, "value"), new_dims


def _reciprocal(s: float) -> float:
    """``1 / s`` with IEEE semantics (``±inf`` for ``±0``, ``0`` for ``±inf``, ``nan`` for ``nan``).

    A column divided by a scalar is computed as a multiply by this reciprocal (:func:`_div_by_scalar`)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(1.0) / np.float64(s))


def _div_by_scalar(col: pl.Expr, s: float) -> pl.Expr:
    """``col / s`` as ``col * (1 / s)``, the same bits in every row whatever the chunk layout.

    polars divides a column by a literal per chunk: a chunk of one row gets the true quotient, a longer one
    a multiply by the reciprocal — the two differ in the last bit for about half of all values.  How a
    collected join or a streaming query is chunked changes from run to run (and between the plain and the
    pruned plan of the same Param), so ``pl.col(...) / s`` gave a value different bits in different runs.
    A multiply by the reciprocal is the same in every row and every layout, and it is what polars computes
    for every row of a chunk longer than one; ``Expr / float`` has always done it."""
    return col * _reciprocal(s)


def _param_scalar_lazy(lf: pl.LazyFrame, op: str, s: float) -> pl.LazyFrame:
    """``value * s`` (``op == "smul"``) or ``value / s`` (``op == "sdiv"``, a multiply by ``1 / s``:
    :func:`_div_by_scalar`)."""
    if op == "smul":
        return lf.with_columns(value=pl.col("value") * s)
    return lf.with_columns(value=_div_by_scalar(pl.col("value"), s))


def _param_tree(p: Param) -> tuple:
    """The op-tree node of ``p``: its ``_op``, or a leaf node over ``p.lazy``."""
    if p._op is not None:
        return p._op
    return ("leaf", p.dims, p.lazy, None, False, False)


def _param_binop_node(left: Param, right: Param, op: str, new_dims: tuple[str, ...]) -> tuple:
    """Op-tree node of ``left (op) right``."""
    lt, rt = _param_tree(left), _param_tree(right)
    out = set(new_dims)
    expanding = bool(lt[4] or rt[4] or (out != set(left.dims) and out != set(right.dims)))
    return (op, tuple(new_dims), lt, rt, expanding, bool(op == "div" or lt[5] or rt[5]))


def _param_scalar_node(p: Param, op: str, s: float) -> tuple:
    """Op-tree node of ``p (op) s``."""
    c = _param_tree(p)
    return (op, p.dims, c, s, c[4], bool(op == "sdiv" or c[5]))


def _composite_prune_disabled() -> bool:
    """Return True when ``POLAR_HIGH_DISABLE_COMPOSITE_PRUNE=1``.

    Escape hatch for :func:`_prune_composite_lazy`: a ``Var × Param`` /
    ``Expr × Param`` term then joins the composite Param's own plan
    verbatim, exactly as before the pruning existed."""
    return os.environ.get("POLAR_HIGH_DISABLE_COMPOSITE_PRUNE") == "1"


def _composite_prune_applies(factor: Param, shared: list[str]) -> bool:
    """True when a term multiplying by ``factor`` on ``shared`` gets the
    pruned rebuild: ``factor`` is an expanding composite without a division,
    the join has shared keys and the escape hatch is off.  Pure-filter
    products and trees that divide keep their plan."""
    node = factor._op
    return (
        bool(shared)
        and node is not None
        and bool(node[4])
        and not node[5]
        and not _composite_prune_disabled()
    )


def _composite_key_sources(
    t: _Term, use_lazy: pl.LazyFrame, shared: list[str]
) -> list[pl.LazyFrame]:
    """Frames whose distinct projections bound the rows of term ``t`` on
    ``shared``, for :func:`_prune_composite_lazy`.

    A term that still carries its ``var_source`` has rows drawn from the
    Var's frame, joined to its map-effect Where frames and filtered by its
    pure-filter Where frames; each of those frames (all small or already
    materialised) bounds the columns it carries, so the keys never
    re-execute the term's own plan.  Any other term falls back to its own
    rows after the deferred pure-filter Wheres (every ``t.lazy`` consumer
    re-applies them, so no surviving row is lost)."""
    if t.var_source is None:
        return [_apply_where_frames(use_lazy.select(shared), shared, t.where_frames)]
    sources = [t.var_source.frame.lazy()]
    sources.extend(t.where_frames or ())
    sources.extend(mf for mf, _extras in (_rebuild_map_frames(t) or ()))
    return sources


def _semi_join_labels(
    lazy: pl.LazyFrame, other: pl.LazyFrame, on: list[str], schema: pl.Schema | None = None
) -> pl.LazyFrame:
    """``lazy`` without the rows whose labels on ``on`` are not in ``other``: a bound that saves work, for
    rows that a later join drops anyway.

    The keys are cast to the types of ``lazy`` (a label its type does not have becomes null and matches
    nothing), never the other way.  So the bound cannot fail where the join itself does not, for example
    on Enums that nest in the type the join gives them but not in each other, and it leaves the types that
    the later joins meet as they were."""
    schema = lazy.collect_schema() if schema is None else schema
    keys = other.select(on).unique()
    key_schema = keys.collect_schema()
    casts = [pl.col(c).cast(schema[c], strict=False) for c in on if key_schema[c] != schema[c]]
    if casts:
        keys = keys.with_columns(*casts)
    return lazy.join(keys, on=on, how="semi", maintain_order="left")


def _prune_composite_lazy(
    node: tuple, key_sources: list[pl.LazyFrame], key_cols: list[str]
) -> pl.LazyFrame:
    """Rebuild a composite Param's plan from its op tree with every leaf
    narrowed to the consuming term's keys.

    For each frame in ``key_sources`` (each a superset bound of the term's
    rows on the columns it carries), a leaf whose dims meet both
    ``key_cols`` and that frame's columns is semi-joined (left order kept)
    to the frame's distinct projection onto those dims; the keys are cast
    to the leaf's dtypes, the leaf is never re-typed, so every node's schema
    — and the Enum alignment the binary ops apply — is unchanged.  Nodes are
    re-applied through :func:`_param_binop_lazy` / :func:`_param_scalar_lazy`
    in the original association and left/right roles.

    A composite row survives the term's inner join only if its projection
    onto ``key_cols`` is among the term's keys, hence within every bound;
    each leaf contributes its own projection of that row, so the semi-joins
    drop only rows that never survive, and every surviving cell is computed
    from the same leaf values by the same operations — bit-identical
    coefficients.
    """
    kind, dims, a, b, _expanding, _has_div = node
    if kind == "leaf":
        out = a
        leaf_schema = None
        for src in key_sources:
            src_schema = src.collect_schema()
            k = [d for d in dims if d in key_cols and d in src_schema]
            if not k:
                continue
            if leaf_schema is None:
                leaf_schema = a.collect_schema()
            out = _semi_join_labels(out, src, k, leaf_schema)
        return out
    if kind in ("mul", "div"):
        left = _prune_composite_lazy(a, key_sources, key_cols)
        right = _prune_composite_lazy(b, key_sources, key_cols)
        lazy, _ = _param_binop_lazy(left, a[1], right, b[1], kind)
        return lazy.select(*dims, "value")
    child = _prune_composite_lazy(a, key_sources, key_cols)
    return _param_scalar_lazy(child, kind, b).select(*dims, "value")


def _collect_streaming(plan: pl.LazyFrame) -> pl.DataFrame:
    """Collect a lazy plan via the polars streaming engine, with
    fallbacks to the legacy ``streaming=True`` kwarg and plain
    ``collect()``.  Shared by ``_build_canonical_matrix`` and
    ``WarmProblem._initial_build``'s tracked-source second pass.  Joins
    run in their written order (:mod:`polar_high._collect`).
    """
    return collect_streaming_in_join_order(plan)


def _apply_where_frames(
    lazy: pl.LazyFrame,
    dims: tuple[str, ...] | list[str],
    where_frames: tuple[pl.LazyFrame, ...] | None,
) -> pl.LazyFrame:
    """Bake deferred :func:`Where` filter frames into ``lazy``.

    For each frame ``wf`` in ``where_frames`` (typically recorded by the
    pure-filter branch of :func:`Where`), compute the intersection of
    ``wf``'s columns with ``dims`` and semi-join on the shared keys.
    Frames with no shared dim are no-ops (the filter does not constrain
    this lazy plan's row set).  Used by Sum / Lag / LHS fallback paths
    to apply pending filters when leaf-rebuild prune-down can't fire.
    Mirrors :func:`_build_lhs_pruned_plan`'s use of
    :func:`_align_enum_join_keys` so Enum dtype mismatches don't slip
    through as silent correctness bugs.
    """
    if where_frames is None:
        return lazy
    dim_set = set(dims)
    for wf in where_frames:
        wf_cols = wf.collect_schema().names()
        shared = [c for c in wf_cols if c in dim_set]
        if not shared:
            continue
        keys = wf.select(shared).unique()
        lazy_a, keys_a = _align_enum_join_keys(lazy, keys, shared)
        lazy = lazy_a.join(keys_a, on=shared, how="semi")
    return lazy


def _apply_where_map_frames(
    lazy: pl.LazyFrame,
    dims: tuple[str, ...] | list[str],
    where_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None,
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """Bake deferred map-effect :func:`Where` frames into ``lazy``.

    Each entry is ``(map_frame_lf, extras_frozenset)`` recorded by the
    map-effect branch of :func:`Where` (a frame whose columns introduce
    new open dims the expr did not carry, e.g. ``flow_to_n`` mapping
    ``(p, source, sink) → n``).  For each entry we inner-join the map
    frame onto ``lazy`` on the columns physically present in ``lazy``
    (filter + duplicate per matching row, exactly what the eager
    map-Where did), extending ``dims`` with the entry's extras in the
    frame's column order.  Returns ``(new_lazy, new_dims)``.

    Mirror of :func:`_apply_where_frames` but inner-join (not semi) and
    dim-extending.  Used by Sum / Lag / consumer-fallback paths and by
    :func:`_build_lhs_pruned_plan`'s final assembly step.  No-op (returns
    ``lazy`` plus ``tuple(dims)``) when ``where_map_frames`` is ``None``
    — the common case.

    The ``shared`` set is computed against the lazy plan's ACTUAL schema,
    not the claimed ``dims``: at deferral time the dim claim is recorded
    in ``_Term.dims`` but ``lazy`` does not yet physically carry the
    extras column until this bake.  When a frame shares no column with
    the lazy plan but has non-empty extras, we cross-join so the extras
    columns actually land (mirror of the latent-bug fix in
    :func:`Where`'s eager map-effect branch).
    """
    if where_map_frames is None:
        return lazy, tuple(dims)
    current_dims = list(dims)
    lazy_cols = set(lazy.collect_schema().names())
    for mf, extras in where_map_frames:
        mf_cols = mf.collect_schema().names()
        shared = [c for c in mf_cols if c in lazy_cols]
        if shared:
            lazy_a, mf_a = _align_enum_join_keys(lazy, mf, shared)
            lazy = lazy_a.join(mf_a, on=shared, how="inner")
        elif extras:
            lazy = lazy.join(mf, how="cross")
        # Preserve frame-column order — extras is an (unordered)
        # frozenset, so re-iterate the frame's column list.
        ordered_extras = [c for c in mf_cols if c in extras]
        for c in ordered_extras:
            if c not in current_dims:
                current_dims.append(c)
        for c in mf_cols:
            lazy_cols.add(c)
    return lazy, tuple(current_dims)


def _check_filter_types(
    lazy: pl.LazyFrame, dims: tuple[str, ...] | list[str], where_frames: Iterable[pl.LazyFrame]
) -> None:
    """Raise the ``ValueError`` of :func:`_align_enum_join_keys` for a filter whose Enum neither holds nor
    is held by the Enum of the term's column."""
    for wf in where_frames:
        _align_enum_join_keys(lazy, wf, [d for d in wf.collect_schema().names() if d in dims])


def _filter_in_chain(
    acc: pl.LazyFrame, dims: list[str], where_frames: tuple[pl.LazyFrame, ...]
) -> pl.LazyFrame:
    """:func:`_apply_where_frames` in the middle of a rebuild.  A later Param can still give a column a
    wider Enum, so a filter that does not align yet filters by label; the types are checked at the end of
    the chain."""
    for wf in where_frames:
        try:
            acc = _apply_where_frames(acc, dims, (wf,))
        except ValueError:
            acc = _semi_join_labels(acc, wf, [d for d in wf.collect_schema().names() if d in dims])
    return acc


def _filter_added_dims(
    lazy: pl.LazyFrame,
    dims: tuple[str, ...] | list[str],
    where_frames: list[pl.LazyFrame],
    check: bool = True,
) -> pl.LazyFrame:
    """Apply the pure filters that had to wait for a map frame to add their dim.

    Such a filter leaves the label types alone: with the filter's type, a column could fail to align with
    the next filter or with the constraint, although each of them nests in the type it had.  A filter that
    does not nest with the column itself is an error, as in :func:`_apply_where_frames`; ``check=False``
    leaves that to a later :func:`_check_filter_types`."""
    if check:
        _check_filter_types(lazy, dims, where_frames)
    for wf in where_frames:
        shared = [d for d in wf.collect_schema().names() if d in dims]
        if shared:
            lazy = _semi_join_labels(lazy, wf, shared)
    return lazy


def _apply_deferred_wheres(
    lazy: pl.LazyFrame,
    dims: tuple[str, ...] | list[str],
    where_frames: tuple[pl.LazyFrame, ...] | None,
    where_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None,
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """Bake all deferred :func:`Where` frames of a term into ``lazy``; returns ``(lazy, dims)``.

    A pure filter may be on a dim that a map-effect frame adds
    (``Where(Where(v, n_t), some_t)``), so the filters whose columns ``lazy``
    has go first (they make the map join smaller) and the others after the
    map frames.  Every consumer of a term's ``lazy`` goes through here."""
    if where_map_frames is None:
        return _apply_where_frames(lazy, dims, where_frames), tuple(dims)
    have = set(lazy.collect_schema().names())
    first, after = [], []
    for wf in where_frames or ():
        (first if have.issuperset(wf.collect_schema().names()) else after).append(wf)
    lazy = _apply_where_frames(lazy, dims, tuple(first))
    lazy, out_dims = _apply_where_map_frames(lazy, dims, where_map_frames)
    return _filter_added_dims(lazy, out_dims, after), out_dims


def _rebuild_map_frames(
    t: _Term,
) -> tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None:
    """All map-effect frames of ``t`` in the order they were written: those its ``lazy`` already holds
    and the pending ones.  A rebuild from ``var_source`` needs every one of them."""
    return ((t.baked_map_frames or ()) + (t.where_map_frames or ())) or None


def _bake_map_before_mul(
    t: _Term,
    factor_dims: tuple[str, ...],
) -> tuple[
    pl.LazyFrame,
    tuple[str, ...],
    tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None,
    tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None,
]:
    """Decide whether a Param multiply must bake the term's pending
    map-effect Where frames before the join.

    A deferred map-effect frame leaves ``t.dims`` claiming the extras
    columns, but ``t.lazy`` does not physically carry them yet.  If the
    multiplying factor's dims overlap any of those pending extras, the
    post-Where dim set is the source of truth for ``shared`` — we MUST
    bake the map frames first so ``t.lazy`` carries the extras columns
    before the Param join (correctness).  Otherwise the deferral
    propagates through unchanged (the win — the leaf-rebuild can still
    defer the map-join).

    Returns ``(use_lazy, use_dims, out_where_map_frames,
    out_baked_map_frames)``.  A frame baked here leaves the pending frames
    but stays in the term's recipe as a baked one: ``var_source`` survives
    the multiply, and a rebuild from it has to join the frame again.
    """
    if t.where_map_frames is None:
        return t.lazy, t.dims, None, t.baked_map_frames
    pending_extras: frozenset[str] = frozenset().union(
        *(extras for (_, extras) in t.where_map_frames)
    )
    if pending_extras and (set(factor_dims) & pending_extras):
        baked_lazy, baked_dims = _apply_where_map_frames(t.lazy, t.dims, t.where_map_frames)
        return baked_lazy, baked_dims, None, _rebuild_map_frames(t)
    return t.lazy, t.dims, t.where_map_frames, t.baked_map_frames


def _join_map_frames(
    acc: pl.LazyFrame,
    acc_dims: list[str],
    map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...],
    where_frames: tuple[pl.LazyFrame, ...] | None,
) -> tuple[pl.LazyFrame, list[str]]:
    """Join ``map_frames`` onto the accumulator of :func:`_build_lhs_pruned_plan`, then apply the pure
    filters on a dim they added (the accumulator's own dims are filtered already)."""
    acc, dims = _apply_where_map_frames(acc, acc_dims, map_frames)
    added = set(dims) - set(acc_dims)
    late = [wf for wf in where_frames or () if added.intersection(wf.collect_schema().names())]
    return _filter_added_dims(acc, dims, late, check=False), list(dims)


def _keep_labels_of(
    lazy: pl.LazyFrame,
    dims: list[str] | tuple[str, ...],
    map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...],
    row_index_lf: pl.LazyFrame | None = None,
    axis_cols: list[str] | tuple[str, ...] = (),
) -> pl.LazyFrame:
    """The rows of ``lazy`` whose labels are in the constraint's rows, when given, and in every map frame: a
    semi-join with each on the dims in common."""
    bounds = [] if row_index_lf is None else [(row_index_lf, list(axis_cols))]
    bounds.extend((mf, mf.collect_schema().names()) for mf, _ in map_frames)
    for other, names in bounds:
        on = [d for d in dims if d in names]
        if on:
            lazy = _semi_join_labels(lazy, other, on)
    return lazy


def _widen_by_row_index(
    acc: pl.LazyFrame,
    acc_dims: list[str],
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...],
    factor: Param,
) -> pl.LazyFrame:
    """Give the accumulator the dims that ``map_frames`` add, with only the labels that can reach a row of
    the constraint: the constraint's own keys, narrowed to those that the frames and ``factor`` have.

    Joined straight on, a frame that is wide in a new dim makes ``|Var| x |frame|`` rows of which a sparse
    ``factor`` or constraint keeps a few.  The keys are distinct, so they change no multiplicity; the caller
    joins the frames after this, on all their columns, which filters and repeats rows as the frames say."""
    extras = [c for c in axis_cols if any(c in e for _, e in map_frames)]
    if len(extras) < len(frozenset().union(*(e for _, e in map_frames))):
        return acc  # a dim that the constraint does not have: nothing to narrow by
    shared = [d for d in acc_dims if d in axis_cols]
    cols = shared + extras
    keys = _keep_labels_of(row_index_lf.select(cols).unique(), cols, map_frames)
    on = [c for c in cols if c in factor.dims]
    keys = _semi_join_labels(keys, factor.lazy, on)
    # The accumulator keeps its types, and an added dim gets the type of its frame, as if the frame had
    # been joined straight on.
    types = {c: t for c, t in acc.collect_schema().items() if c in shared}
    for mf, added in map_frames:
        types |= {c: t for c, t in mf.collect_schema().items() if c in added}
    keys = keys.with_columns(pl.col(c).cast(types[c], strict=False) for c in cols)
    if shared:
        return acc.join(keys, on=shared, how="inner")
    return acc.join(keys, how="cross")


def _build_lhs_pruned_plan(
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    var_source: Var,
    param_sources: list[tuple[Param, int]],
    on: list[str],
    coef_scalar: float = 1.0,
    where_frames: tuple[pl.LazyFrame, ...] | None = None,
    where_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None = None,
) -> pl.LazyFrame:
    """Rebuild a Var × Param … LHS term as a prune-down chain, mirroring
    the RHS prune-down in :meth:`Problem._build_canonical_matrix`.

    The fully-merged ``term.lazy`` produced by :meth:`Var.__mul__` +
    :meth:`Expr.__mul__` is a chain of inner joins ``Var ⋈ P1 ⋈ P2 …``.
    For wide constraint families with multi-Param chains, that inner
    join chain can materialise wide intermediates the polars optimizer
    does not push the row_index semi-join through (the same bug class
    the RHS prune-down fixes).  Here we rebuild the chain step by step,
    starting from ``row_index ⋈ Var.frame`` (bounded by the constraint's
    row_index key set) and joining each atomic Param one at a time —
    each step's row count is bounded by the row_index projection.

    Returns a lazy plan with columns ``(_rid, col_id, coef)`` ready to
    collect.  Callers handle the streaming collect + side-vector BAKE
    pass.  ``on`` is the join key (intersection of term.dims and
    axis_cols) used to attach the resulting per-cell rows back to
    row_index — same semantics as the unpruned path's
    ``row_index ⋈ term.lazy`` final join.

    ``where_frames`` carries deferred filter frames recorded by
    pure-filter :func:`Where` (see :func:`_apply_where_frames`).  They
    are baked into the rebuilt chain at two points: against ``var_lf``
    up front (narrows the seed) and against each atomic accumulator
    step (narrows mid-chain when a later filter shares a dim that
    enters via a Param).  Both steps semi-join only — they never alter
    coef values, only the row set the rebuilt chain spans.

    ``where_map_frames`` carries deferred *map-effect* :func:`Where`
    frames.  Each entry is ``(frame_lf, extras_frozenset)``.  Their
    shared cols narrow the seed AND each per-atomic accumulator via
    semi-join (exactly like ``where_frames``); the dim-extending
    inner-join (which produces the extras columns) is applied via
    :func:`_apply_where_map_frames` as late as it can be: with the first
    Param that has one of the frame's extras (right after it when it has all
    of them, else before it; both narrowed by the constraint, so that no
    join has the size of Var times frame), otherwise AFTER the chain rebuild, just before
    the final row_index attach — at which point ``on`` may include the
    extras columns (they are now present in the accumulator).  A caller
    passes all map frames of the term (:func:`_rebuild_map_frames`).
    """
    var_dims = list(var_source.dims)
    var_on = [d for d in var_dims if d in axis_cols]
    var_lf = var_source.frame.lazy()
    # Map-effect frames: their dim-extending inner-join is applied after
    # the chain rebuild via _apply_where_map_frames.  Up front we only
    # use the frame components to narrow the seed by their shared cols
    # (mirror of where_frames) so the rebuilt chain stays bounded.
    _map_semi = tuple(f for (f, _) in where_map_frames) if where_map_frames else ()
    if where_frames is not None:
        # Apply any where_frames whose shared cols overlap the Var's
        # dims up front — narrows the seed before row_index pre-prune.
        var_lf = _filter_in_chain(var_lf, var_dims, where_frames)
    for mf in _map_semi:
        shared = [d for d in mf.collect_schema().names() if d in var_dims]
        if shared:
            var_lf = _semi_join_labels(var_lf, mf, shared)
    if var_on:
        # Pre-prune the Var.frame against the row_index key set so the
        # very first step is bounded by the constraint's row count.
        var_lf = _semi_join_labels(var_lf, row_index_lf, var_on)
    acc = var_lf.with_columns(coef=pl.lit(float(coef_scalar), dtype=pl.Float64)).select(
        *var_dims, "col_id", "coef"
    )
    acc_dims: list[str] = list(var_dims)
    pending = tuple(where_map_frames or ())
    for atomic, direction in param_sources:
        needed = [i for i, (_, extras) in enumerate(pending) if extras.intersection(atomic.dims)]
        atomic_lf = atomic.lazy
        frames_after: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] = ()
        if needed:
            # The frames before a needed one may add a column it joins on.
            k = needed[-1] + 1
            frames, pending = pending[:k], pending[k:]
            _map_semi = tuple(f for f, _ in pending)
            if frozenset().union(*(e for _, e in frames)).issubset(atomic.dims) and (
                set(acc_dims).intersection(atomic.dims)
            ):
                # The Param has all the added dims: join it first, only with
                # rows that the frames and the constraint can keep, and the
                # frames after it, then on all their columns.
                atomic_lf = _keep_labels_of(atomic_lf, atomic.dims, frames, row_index_lf, axis_cols)
                frames_after = frames
                for mf, _ in frames:
                    # The label types that joining the frames first would give.
                    names = [d for d in mf.collect_schema().names() if d in acc_dims]
                    acc, _ = _align_enum_join_keys(acc, mf, names)
            else:
                acc = _widen_by_row_index(acc, acc_dims, row_index_lf, axis_cols, frames, atomic)
                acc, acc_dims = _join_map_frames(acc, acc_dims, frames, where_frames)
        shared = [d for d in acc_dims if d in atomic.dims]
        new_dims = list(dict.fromkeys(acc_dims + list(atomic.dims)))
        if shared:
            # Pre-prune the atomic Param by the accumulator's key set —
            # mirror of the RHS prune-down's per-atomic semi-join so the
            # join below stays bounded by ``acc`` height.
            acc_a, atomic_a = _align_enum_join_keys(acc, atomic_lf, shared)
            acc_keys = acc_a.select(shared).unique()
            acc_keys_a, atomic_a2 = _align_enum_join_keys(acc_keys, atomic_a, shared)
            atomic_pruned = atomic_a2.join(acc_keys_a, on=shared, how="semi")
            acc_b, atomic_pruned_b = _align_enum_join_keys(acc_a, atomic_pruned, shared)
            joined = acc_b.join(
                atomic_pruned_b,
                on=shared,
                how="inner",
                suffix="__lhs_chain",
            )
        else:
            joined = acc.join(atomic_lf, how="cross", suffix="__lhs_chain")
        # ``value`` is the Param's coefficient column.  Either it was
        # left unrenamed (no name clash) or, if ``coef`` happened to be
        # present on the right side already (it never is for a Param
        # frame — Param frames carry ``(*dims, value)``), the suffixed
        # name would apply.  The inner-join Param branch above does not
        # rename ``value`` so the direct reference is correct.
        if direction >= 0:
            acc = joined.with_columns(coef=pl.col("coef") * pl.col("value")).select(
                *new_dims, "col_id", "coef"
            )
        else:
            acc = joined.with_columns(coef=pl.col("coef") / pl.col("value")).select(
                *new_dims, "col_id", "coef"
            )
        acc_dims = new_dims
        if frames_after:
            acc, acc_dims = _join_map_frames(acc, acc_dims, frames_after, where_frames)
        if where_frames is not None:
            # After each atomic step, narrow the accumulator by any
            # where_frames that now overlap with new acc_dims — mirror of
            # the row_index pre-prune so the chain stays bounded.
            acc = _filter_in_chain(acc, acc_dims, where_frames)
        for mf in _map_semi:
            # Same per-atomic semi-join narrowing for the map-effect
            # frames — their dim-extending inner-join lands AFTER the
            # chain (below) so the extras columns appear at the leaf.
            shared = [d for d in mf.collect_schema().names() if d in acc_dims]
            if shared:
                acc = _semi_join_labels(acc, mf, shared)
    if pending:
        # Bake the map-effect inner-joins: produces the extras dim
        # columns and extends acc_dims with them, so the final attach's
        # ``on`` (which may now include extras) finds the columns.
        acc, acc_dims = _join_map_frames(acc, acc_dims, pending, where_frames)
    _check_filter_types(acc, acc_dims, where_frames or ())
    # Final attach to row_index: same shape as the unpruned path.
    rl_a, acc_a = _align_enum_join_keys(row_index_lf, acc, on)
    return rl_a.join(acc_a, on=on, how="inner")


def _prune_down_disabled() -> bool:
    """Return True when the user has set POLAR_HIGH_DISABLE_PRUNE_DOWN=1.

    Both the RHS prune-down (composite-Param ``_sources`` walk in
    :meth:`Problem._build_canonical_matrix`) and the LHS prune-down
    (``_build_lhs_pruned_plan`` invocations in
    ``_build_canonical_matrix`` / ``_solve_streaming`` /
    ``WarmProblem._initial_build``) honour this flag so users can fall
    back to the original merged-lazy paths verbatim when the prune-down
    optimisation produces unexpected drift.
    """
    return os.environ.get("POLAR_HIGH_DISABLE_PRUNE_DOWN") == "1"


def _block_coo_disabled() -> bool:
    """Return True when ``POLAR_HIGH_DISABLE_BLOCK_COO=1``.

    Mirror of :func:`_prune_down_disabled`.  When set, the block-COO LHS
    evaluation arm (:func:`_block_coo_classify` /
    :func:`_build_block_coo_plan` in
    :meth:`Problem._build_canonical_matrix`) is skipped entirely and the
    term falls through to the existing LHS prune-down / fallback paths
    verbatim.  Block-COO is default ON (see ``specs/block_coo_DECISIONS.md``
    D5) and bit-identical to the polars path, so this flag exists only as
    an escape hatch / parity-test lever, not because the two paths can
    disagree numerically.
    """
    return os.environ.get("POLAR_HIGH_DISABLE_BLOCK_COO") == "1"


def _block_coo_min_dense() -> int:
    """Dense-axis cardinality threshold for firing block-COO.

    Read from ``POLAR_HIGH_BLOCK_COO_MIN_DENSE`` (env), fallback 100.
    A malformed value falls back to 100 rather than raising — the gate
    is a heuristic, not a correctness lever (correctness is guaranteed by
    :func:`_block_coo_classify`'s conservative shape checks).
    """
    raw = os.environ.get("POLAR_HIGH_BLOCK_COO_MIN_DENSE")
    if raw is None:
        return 100
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return 100
    return v if v > 0 else 100


def _verify_dense_sorted(
    frame,
    lead_dims: list[str],
    dense_axes,
    var_name: str | None = None,
) -> None:
    """Cheaply verify the client's dense-axis sort contract on ``frame``.

    The :class:`Problem` ``dense_axes`` contract (see ``Problem.__init__``)
    promises that any client frame carrying the dense axes is globally
    lexicographically sorted by ``lead_dims + list(dense_axes)`` — i.e.
    the dense axes are the trailing sort keys (in declared order) and the
    leading dims form a sorted prefix.  Block-COO slices the dense suffix
    with NO re-sort, so a broken promise would silently produce wrong
    coefficients; this verifier makes it a loud, immediate error instead.

    Implementation: a SINGLE-PASS monotonic check, NOT a sort.  We build a
    struct column over ``lead_dims + dense_axes`` (polars struct compares
    lexicographically, field-by-field in declaration order) and call
    :meth:`polars.Series.is_sorted`, which is an O(n) "is each row >= its
    predecessor?" scan — it never reorders the data.  ``frame`` may be a
    :class:`polars.DataFrame` or a lazy frame (collected here; block-COO
    needs the Var eager anyway, and the verifier touches only the key
    columns).

    Raises ``ValueError`` naming the originating Var/frame and restating
    the contract when the scan finds a descent.
    """
    keys = list(lead_dims) + list(dense_axes)
    df = collect_in_join_order(frame) if isinstance(frame, pl.LazyFrame) else frame
    if df.height <= 1:
        return
    sorted_ok = df.select(pl.struct(keys).alias("__bc_key")).to_series().is_sorted()
    if not sorted_ok:
        who = f" for Var {var_name!r}" if var_name else ""
        raise ValueError(
            f"block-COO dense_axes contract violated{who}: the frame is not "
            f"lexicographically sorted by {tuple(keys)} "
            f"(leading dims {tuple(lead_dims)} then dense axes "
            f"{tuple(dense_axes)}).  The Problem was constructed with "
            f"dense_axes={tuple(dense_axes)}, which promises every frame "
            "carrying those columns is already row-sorted with the dense "
            "axes as the trailing sort keys; polar-high relies on that to "
            "slice the dense suffix without re-sorting.  Re-sort the frame "
            "by (lead..., *dense_axes) before passing it, or do not declare "
            "these dense_axes."
        )


def _same_labels(left: pl.DataFrame, right: pl.DataFrame, dims: list[str]) -> bool:
    """Whether two frames have the same labels on ``dims`` row by row, so that a value column of one can be
    used in the row order of the other.  A null equals nothing, as in a join.  One comparison per column."""
    if left.height != right.height:
        return False
    left, right = _align_enum_join_keys(left, right, dims)
    return all((left[d] == right[d]).fill_null(False).all() for d in dims)


def _dense_blocks(
    grid: pl.DataFrame, lead_dims: list[str], dense_dims: list[str]
) -> tuple[int, pl.DataFrame] | None:
    """``(number of blocks, the dense labels of one block)`` when the sorted ``grid`` is a full product of
    its leading keys and its dense labels, else ``None``.

    The row counts alone do not tell: ``(a,1) (a,1) (b,1) (b,2)`` has 2 x 2 rows too.  A sorted grid is
    a full product when a block has distinct dense labels and every block repeats them: a leading key with
    more rows than a block would hold two equal labels a block apart, hence equal ones in between.  This
    counts distinct dense labels in one block only, not in the grid."""
    n_lead = grid.select(lead_dims).n_unique() if lead_dims else 1
    n_dense, rest = divmod(grid.height, n_lead)
    if rest:
        return None
    labels = grid.select(dense_dims)
    if labels[:n_dense].n_unique() != n_dense or (
        n_lead > 1 and not _same_labels(labels[:-n_dense], labels[n_dense:], dense_dims)
    ):
        return None
    return n_lead, labels[:n_dense]


def _dense_values(
    param_frame: pl.DataFrame, labels: pl.DataFrame, dense_dims: list[str]
) -> np.ndarray | None:
    """The values of a Param on exactly the dense axes, one per row of ``labels`` (the dense labels of a
    block, from :func:`_dense_blocks`), or ``None`` when the Param does not have just these labels: the
    caller then leaves the term to the joined path, which drops what has no partner.  The Param is sorted
    only when its rows are not in the order of ``labels`` already."""
    if param_frame.height != labels.height:
        return None
    if not _same_labels(param_frame, labels, dense_dims):
        param_frame = _align_enum_join_keys(param_frame, labels, dense_dims)[0].sort(dense_dims)
        if not _same_labels(param_frame, labels, dense_dims):
            return None
    return param_frame["value"].to_numpy().astype(np.float64, copy=False)


def _block_coo_classify(
    term: _Term,
    axis_cols: list[str],
    on: list[str],
    dense_axes,
) -> dict | None:
    """Classify whether a non-Sum ``Var × Param-chain`` LHS term is
    block-COO evaluable against the client-DECLARED dense suffix.  Returns
    a small spec ``dict`` if it is, else ``None`` (caller falls back to the
    existing path).

    The dense set is no longer GUESSED by cardinality — it is exactly the
    ``dense_axes`` the client declared on the :class:`Problem` (see
    ``Problem.__init__``).  A term is block-evaluable iff ALL of:

    * ``dense_axes`` is non-empty (the client opted in to the contract).
    * ``term.var_source is not None`` — guarantees a non-Sum / non-Lag /
      non-map-Where term (those clear ``var_source``), so there is an
      unreduced ``Var × P1 × P2 …`` chain to slice.
    * ``term.param_sources`` is a non-empty list of ``(Param, dir)`` with
      ``dir ∈ {1, -1}``.
    * Every Param's dims are a subset of ``var.dims ∪ axis_cols`` — no
      foreign dim that the block alignment can't account for.  Low-dim /
      broadcast Params (e.g. ``Pb(p)``) are explicitly ALLOWED: they
      broadcast, and the existing join-based builder handles them
      correctly — the dense set is the declared suffix, not the factor
      intersection.
    * ``on ⊆ var.dims`` (the block-COO seed carries only var dims; if a
      join key came from a Param the seed would mis-key — fall back).
    * **The Var's dims END WITH ``dense_axes`` in the declared order**:
      ``tuple(var.dims[-len(dense_axes):]) == tuple(dense_axes)``.  This is
      the suffix contract.  A Var lacking the dense axes, or carrying them
      non-trailing (e.g. an investment Var ``("p", "d")`` does not end in
      ``("d", "t")``), does NOT fire — it falls back, correctly.

    Conservative by construction: any shape the block loop cannot
    reproduce bit-identically must return ``None`` here.  The firing
    decision is a PERFORMANCE choice (block-COO is bit-identical to the
    polars path); false negatives (fall back, slower) are always safe.
    """
    if not dense_axes:
        return None
    dense_axes = list(dense_axes)

    var = term.var_source
    if var is None:
        return None
    psrc = term.param_sources
    if not isinstance(psrc, list) or len(psrc) == 0:
        return None

    var_dims = list(var.dims)
    var_dim_set = set(var_dims)
    axis_set = set(axis_cols)
    allowed = var_dim_set | axis_set

    # Every Param must carry a (Param, direction) pair with a real Param.
    for entry in psrc:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            return None
        atomic, direction = entry
        if not isinstance(atomic, Param):
            return None
        if direction not in (1, -1):
            # Only the +1 numerator / -1 denominator directions are
            # reproduced by the block multiply loop.
            return None
        if not set(atomic.dims).issubset(allowed):
            # Foreign dim — block alignment can't account for it.
            return None

    # The block-COO seed carries only the Var's dims; the final attach to
    # row_index joins on ``on``.  If a join key in ``on`` came from a Param
    # rather than the Var (e.g. ``Var(p,d) × Pa(d,t)`` where ``t ∈ on`` but
    # ``t ∉ var.dims``), the seed would lack that column and the final join
    # would mis-key.  The polars prune-down path widens its accumulator
    # through the chain so it keeps such dims; block-COO does not, so we
    # conservatively fall back when ``on`` is not a subset of ``var.dims``.
    if not set(on).issubset(var_dim_set):
        return None

    # Suffix contract: the Var's dims must END WITH the declared dense_axes
    # in the declared order.  This is what lets block-COO slice the dense
    # suffix with no re-sort under the client's sort promise.  No firing
    # otherwise (fall back) — the firing decision is perf-only.
    if len(dense_axes) > len(var_dims):
        return None
    if tuple(var_dims[-len(dense_axes) :]) != tuple(dense_axes):
        return None

    dense_dims = list(dense_axes)
    non_dense_dims = [d for d in var_dims if d not in set(dense_axes)]

    # OPTIONAL secondary perf gate on the dense-axis cardinality.  Upper
    # bound = Var frame height (one row per var cell; dense ⊆ var.dims so
    # distinct dense keys <= var height).  This is PERF-ONLY — it never
    # affects correctness or the broadcast case; if the height can't be
    # read we simply skip the gate and fire on the suffix match.
    try:
        dense_card = int(var.frame.height)
    except Exception:
        dense_card = None
    if dense_card is not None and dense_card < _block_coo_min_dense():
        return None

    return {
        "var_dims": var_dims,
        "dense_dims": dense_dims,
        "non_dense_dims": non_dense_dims,
        "dense_card": dense_card if dense_card is not None else 0,
        "on": list(on),
    }


def _emit_block_coo_path(path: str, reason: str = "") -> None:
    """Emit a one-line ``path=`` profile signal naming which evaluation
    arm :func:`_build_block_coo_plan` took (``positional`` vs ``joined``).

    Gated by ``POLAR_HIGH_BLOCK_COO_PROFILE=1`` (same lever as the
    ``phase=block_coo_term`` line emitted at the dispatch site).  This is
    real instrumentation — it tells an operator whether the fast
    positional slice-multiply fired or the builder fell back to the
    order-preserving joined backstop, and why — not a test-only hook.
    """
    if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") != "1":
        return
    extra = f"\treason={reason}" if reason else ""
    sys.stderr.write(f"[block_coo profile]\tpath={path}{extra}\n")
    sys.stderr.flush()


def _block_coo_keep_cols(keep_dims: tuple[str, ...] | None) -> tuple[str, ...]:
    """Normalise the optional ``keep_dims`` into the extra final-select
    columns (empty tuple when None).  Shared by both block-COO builders so
    the warm-path Site-3 caller gets ``(_rid, col_id, coef, *keep_dims)``
    while Sites 1/2 (``keep_dims=None``) stay ``(_rid, col_id, coef)``."""
    return tuple(keep_dims) if keep_dims else ()


def _empty_block_coo_frame(
    schema_src: pl.DataFrame, keep_dims: tuple[str, ...] | None
) -> pl.DataFrame:
    """Build the empty ``(_rid, col_id, coef[, *keep_dims])`` frame both
    builders emit when nothing survives.  ``keep_dims`` columns adopt their
    dtypes from ``schema_src`` (the pre-sorted seed / aligned frame, which
    carries the Var dims) so the warm tracker's downstream re-join keys
    align with the populated case."""
    cols: dict[str, pl.Series] = {
        "_rid": pl.Series("_rid", [], dtype=pl.Int64),
        "col_id": pl.Series("col_id", [], dtype=pl.Int64),
        "coef": pl.Series("coef", [], dtype=pl.Float64),
    }
    for d in _block_coo_keep_cols(keep_dims):
        cols[d] = pl.Series(d, [], dtype=schema_src.schema[d])
    return pl.DataFrame(cols)


def _build_block_coo_plan_joined(
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    var_source: Var,
    param_sources: list[tuple[Param, int]],
    on: list[str],
    coef_scalar: float,
    where_frames: tuple[pl.LazyFrame, ...] | None,
    dense_spec: dict,
    keep_dims: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Evaluate a non-Sum ``Var × Param-chain`` LHS term via block-COO.

    Produces an eager :class:`polars.DataFrame` with columns
    ``(_rid, col_id, coef)`` — identical in shape to
    :func:`_build_lhs_pruned_plan`'s output, so the existing emission
    code in :meth:`Problem._build_canonical_matrix` consumes it
    unchanged.

    ``keep_dims`` (the warm-path Site-3 caller) appends those dim columns
    to the final ``.select(...)`` *in addition* to ``(_rid, col_id,
    coef)``, so the warm param-tracking machinery can re-join each tracked
    Param on its dims.  Every ``keep_dims`` entry is a subset of
    ``var.dims`` for a block-evaluable term, so it rides on the seed
    (``*var_dims``) and survives to the final join.  Default ``None`` ⇒
    the unchanged ``(_rid, col_id, coef)`` shape (Sites 1/2).

    Algorithm (mirrors :func:`_build_lhs_pruned_plan`'s leaf discipline —
    per-leaf Enum alignment + row_index pre-prune — but does the final
    coefficient multiply in numpy on contiguous, key-aligned value
    buffers instead of carrying value columns through wide joins):

    1. Bake ``where_frames`` onto the Var seed and pre-prune the Var
       against ``row_index_lf``'s key set (semi-join), exactly as the
       prune helper.  Then re-apply ``where_frames`` after the seed is
       widened (no widening happens here — the seed keeps only var dims —
       but the pre-prune narrows it).
    2. Assemble ONE aligned accumulator by mirroring the polars
       prune-down chain's join sequence EXACTLY: starting from the pruned
       Var seed, **inner-join** each atomic Param's ``value`` (renamed
       uniquely ``__bc_val_{i}``) onto the accumulator on the shared key
       (after the same Enum-align + semi-join-narrow the prune helper
       does).  The inner join means a SPARSE Param drops the unmatched
       rows — identical to the polars chain — so this NEVER crashes on
       missing/sparse coefficient data.  The surviving row set + order are
       therefore identical to :func:`_build_lhs_pruned_plan`'s.
    3. Read each ``__bc_val_{i}`` column into a contiguous numpy buffer
       and multiply in the SAME left-to-right order as the chain rebuild
       (seed ``coef_scalar``, then ``*value`` for direction ``>= 0`` /
       ``/value`` for direction ``< 0``).  Same IEEE-double ops, same
       order, same row set ⇒ bit-identical to the polars path.  Only the
       final arithmetic moves from polars to numpy.
    4. Final inner-join to ``row_index_lf`` on ``on`` (Enum-aligned) to
       attach ``_rid``; return selecting ``_rid, col_id, coef``.

    Step 3 is vectorised over the whole aligned frame (one ufunc per
    factor) rather than looping Python over RLE blocks: because every
    value column rode the same join chain, the i-th row of every buffer
    refers to the same surviving cell, so a single elementwise
    ``coef *= value`` reproduces the per-cell chain product exactly.
    ``dense_spec`` records the block geometry for the profile emitter.

    Crash-free by construction: there is no left-join + raise-on-null any
    more.  A sparse Param simply contributes fewer surviving rows via its
    inner join — precisely what the polars prune-down chain does — so a
    missing coefficient is dropped, not fatal.
    """
    var_dims = list(var_source.dims)
    var_on = [d for d in var_dims if d in axis_cols]

    # --- Step 1: bake where_frames + pre-prune the Var seed.
    var_lf = var_source.frame.lazy()
    if where_frames is not None:
        var_lf = _apply_where_frames(var_lf, var_dims, where_frames)
    if var_on:
        ri_keys = row_index_lf.select(var_on).unique()
        var_lf_a, ri_keys_a = _align_enum_join_keys(var_lf, ri_keys, var_on)
        var_lf = var_lf_a.join(ri_keys_a, on=var_on, how="semi")
    # where_frames may share a dim that only enters via a Param; for a
    # non-Sum chain every Param dim is a subset of var.dims ∪ axis_cols
    # (classifier guarantee) and the seed already spans var.dims, so a
    # second bake against var_dims is the complete set — mirror the
    # prune helper's "re-apply after widening" defensively.
    if where_frames is not None:
        var_lf = _apply_where_frames(var_lf, var_dims, where_frames)

    seed = var_lf.select(*var_dims, "col_id")

    # --- Step 2: assemble ONE aligned frame by mirroring the polars
    # prune-down chain's join sequence EXACTLY, then read the value
    # columns into numpy.  The crucial parity property: the surviving row
    # set (and the per-factor value carried on each row) must be identical
    # to what ``_build_lhs_pruned_plan`` produces, so that the only thing
    # that moves from polars to numpy is the final arithmetic.
    #
    # The prune helper's chain is, per atomic ``(atomic, direction)``:
    #   * pre-prune the atomic by the accumulator's shared-key set (semi),
    #   * **inner-join** the atomic onto the accumulator on the shared key,
    #   * carry the Param's ``value``.
    # An INNER join is what makes a SPARSE Param drop the unmatched seed
    # rows (instead of crashing on a null).  We reproduce that here:
    # rather than left-join + raise-on-null, we inner-join each Param's
    # ``value`` (renamed uniquely as ``__bc_val_{i}``) onto a running
    # accumulator.  The accumulator's row set therefore shrinks exactly as
    # the polars chain's would, and never carries a null value column.
    #
    # We keep ``col_id`` on the accumulator throughout and never widen
    # past var dims (every Param dim ⊆ var.dims ∪ axis_cols by the
    # classifier guarantee, and the dense/shared dims that drive the join
    # are all ⊆ var.dims), so the accumulator stays ``(*var_dims, col_id,
    # __bc_val_0, …)``.
    dense_dims = list(dense_spec["dense_dims"])
    non_dense_dims = list(dense_spec["non_dense_dims"])
    sort_keys = non_dense_dims + dense_dims

    acc = seed
    val_cols: list[str] = []
    for i, (atomic, _direction) in enumerate(param_sources):
        shared = [d for d in var_dims if d in atomic.dims]
        val_col = f"__bc_val_{i}"
        atomic_lf = atomic.lazy.rename({"value": val_col})
        if shared:
            # Pre-prune the atomic Param by the accumulator's key set
            # (semi-join) then inner-join its value — mirror of the prune
            # helper's per-atomic discipline, with the SAME inner-join
            # drop semantics for sparse Params.
            acc_a, atomic_a = _align_enum_join_keys(acc, atomic_lf, shared)
            acc_keys = acc_a.select(shared).unique()
            acc_keys_a, atomic_a2 = _align_enum_join_keys(acc_keys, atomic_a, shared)
            atomic_pruned = atomic_a2.join(acc_keys_a, on=shared, how="semi")
            acc_b, atomic_pruned_b = _align_enum_join_keys(acc_a, atomic_pruned, shared)
            acc = acc_b.join(
                atomic_pruned_b,
                on=shared,
                how="inner",
                suffix="__bc_chain",
            )
        else:
            # No shared dim — the chain cross-joins the Param.  This is
            # bit-identical to a per-row broadcast of every Param value;
            # the classifier admits only foreign-free Params, but a
            # multi-row no-shared Param would cross-multiply the row set
            # (exactly as the polars chain's cross-join would).  We mirror
            # polars rather than special-casing: a cross-join carries the
            # value onto every accumulator row.
            acc = acc.join(atomic_lf, how="cross", suffix="__bc_chain")
        val_cols.append(val_col)

    # Canonical sort so the numpy multiply is deterministic and the
    # surviving-row order is pinned (independent of polars's join order).
    acc_sorted = collect_in_join_order(acc.sort(sort_keys))

    n = acc_sorted.height
    _emit_block_coo_path("joined")
    if n == 0:
        # Nothing survived the chain (empty seed or a sparse Param dropped
        # every row) — emit an empty (_rid, col_id, coef[, *keep_dims])
        # frame matching the prune helper's output schema.  keep_dims
        # columns adopt their dtypes from the (now-empty) sorted frame so
        # the warm tracker's downstream re-join keys align.
        return _empty_block_coo_frame(acc_sorted, keep_dims)

    # --- Step 3: numpy multiply in chain order on the aligned buffers.
    # Every value column lives on the SAME row as its ``col_id`` (they
    # rode the same join chain), so the i-th row of every buffer refers to
    # the same surviving cell — a single elementwise op per factor
    # reproduces the per-cell chain product, in the SAME left-to-right
    # order and with the SAME IEEE-double ops as the polars chain.
    coef = np.full(n, float(coef_scalar), dtype=np.float64)
    for (_atomic, direction), val_col in zip(param_sources, val_cols):
        vals = acc_sorted[val_col].to_numpy().astype(np.float64, copy=False)
        if direction >= 0:
            coef = coef * vals
        else:
            coef = coef / vals

    # --- Step 4: attach _rid via row_index inner-join on ``on``.
    result = acc_sorted.select(*var_dims, "col_id").with_columns(
        coef=pl.Series("coef", coef, dtype=pl.Float64)
    )
    ri_a, res_a = _align_enum_join_keys(row_index_lf, result.lazy(), on)
    joined_ri = ri_a.join(res_a, on=on, how="inner")
    return collect_in_join_order(
        joined_ri.select("_rid", "col_id", "coef", *_block_coo_keep_cols(keep_dims))
    )


def _build_block_coo_plan(
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    var_source: Var,
    param_sources: list[tuple[Param, int]],
    on: list[str],
    coef_scalar: float,
    where_frames: tuple[pl.LazyFrame, ...] | None,
    dense_spec: dict,
    keep_dims: tuple[str, ...] | None = None,
    *,
    dense_param_frames: dict[int, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Evaluate a non-Sum ``Var × Param-chain`` LHS term via *positional*
    per-block numpy slice-multiply on the already-sorted Var grid, with NO
    re-sort — falling back to :func:`_build_block_coo_plan_joined` (the
    always-correct, order-preserving join backstop) the instant positional
    alignment cannot be guaranteed.

    Same signature and return contract as the joined builder: an eager
    :class:`polars.DataFrame` with columns ``(_rid, col_id, coef)``, ready
    for the existing emission code in
    :meth:`Problem._build_canonical_matrix`.

    Why positional is faster
    -------------------------
    The joined builder is correct but pays an ``O(n log n)`` re-sort
    (``acc.sort(sort_keys)``) because polars joins do not preserve order,
    and materialises every Param's value at full grid resolution.  When the
    Var seed is dense-complete (see the completeness guard below) every
    leading-dim block holds the SAME complete, identically-ordered set of
    dense-axis tuples, so a dense-resolution factor aligns *positionally*
    across blocks: we slice/tile/repeat numpy buffers onto the pre-sorted
    seed and multiply in place — no join-induced reorder, no re-sort.

    Bit-identity
    ------------
    The coef is seeded with ``coef_scalar`` and multiplied STRICTLY in
    ``param_sources`` order (``*value`` for direction ``>= 0`` / ``/value``
    for ``< 0``) — the exact same IEEE-double op sequence
    :func:`_build_lhs_pruned_plan` and :func:`_build_block_coo_plan_joined`
    use.  Same row set (the seed, pre-pruned identically) + same per-row
    factor values + same multiply order ⇒ bit-identical coefficients.

    Completeness guard (positional vs fallback)
    --------------------------------------------
    Positional slicing is valid only when every leading-dim block contains
    the same complete, identically-ordered dense-axis tuple set.  Cheap
    sufficient test, given the caller has already verified the seed is
    lexicographically sorted by ``(non_dense_dims..., dense_dims...)``:

        n == n_lead * n_dense   AND   where_frames is None

    where ``n = seed.height``, ``n_lead`` = distinct ``non_dense_dims``
    tuples, ``n_dense`` = distinct ``dense_dims`` tuples.  If the seed is
    sorted and ``n == n_lead * n_dense`` then each of the ``n_lead`` blocks
    is exactly the full ``n_dense``-row dense set in the same order (a
    sorted frame with no row spillover can only be the full cartesian
    product).  Any ``where_frames`` (a deferred pure-filter) can carve the
    grid sparse/ragged, so its mere presence forces the fallback.

    Anything else — sparse seed, ragged blocks, a filter present, or any
    per-Param alignment that cannot be proven length-exact — returns
    ``_build_block_coo_plan_joined(...)``.  False fallbacks cost speed,
    never correctness.

    ``keep_dims`` (the warm-path Site-3 caller) appends those dim columns
    to the final ``.select(...)`` in addition to ``(_rid, col_id, coef)``
    so the warm param-tracking machinery can re-join each tracked Param on
    its dims.  For a block-evaluable term every ``keep_dims`` entry is a
    subset of ``var.dims`` (it rides on the seed and survives to the final
    join); we verify that and fall back to the joined builder otherwise.
    Default ``None`` ⇒ the unchanged ``(_rid, col_id, coef)`` shape.

    ``dense_param_frames`` (perf hoist for the bounded coefficient walk) is
    an optional ``{id(atomic): collected Param frame}`` cache for the
    dense-only Params: such a Param is the same for every batch, so the walk
    collects it ONCE per term instead of once per batch.  Its labels are
    compared with the batch's (:func:`_dense_values`).  A Param that is not
    in the cache is collected here.
    """
    var_dims = list(var_source.dims)
    var_on = [d for d in var_dims if d in axis_cols]
    dense_dims = list(dense_spec["dense_dims"])
    non_dense_dims = list(dense_spec["non_dense_dims"])

    _fallback_args = (
        row_index_lf,
        axis_cols,
        var_source,
        param_sources,
        on,
        coef_scalar,
        where_frames,
        dense_spec,
        keep_dims,
    )

    # ``keep_dims`` must ride on the Var seed (``*var_dims``) to survive to
    # the final select.  For a block-evaluable term ``term.dims ⊆ var.dims``
    # holds, but guard defensively: if any requested dim is absent, the
    # order-preserving joined builder (which carries the same dims) is the
    # safe backstop.
    if keep_dims and not set(keep_dims).issubset(var_dims):
        return _build_block_coo_plan_joined(*_fallback_args)

    # --- Step 1: bake where_frames + pre-prune the Var seed.  Filtering
    # (semi-join) preserves the seed's sort order, so the result stays
    # lexicographically sorted by (non_dense_dims..., dense_dims...) — just
    # possibly sparse.  Block-COO needs the seed eager.
    var_lf = var_source.frame.lazy()
    if where_frames is not None:
        var_lf = _apply_where_frames(var_lf, var_dims, where_frames)
    if var_on:
        ri_keys = row_index_lf.select(var_on).unique()
        var_lf_a, ri_keys_a = _align_enum_join_keys(var_lf, ri_keys, var_on)
        var_lf = var_lf_a.join(ri_keys_a, on=var_on, how="semi")
    seed = collect_in_join_order(var_lf.select(*var_dims, "col_id"))

    n = seed.height
    if n == 0:
        # Empty seed — emit the empty (_rid, col_id, coef[, *keep_dims])
        # frame directly (cheaper than recursing; the joined builder
        # produces the same).  keep_dims dtypes come from the seed schema.
        _emit_block_coo_path("positional", reason="empty_seed")
        return _empty_block_coo_frame(seed, keep_dims)

    # --- Step 2: completeness guard.  A deferred filter (where_frames) can
    # leave the grid sparse/ragged ⇒ fall back.  Otherwise the seed is
    # sorted (caller-verified) and dense-complete iff n == n_lead * n_dense.
    if where_frames is not None:
        return _build_block_coo_plan_joined(*_fallback_args)

    blocks = _dense_blocks(seed, non_dense_dims, dense_dims)
    if blocks is None:
        # Sparse or ragged seed — blocks are not the full dense set in
        # identical order ⇒ positional slicing would mis-align.
        return _build_block_coo_plan_joined(*_fallback_args)
    n_lead, dense_labels = blocks
    n_dense = dense_labels.height

    # --- Step 3: positional path.  Block size = n_dense; there are n_lead
    # blocks laid end-to-end on the pre-sorted seed.  Build coef in numpy,
    # seeded with coef_scalar, multiplying each Param in chain order.
    coef = np.full(n, float(coef_scalar), dtype=np.float64)
    non_dense_set = set(non_dense_dims)
    dense_set = set(dense_dims)

    # Distinct lead-key table (one row per block, in seed block order).
    # Reused by the lead-only case.  Sorted seed ⇒ unique(maintain_order)
    # yields blocks in laid-out order.
    lead_table = None
    if non_dense_dims:
        lead_table = seed.select(non_dense_dims).unique(maintain_order=True)
        if lead_table.height != n_lead:
            # Defensive: n_unique disagreed with the materialised distinct
            # table (should never happen) ⇒ fall back.
            return _build_block_coo_plan_joined(*_fallback_args)

    for atomic, direction in param_sources:
        # Under the classifier every Param dim ⊆ var.dims, so the shared
        # dims (in var-dim order) are exactly the Param's dims, ordered.
        shared = [d for d in var_dims if d in atomic.dims]
        if not shared:
            # No shared dim at all (cross-join broadcast) — let the joined
            # builder reproduce polars's cross-join semantics.
            return _build_block_coo_plan_joined(*_fallback_args)

        shared_set = set(shared)
        has_lead = bool(shared_set & non_dense_set)
        has_dense = bool(shared_set & dense_set)

        if has_lead and not has_dense:
            # --- Case lead-only: Param constant within each block.  Align
            # it to the per-block lead keys WITHOUT grid broadcast: left
            # join the tiny (n_lead-row) distinct-lead table on `shared`
            # (a subset of non_dense_dims), preserving block order, then
            # np.repeat each block value over its n_dense rows.
            atomic_lf = atomic.lazy
            lt_a, at_a = _align_enum_join_keys(lead_table.lazy(), atomic_lf, shared)
            aligned = collect_in_join_order(
                lt_a.join(at_a, on=shared, how="left", maintain_order="left")
            )
            if aligned.height != n_lead or aligned["value"].null_count() > 0:
                # Param duplicated a lead key (expansion) or missed one
                # (null) ⇒ positional repeat would be wrong ⇒ fall back.
                return _build_block_coo_plan_joined(*_fallback_args)
            block_vals = aligned["value"].to_numpy().astype(np.float64, copy=False)
            repeated = np.repeat(block_vals, n_dense)
            if direction >= 0:
                coef = coef * repeated
            else:
                coef = coef / repeated

        elif has_dense and not has_lead and shared == dense_dims:
            # --- Case dense-only: one dense vector shared by every block,
            # taken only when the Param has the labels of the block (else
            # fall back), then tiled across all blocks.  The bounded walk
            # supplies the collected Param via ``dense_param_frames``.
            atomic_df = (dense_param_frames or {}).get(id(atomic))
            if atomic_df is None:
                atomic_df = collect_in_join_order(atomic.lazy)
            dense_vals = _dense_values(atomic_df, dense_labels, dense_dims)
            if dense_vals is None:
                return _build_block_coo_plan_joined(*_fallback_args)
            tiled = np.tile(dense_vals, n_lead)
            if direction >= 0:
                coef = coef * tiled
            else:
                coef = coef / tiled

        elif has_dense:
            # --- Case lead-subset + dense (e.g. efficiency(p,d,t)): the
            # Param has a contiguous length-n_dense slice per distinct
            # shared-lead value.  Robust positional impl: left-join the
            # Param onto the seed on the FULL `shared` with
            # maintain_order="left" (verified to preserve seed row order in
            # polars 1.40.1), read the aligned value array (must be length
            # n with no nulls — else sparse/ragged ⇒ fall back), multiply.
            # This case may materialise the Param at grid resolution (it is
            # genuinely dense data) but incurs NO re-sort.
            atomic_lf = atomic.lazy
            seed_a, at_a = _align_enum_join_keys(seed.lazy(), atomic_lf, shared)
            aligned = collect_in_join_order(
                seed_a.join(at_a, on=shared, how="left", maintain_order="left")
            )
            if aligned.height != n or aligned["value"].null_count() > 0:
                return _build_block_coo_plan_joined(*_fallback_args)
            vals = aligned["value"].to_numpy().astype(np.float64, copy=False)
            if direction >= 0:
                coef = coef * vals
            else:
                coef = coef / vals

        else:
            # Shared dims overlap neither lead nor dense — impossible under
            # the classifier (every Param dim ⊆ var.dims = non_dense ∪
            # dense), but fall back defensively rather than mis-align.
            return _build_block_coo_plan_joined(*_fallback_args)

    # --- Step 4: emit.  Attach coef to the pre-sorted seed (positional —
    # coef[i] is the product for seed row i), inner-join row_index on `on`.
    _emit_block_coo_path("positional")
    result = seed.select(*var_dims, "col_id").with_columns(
        coef=pl.Series("coef", coef, dtype=pl.Float64)
    )
    ri_a, res_a = _align_enum_join_keys(row_index_lf, result.lazy(), on)
    joined_ri = ri_a.join(res_a, on=on, how="inner")
    return collect_in_join_order(
        joined_ri.select("_rid", "col_id", "coef", *_block_coo_keep_cols(keep_dims))
    )


def _sum_is_relabel(var: Var, reduce_dims) -> bool:
    """Whether a ``Sum`` over ``reduce_dims`` of a term on ``var`` is a pure
    relabel: every reduced dim is a Var dim and every Var row has its own
    column, so no two summed rows share a ``(row, col)`` cell.  A Var whose
    rows share columns (:attr:`Var.col_ids_unique` False) makes the Sum
    combine coefficients even over Var dims."""
    return set(reduce_dims).issubset(set(var.dims)) and var.col_ids_unique


def _sum_block_coo_classify(
    term: _Term,
    axis_cols: list[str],
    on: list[str],
    dense_axes,
) -> dict | None:
    """Classify whether a ``Sum``-wrapped ``Var × Param-chain`` LHS term
    (Phase C-3a) can be rebuilt-and-reduced via block-COO from its
    captured :class:`SumBlockMeta` recipe.  Returns a small spec ``dict``
    if it can, else ``None`` (caller uses the reduced ``term.lazy`` path
    verbatim).

    Unlike :func:`_block_coo_classify` (the non-Sum arm) this fires on the
    POST-Sum term: ``term.var_source`` is ``None`` (Sum cleared it) and
    ``term.dims`` is the surviving ``keep`` set, but ``term.sum_block_meta``
    snapshots the FULL pre-Sum recipe (originating Var, the complete —
    un-survivor-filtered — Param chain, the deferred filter / map-effect
    Where frames, the Sum's ``over``, and ``keep``).  Block-COO rebuilds
    the unreduced ``Var × P1 × P2 …`` product on the pre-sorted Var grid,
    bakes the map-effect Where to introduce the map dims, then reduces over
    ``reduce_dims`` to ``keep`` — producing the reduced LP coefficients
    without polars' join + group_by.

    Fires iff ALL hold (else ``None`` → fall back, always safe):

    * ``term.sum_block_meta is not None`` and ``dense_axes`` non-empty.
    * The recipe's ``var_source`` dims END WITH ``dense_axes`` in declared
      order (the suffix contract — block-COO slices the dense suffix).
    * Every Param in the recipe's FULL ``param_sources`` is a real
      ``(Param, dir)`` pair with ``dir ∈ {±1}`` and dims ⊆
      ``var.dims ∪ map_extras ∪ axis_cols`` (no foreign dim the rebuild
      can't account for).
    * The post-map open dim set = ``var.dims ∪ map_extras``; ``keep`` (=
      ``term.dims``), ``reduce_dims`` (= ``over``) are both ⊆ that set, and
      ``on ⊆ keep``.

    Conservative by construction: any shape the rebuild+reduce loop cannot
    reproduce bit-equivalently must return ``None`` here.
    """
    if not dense_axes:
        return None
    meta = term.sum_block_meta
    if meta is None:
        return None
    dense_axes = list(dense_axes)

    var = meta.var_source
    if var is None:
        return None
    psrc = list(meta.param_sources)
    if len(psrc) == 0:
        return None

    var_dims = list(var.dims)
    var_dim_set = set(var_dims)

    # Suffix contract: the Var's dims must END WITH the declared dense_axes
    # in declared order, so block-COO can slice the dense suffix with no
    # re-sort under the client's sort promise.
    if len(dense_axes) > len(var_dims):
        return None
    if tuple(var_dims[-len(dense_axes) :]) != tuple(dense_axes):
        return None

    # Map-effect extras: dims the deferred map-Where introduces (e.g. ``n``
    # from ``flow_to_n``).  Collected in frame-column order per frame so the
    # rebuilt open-dim set is deterministic.  A pure map-effect frame whose
    # ``shared`` columns are not all ⊆ var.dims would inner-join on a column
    # the seed (Var dims only) cannot carry — fall back.
    map_extras: list[str] = []
    if meta.where_map_frames is not None:
        for mf, extras in meta.where_map_frames:
            mf_cols = mf.collect_schema().names()
            shared = [c for c in mf_cols if c in var_dim_set or c in map_extras]
            # The map frame's non-extra columns are its join keys; they must
            # already be present (var dims or a prior frame's extras).  A
            # frame keyed on a column we cannot supply ⇒ fall back.
            non_extra = [c for c in mf_cols if c not in extras]
            if any(c not in var_dim_set and c not in map_extras for c in non_extra):
                return None
            if not shared and extras:
                # Cross-join map frame (no shared key) — the reduce alignment
                # below relies on a deterministic join; decline rather than
                # risk a cross-product we cannot reduce cleanly.
                return None
            for c in mf_cols:
                if c in extras and c not in map_extras:
                    map_extras.append(c)

    # Post-map open dim universe.
    open_dims = var_dims + [d for d in map_extras if d not in var_dim_set]
    open_set = set(open_dims)
    axis_set = set(axis_cols)
    allowed = open_set | axis_set

    for entry in psrc:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            return None
        atomic, direction = entry
        if not isinstance(atomic, Param):
            return None
        if direction not in (1, -1):
            return None
        if not set(atomic.dims).issubset(allowed):
            return None

    keep = list(meta.keep)
    reduce_dims = list(meta.reduce_dims)
    if not set(keep).issubset(open_set):
        return None
    if not set(reduce_dims).issubset(open_set):
        return None
    if not set(on).issubset(set(keep)):
        return None
    # ``keep`` must partition the open dims with ``reduce_dims`` — every open
    # dim is either kept or reduced (no dangling dim that would leave the
    # group ambiguous).  ``keep`` and ``reduce_dims`` must be disjoint.
    if set(keep) & set(reduce_dims):
        return None
    if open_set != (set(keep) | set(reduce_dims)):
        return None

    dense_dims = list(dense_axes)
    non_dense_dims = [d for d in var_dims if d not in set(dense_axes)]

    try:
        dense_card = int(var.frame.height)
    except Exception:
        dense_card = None
    if dense_card is not None and dense_card < _block_coo_min_dense():
        return None

    return {
        "var_dims": var_dims,
        "dense_dims": dense_dims,
        "non_dense_dims": non_dense_dims,
        "map_extras": map_extras,
        "open_dims": open_dims,
        "keep": keep,
        "reduce_dims": reduce_dims,
        "dense_card": dense_card if dense_card is not None else 0,
        "on": list(on),
    }


class _SumBlockCooFallback(Exception):
    """Raised inside :func:`_build_sum_block_coo_plan` when a shape cannot
    be reconstructed + reduced bit-equivalently, signalling the caller to
    use the reduced ``term.lazy`` emission verbatim."""


def _build_sum_block_coo_relabel(
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    meta: SumBlockMeta,
    on: list[str],
    dense_spec: dict,
    keep_dims: tuple[str, ...] | None = None,
    *,
    dense_param_frames: dict[int, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Relabel fast-path for a ``Sum``-wrapped ``Var × Param-chain`` term
    when ``reduce_dims ⊆ var.dims`` (Phase C-3b).

    The exploitable insight: when every reduced dim is already a Var dim,
    ``col_id`` is a function of the Var instance, so two unreduced rows
    sharing a ``col_id`` share all ``var.dims`` values, hence all
    ``reduce_dims`` values — they are the SAME row.  Every ``(*keep,
    col_id)`` reduction group is therefore SINGLE-ELEMENT: the Sum performs
    NO coefficient summation, only a RELABEL of each Var-grid row to its
    constraint row(s) via the map-join (1:1, or fan-out to several distinct
    rows — each still its own single-element group).

    So we skip the materialize-then-reduce builder's full-product
    sort + ``np.add.reduceat`` entirely and instead mirror
    :func:`_build_block_coo_plan`'s *positional* per-block slice-multiply on
    the pre-sorted Var seed (peak bounded by the Var grid + per-factor numpy
    buffers, NOT the full unreduced product after map / Param fan-out),
    apply the map-effect Where to introduce the kept map dims, then attach
    ``_rid`` by inner-joining ``row_index_lf`` on ``on`` — a direct emit,
    no group-by.

    Bit-identity
    ------------
    The coef is seeded with ``meta.coef_scalar`` and multiplied STRICTLY in
    ``meta.param_sources`` order (the FULL list, including summed-out
    factors such as ``p_unitsize``), with the SAME positional alignment
    cases (and the SAME IEEE-double op sequence) as
    :func:`_build_block_coo_plan`.  Same row set (the Var seed), same
    per-row factor values, same multiply order ⇒ bit-identical
    coefficients.  Because every reduce group is single-element there is no
    summation step to perturb — the result is bit-identical to the reduced
    ``term.lazy`` path, not merely bit-equivalent.

    Determinism
    -----------
    The seed is pre-sorted (caller-verified) and the positional multiply is
    a fixed left-to-right ufunc chain.  The map-join and the row_index
    inner-join are polars (Rust) joins whose output is a deterministic
    function of their inputs — independent of ``PYTHONHASHSEED`` (no Python
    set/dict iteration drives emission).  No hash-order-dependent step.

    Fallback contract
    -----------------
    Any shape this cannot reproduce bit-identically via the positional
    cases raises :class:`_SumBlockCooFallback`; the caller emits the reduced
    ``term.lazy`` verbatim.  Same contract as the combining path.
    """
    var_source = meta.var_source
    var_dims = list(var_source.dims)
    var_dim_set = set(var_dims)
    keep = list(dense_spec["keep"])
    dense_dims = list(dense_spec["dense_dims"])
    non_dense_dims = list(dense_spec["non_dense_dims"])
    coef_scalar = float(meta.coef_scalar)

    # --- Step 1: bake pure-filter Where frames + pre-prune the Var seed by
    # the row_index key set (semi-join), exactly as _build_block_coo_plan.
    # Filtering preserves the seed's sort order (just narrows it).
    # Only dims the term still has: a reduced dim that the constraint has too
    # says nothing about the rows a column stands in.
    var_on = [d for d in var_dims if d in on]
    var_lf = var_source.frame.lazy()
    if meta.where_frames is not None:
        var_lf = _apply_where_frames(var_lf, var_dims, meta.where_frames)
    if var_on:
        ri_keys = row_index_lf.select(var_on).unique()
        var_lf_a, ri_keys_a = _align_enum_join_keys(var_lf, ri_keys, var_on)
        var_lf = var_lf_a.join(ri_keys_a, on=var_on, how="semi")
    seed = collect_in_join_order(var_lf.select(*var_dims, "col_id"))

    n = seed.height
    if n == 0:
        return _empty_block_coo_frame(seed, keep_dims)

    # --- Step 2: completeness guard.  Positional slicing is valid only when
    # every leading-dim block is the full, identically-ordered dense set; a
    # deferred filter can leave the grid sparse/ragged ⇒ fall back.  (Mirror
    # of _build_block_coo_plan's guard; here a failure raises the Sum
    # fallback sentinel rather than recursing into a joined backstop.)
    if meta.where_frames is not None:
        raise _SumBlockCooFallback("relabel: deferred filter present")
    blocks = _dense_blocks(seed, non_dense_dims, dense_dims)
    if blocks is None:
        raise _SumBlockCooFallback("relabel: sparse/ragged Var seed")
    n_lead, dense_labels = blocks
    n_dense = dense_labels.height

    # --- Step 3: positional coef chain (mirror of _build_block_coo_plan).
    coef = np.full(n, coef_scalar, dtype=np.float64)
    non_dense_set = set(non_dense_dims)
    dense_set = set(dense_dims)

    lead_table = None
    if non_dense_dims:
        lead_table = seed.select(non_dense_dims).unique(maintain_order=True)
        if lead_table.height != n_lead:
            raise _SumBlockCooFallback("relabel: lead-table cardinality")

    for atomic, direction in meta.param_sources:
        # Under the classifier a Param's dims ⊆ var.dims ∪ map_extras ∪
        # axis_cols.  When map frames are present, no Param references a
        # map_extra (such a multiply would have baked the map eagerly,
        # clearing where_map_frames) — so every relabel Param's dims that
        # matter are ⊆ var.dims.  A Param dim purely in axis_cols (not in
        # var.dims) yields an empty shared set ⇒ fall back.
        shared = [d for d in var_dims if d in atomic.dims]
        if not shared:
            raise _SumBlockCooFallback("relabel: no-shared Param")
        if not set(atomic.dims).issubset(var_dim_set):
            raise _SumBlockCooFallback("relabel: Param dim outside var.dims")

        shared_set = set(shared)
        has_lead = bool(shared_set & non_dense_set)
        has_dense = bool(shared_set & dense_set)

        if has_lead and not has_dense:
            # Lead-only: Param constant within each block.
            atomic_lf = atomic.lazy
            lt_a, at_a = _align_enum_join_keys(lead_table.lazy(), atomic_lf, shared)
            aligned = collect_in_join_order(
                lt_a.join(at_a, on=shared, how="left", maintain_order="left")
            )
            if aligned.height != n_lead or aligned["value"].null_count() > 0:
                raise _SumBlockCooFallback("relabel: lead-only mis-align")
            block_vals = aligned["value"].to_numpy().astype(np.float64, copy=False)
            repeated = np.repeat(block_vals, n_dense)
            if direction >= 0:
                coef = coef * repeated
            else:
                coef = coef / repeated

        elif has_dense and not has_lead and shared == dense_dims:
            # Dense-only: one dense vector shared by every block, taken only
            # when the Param has the labels of the block.
            atomic_df = (dense_param_frames or {}).get(id(atomic))
            if atomic_df is None:
                atomic_df = collect_in_join_order(atomic.lazy)
            dense_vals = _dense_values(atomic_df, dense_labels, dense_dims)
            if dense_vals is None:
                raise _SumBlockCooFallback("relabel: dense-only sparse")
            tiled = np.tile(dense_vals, n_lead)
            if direction >= 0:
                coef = coef * tiled
            else:
                coef = coef / tiled

        elif has_dense:
            # Lead-subset + dense: positional left-join on the FULL shared
            # with maintain_order="left" (order-preserving in polars 1.40.1).
            atomic_lf = atomic.lazy
            seed_a, at_a = _align_enum_join_keys(seed.lazy(), atomic_lf, shared)
            aligned = collect_in_join_order(
                seed_a.join(at_a, on=shared, how="left", maintain_order="left")
            )
            if aligned.height != n or aligned["value"].null_count() > 0:
                raise _SumBlockCooFallback("relabel: lead+dense mis-align")
            vals = aligned["value"].to_numpy().astype(np.float64, copy=False)
            if direction >= 0:
                coef = coef * vals
            else:
                coef = coef / vals

        else:
            raise _SumBlockCooFallback("relabel: Param overlaps neither axis")

    # --- Step 4: attach coef to the pre-sorted seed (positional — coef[i]
    # is the product for seed row i).  Carry only the var dims + col_id.
    result = seed.select(*var_dims, "col_id").with_columns(
        coef=pl.Series("coef", coef, dtype=pl.Float64)
    )

    # --- Step 5: apply the map-effect Where frames (e.g. flow_to_n) to
    # introduce the kept map dims (n).  This is an inner-join on the map
    # frame's shared keys (var dims); it may relabel 1:1 or fan a row out to
    # several DISTINCT (keep, col_id) rows — each still a single-element
    # group, so NO summation either way.  The map frame is small; the result
    # stays at relabel-output resolution, never the full param×map product.
    res_lf, res_dims = _apply_where_map_frames(
        result.lazy(), tuple(var_dims) + ("col_id", "coef"), meta.where_map_frames
    )

    # --- Step 6: project to (*keep, col_id, coef) and attach _rid by
    # inner-joining row_index on ``on`` (⊆ keep).  No group-by, no reduceat:
    # single-element groups mean the relabel is the final coefficient.
    # Steps 5 and 6 are one lazy plan and must run in this order: joining
    # row_index first would join on ``on`` minus the map's dims (e.g. (d, t)
    # without n), a many-to-many product of every node with every flow per
    # timestep.  ``collect_in_join_order`` keeps polars 2.x from reordering.
    reduced = res_lf.select(*keep, "col_id", "coef")
    ri_a, res_a = _align_enum_join_keys(row_index_lf, reduced, on)
    joined_ri = ri_a.join(res_a, on=on, how="inner")
    return collect_in_join_order(
        joined_ri.select("_rid", "col_id", "coef", *_block_coo_keep_cols(keep_dims))
    )


def _build_sum_block_coo_plan(
    row_index_lf: pl.LazyFrame,
    axis_cols: list[str],
    meta: SumBlockMeta,
    on: list[str],
    dense_spec: dict,
    keep_dims: tuple[str, ...] | None = None,
    *,
    dense_param_frames: dict[int, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Evaluate a ``Sum``-wrapped ``Var × Param-chain`` LHS term (Phase
    C-3a) by rebuilding the unreduced product from the
    :class:`SumBlockMeta` recipe and reducing it in-block, WITHOUT polars'
    join + group_by.

    Returns an eager :class:`polars.DataFrame` with columns
    ``(_rid, col_id, coef[, *keep_dims])`` — the same emission contract as
    :func:`_build_block_coo_plan`, so the canonical builder consumes it
    unchanged.

    Branch (relabel vs combining)
    -----------------------------
    When ``reduce_dims ⊆ var.dims`` (e.g. ``nodeBalance_eq``,
    ``over=("p","source","sink") ⊆ v_flow.dims``) every ``(*keep, col_id)``
    reduce group is SINGLE-ELEMENT — the Sum is a pure RELABEL, no
    coefficient summation — so we delegate to
    :func:`_build_sum_block_coo_relabel`, which mirrors
    :func:`_build_block_coo_plan`'s bounded *positional* per-block
    slice-multiply and emits directly (peak bounded by the Var grid + numpy
    buffers, NOT the full unreduced product).  Otherwise (genuine coef
    combining: a reduced dim is NOT a Var dim, e.g. a map-introduced ``h``
    fanned out and summed) we take the materialize-then-reduce path below,
    which is correct but peaks at the full unreduced product.

    Materialize-then-reduce algorithm (combining path)
    --------------------------------------------------
    1. **Seed** = ``meta.var_source.frame`` (PRE-SORTED by ``(non_dense…,
       dense…)`` per the dense_axes contract — verified by the caller via
       :func:`_verify_dense_sorted`).  Carry ``col_id`` + the Var dims.
    2. **Bake ``meta.where_frames``** (deferred pure-filter, semi-join,
       order-preserving) onto the seed; one on a map dim after step 3.
    3. **Apply ``meta.where_map_frames``** via :func:`_apply_where_map_frames`
       to introduce the map dims (e.g. ``n``).  This is an inner-join that
       can reorder, so we re-establish a deterministic order in step 5.
    4. **Multiply the FULL ``meta.param_sources``** in chain order (seed
       ``coef_scalar``, ``*value`` for ``dir >= 0`` / ``/value`` for
       ``dir < 0``).  Each Param is left-joined onto the accumulator on its
       shared dims with ``maintain_order="left"`` (verified order-preserving
       in polars 1.40.1) — the SAME IEEE-double op sequence as the polars
       prune-down chain.  A sparse Param (a join that introduces a null
       ``value``) means the recipe's unreduced product is not dense over
       this accumulator ⇒ raise the fallback sentinel.
    5. **Reduce** over ``reduce_dims`` to ``keep``: sort the unreduced frame
       by ``(*keep, col_id, *reduce_dims, coef)`` (a FIXED canonical order)
       and sum ``coef`` per ``(*keep, col_id)`` group via
       ``np.add.reduceat`` over the group boundaries.  The fixed sort order
       guarantees run-to-run determinism, and it is the order
       :func:`_sum_cells_in_fixed_order` sums the reduced ``term.lazy`` in,
       so a multi-row group (true coef combining) gets the same bits on
       either path.  Where each group is a single row (e.g. nodeBalance —
       each flow is a distinct ``col_id`` mapping to one node) the sum is a
       1-element sum ⇒ BIT-IDENTICAL to polars' group_by.
    6. **Attach ``_rid``** by inner-joining ``row_index_lf`` on ``on``
       (Enum-aligned).  Return selecting ``_rid, col_id, coef[, *keep]``.

    Fallback contract
    -----------------
    On ANY shape this cannot reconstruct + reduce bit-equivalently it
    raises :class:`_SumBlockCooFallback`; the caller catches it and uses
    the reduced ``term.lazy`` emission verbatim (byte-identical to today).
    """
    var_source = meta.var_source
    var_dims = list(var_source.dims)

    # --- Relabel fast-path: reduce_dims ⊆ var.dims (and one column per Var
    # row) ⇒ single-element groups ⇒ no summation ⇒ skip the full-product
    # sort + reduceat.  Bit-identical.
    if _sum_is_relabel(var_source, dense_spec["reduce_dims"]):
        if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
            sys.stderr.write("[block_coo profile]\tkind=sum\tpath=relabel\n")
            sys.stderr.flush()
        return _build_sum_block_coo_relabel(
            row_index_lf,
            axis_cols,
            meta,
            on,
            dense_spec,
            keep_dims,
            dense_param_frames=dense_param_frames,
        )
    if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
        sys.stderr.write("[block_coo profile]\tkind=sum\tpath=combining\n")
        sys.stderr.flush()

    keep = list(dense_spec["keep"])
    # ``reduce_dims`` (= dense_spec["reduce_dims"]) is summed out implicitly:
    # the group_by on (*keep, col_id) below collapses every open dim not in
    # ``keep``, which by the classifier's partition guarantee is exactly the
    # reduce-dims set.
    coef_scalar = float(meta.coef_scalar)

    # --- Step 1: seed = pre-sorted Var grid (col_id + var dims).
    seed_df = var_source.frame.select(*var_dims, "col_id")
    acc_lf = seed_df.lazy()
    acc_dims = list(var_dims)

    # --- Steps 2 and 3: bake the deferred pure filters (semi-join) and the
    # map-effect frames (inner-join, dim-extending); a filter on a dim that a
    # map frame adds goes after it.
    acc_lf, acc_dims_t = _apply_deferred_wheres(
        acc_lf, acc_dims, meta.where_frames, meta.where_map_frames
    )
    acc_dims = list(acc_dims_t)

    # --- Step 4: multiply the FULL Param chain in order.  Use a left-join
    # per atomic with maintain_order="left" (order-preserving in polars
    # 1.40.1) so we can read each value column into a numpy buffer aligned
    # to the accumulator and multiply in the SAME order as the polars chain.
    # We carry ``value`` columns one at a time (rename uniquely) so the
    # accumulator stays narrow.
    acc = collect_in_join_order(acc_lf)
    n = acc.height
    if n == 0:
        # Empty after filter — emit the empty (_rid, col_id, coef[, *keep])
        # frame.  keep_dims (warm site) dtypes come from the seed schema.
        return _empty_block_coo_frame(seed_df, keep_dims)

    coef = np.full(n, coef_scalar, dtype=np.float64)
    for atomic, direction in meta.param_sources:
        shared = [d for d in acc_dims if d in atomic.dims]
        atomic_lf = atomic.lazy.rename({"value": "__sb_val"})
        if shared:
            acc_a, at_a = _align_enum_join_keys(acc.lazy(), atomic_lf, shared)
            aligned = collect_in_join_order(
                acc_a.join(
                    at_a.select(*shared, "__sb_val"),
                    on=shared,
                    how="left",
                    maintain_order="left",
                )
            )
        else:
            # Param with no shared dim ⇒ a scalar broadcast (single row) or
            # a cross-product we won't reduce cleanly.  Only a single-row
            # Param is safe (broadcast); anything else falls back.
            atomic_df = collect_in_join_order(atomic.lazy)
            if atomic_df.height != 1:
                raise _SumBlockCooFallback("no-shared multi-row Param")
            aligned = acc.with_columns(pl.lit(float(atomic_df["value"][0])).alias("__sb_val"))
        if aligned.height != n:
            # A left join that changed the row count means a Param key
            # expansion (duplicate keys) — the recipe's product is no longer
            # 1:1 with the seed rows ⇒ fall back.
            raise _SumBlockCooFallback("Param key expansion")
        if "__sb_val" not in aligned.columns:
            raise _SumBlockCooFallback("Param value column missing")
        if aligned["__sb_val"].null_count() > 0:
            # Sparse Param: the recipe's unreduced product is not dense over
            # the accumulator (a polars inner-join chain would DROP these
            # rows, not null them).  Reproducing the drop here positionally
            # is fragile; fall back to the guaranteed-correct reduced path.
            raise _SumBlockCooFallback("sparse Param (null after left join)")
        vals = aligned["__sb_val"].to_numpy().astype(np.float64, copy=False)
        if direction >= 0:
            coef = coef * vals
        else:
            coef = coef / vals
        # ``aligned`` preserves the accumulator's row order (maintain_order
        # ="left"); keep ``acc`` as the order-of-record for the next factor.
        acc = aligned.drop("__sb_val")

    # --- Step 5: deterministic reduce over reduce_dims to keep.  Attach the
    # unreduced coef to the accumulator, sort by (*keep, col_id) (a FIXED
    # canonical order), and sum per (*keep, col_id) group with
    # np.add.reduceat over the group boundaries.
    reduced_dims = [d for d in acc_dims if d not in keep]
    unreduced = acc.select(*keep, "col_id", *reduced_dims).with_columns(
        coef=pl.Series("coef", coef, dtype=pl.Float64)
    )
    group_keys = keep + ["col_id"]
    # A group holds several coefficients of one cell (a reduced dim that is not a Var dim, or a Var whose
    # rows share columns).  Sum them in the order of every dim, then the coefficient — the order
    # ``_sum_cells_in_fixed_order`` sums the reduced ``term.lazy`` in — not in the accumulator's order,
    # which the map-effect join can change from run to run.
    unreduced = unreduced.sort([*group_keys, *reduced_dims, "coef"])
    m = unreduced.height
    if m == 0:
        return _empty_block_coo_frame(seed_df, keep_dims)
    coef_sorted = unreduced["coef"].to_numpy().astype(np.float64, copy=False)
    # Group boundaries: first row of each distinct (*keep, col_id) tuple.
    # Build a boolean "is new group" mask via a struct equality shift.  The
    # very first row's shift(1) is null ⇒ the inequality is null; fill it
    # True (a new group always starts at row 0) and cast to a dense bool
    # array so np.flatnonzero / np.add.reduceat operate on contiguous data.
    is_new = (
        unreduced.select(
            (pl.struct(group_keys) != pl.struct(group_keys).shift(1)).fill_null(True).alias("__new")
        )["__new"]
        .to_numpy()
        .astype(bool, copy=False)
    )
    starts = np.flatnonzero(is_new)
    reduced_coef = np.add.reduceat(coef_sorted, starts)
    reduced = (
        unreduced[starts]
        .select(*keep, "col_id")
        .with_columns(coef=pl.Series("coef", reduced_coef, dtype=pl.Float64))
    )

    # --- Step 6: attach _rid via row_index inner-join on ``on``.
    ri_a, res_a = _align_enum_join_keys(row_index_lf, reduced.lazy(), on)
    joined_ri = ri_a.join(res_a, on=on, how="inner")
    return collect_in_join_order(
        joined_ri.select("_rid", "col_id", "coef", *_block_coo_keep_cols(keep_dims))
    )


def _where_pushdown_disabled() -> bool:
    """Return True when ``POLAR_HIGH_DISABLE_WHERE_PUSHDOWN=1``.

    Mirror of :func:`_prune_down_disabled`.  When set, :func:`Where`
    falls back to its original behaviour — eager inner-join into
    ``term.lazy`` and ``var_source`` / ``coef_scalar`` / ``where_frames``
    cleared — so users have a safety hatch if the deferred-filter path
    drifts.  Sum / Lag still bake any pre-existing ``where_frames`` for
    correctness; the env-var only controls the pushdown record itself.
    """
    return os.environ.get("POLAR_HIGH_DISABLE_WHERE_PUSHDOWN") == "1"


def _merge_param_sources(
    a: list[tuple[Param, int]] | None,
    b: list[tuple[Param, int]] | None,
    *,
    flip_other: bool,
) -> list[tuple[Param, int]] | None:
    """Combine two source lists for ``Param * Param`` (flip_other=False)
    or ``Param / Param`` (flip_other=True).  Returns None when both
    inputs are None (no tracking needed).
    """
    if a is None and b is None:
        return None
    out: list[tuple[Param, int]] = []
    if a is not None:
        out.extend(a)
    if b is not None:
        if flip_other:
            out.extend((p, -s) for p, s in b)
        else:
            out.extend(b)
    return out


def _scale_finite_bound(b, f: float):
    """Scale the finite entries of a scalar-or-array variable bound by
    ``f`` (see :meth:`Var.scale_bounds`)."""
    if isinstance(b, np.ndarray):
        out = b.copy()
        fin = np.isfinite(out)
        out[fin] = out[fin] * f
        return out
    if math.isfinite(b):
        return float(b) * f
    return b


def _check_bound_direction(vals, *, which: str, var_name: str, where: str) -> None:
    """Reject a ``+inf`` lower bound or a ``-inf`` upper bound.

    Such a bound makes the column infeasible on its own, and the MPS
    BOUNDS ladder cannot express it (it would silently drop the bound,
    so an exported model would differ from the solved one).  ``vals`` is
    a float or a float64 array.
    """
    bad_sign = 1.0 if which == "lower" else -1.0
    arr = np.asarray(vals, dtype=np.float64)
    bad = np.isinf(arr) & (np.sign(arr) == bad_sign)
    if bad.any():
        word = "+inf" if which == "lower" else "-inf"
        if arr.ndim:
            where = f"{where} ({int(np.count_nonzero(bad))} of {arr.size} elements)"
        raise ValueError(
            f"add_var({var_name!r}): {which} bound is {word} in {where}; a "
            f"{which} bound of {word} is never feasible and cannot be "
            f"written to MPS (use {'-inf' if which == 'lower' else '+inf'} "
            f"for an unbounded side)"
        )


def _resolve_var_bound(
    bound,
    *,
    which: str,
    default: float,
    var_name: str,
    var_dims: tuple[str, ...],
    var_frame: pl.DataFrame,
):
    """Normalise an ``add_var`` ``lower`` / ``upper`` argument.

    * Scalar: anything ``numbers.Real`` (``int`` / ``float`` / numpy
      scalars / ``fractions.Fraction`` ...) is returned UNCHANGED — the
      scalar fast path, byte-identical to the historical behaviour
      (consumers apply ``float()`` themselves).  A 0-d numpy array is
      converted with ``float()`` (stored as a plain float so it is never
      mistaken for a per-column array).  ``bool`` / ``np.bool_`` are
      rejected (``TypeError``) — ``upper=True`` is almost certainly a
      mistake, not a bound of 1.
    * :class:`Param`: its dims must be a subset of ``var_dims``.  It is
      left-joined onto the variable's index rows on its dims (so a
      lower-dim Param broadcasts over the remaining var dims) and
      returned as a float64 ``np.ndarray`` aligned positionally with
      ``var_frame`` rows.  Variable elements with no matching Param row,
      and Param rows whose value is null / NaN, get ``default``
      (``0.0`` for lower, ``+inf`` for upper) — a sparse bound Param
      only tightens where it has rows.  Param rows that match no
      variable row are ignored; that includes rows whose key is outside
      the variable's ``pl.Enum`` vocabulary (they cast to null) and rows
      with a null key (null never matches).  A ``pl.Enum`` vs
      ``pl.Utf8`` key mismatch is aligned automatically; two ``pl.Enum``
      keys whose category sets are disjoint / non-nested raise
      ``ValueError``, and other dtype mismatches (e.g. ``Utf8`` vs
      ``Int64``) raise polars' join error.  A zero-dim Param
      (``Param.scalar``) collapses to a scalar bound.  Duplicate Param
      rows on its dims raise (the bound would be ambiguous).

    Both forms reject a ``+inf`` lower or a ``-inf`` upper bound
    (``ValueError``); ``-inf`` lower / ``+inf`` upper pass through.  An
    element whose lower bound exceeds its upper bound is NOT rejected
    here — exactly like a scalar ``lower > upper``, it makes the LP
    infeasible at solve time.
    """
    if isinstance(bound, Param):
        pdims = tuple(bound.dims)
        extra = [d for d in pdims if d not in var_dims]
        if extra:
            raise ValueError(
                f"add_var({var_name!r}): {which} bound Param has dims "
                f"{list(extra)} that are not dims of the variable "
                f"{list(var_dims)}; a bound Param's dims must be a subset "
                f"of the variable's dims"
            )
        bf = bound.frame
        if not pdims:
            if bf.height != 1:
                raise ValueError(
                    f"add_var({var_name!r}): zero-dim {which} bound Param "
                    f"must have exactly one row, got {bf.height}"
                )
            val = bf["value"].cast(pl.Float64)[0]
            if val is None or math.isnan(val):
                return default
            _check_bound_direction(
                val, which=which, var_name=var_name, where="the zero-dim bound Param"
            )
            return float(val)
        if bf.height and bf.select(pl.struct(list(pdims)).is_duplicated().any()).item():
            raise ValueError(
                f"add_var({var_name!r}): {which} bound Param has duplicate "
                f"rows on its dims {list(pdims)}; each variable element "
                f"must map to at most one bound value"
            )
        n = var_frame.height
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        on = list(pdims)
        left = var_frame.select(on)
        right = bf.select(*on, pl.col("value").cast(pl.Float64).alias("__bnd_val"))
        left, right = _align_enum_join_keys(left, right, on)
        # Param keys are unique (checked above), so a left join keeps
        # exactly one output row per variable row, in variable-row order.
        joined = left.join(right, on=on, how="left", maintain_order="left")
        if joined.height != n:
            raise RuntimeError(
                f"add_var({var_name!r}): {which} bound alignment produced "
                f"{joined.height} rows for {n} variable elements"
            )
        vals = joined["__bnd_val"].fill_nan(None).fill_null(default)
        out = vals.to_numpy().astype(np.float64, copy=True)
        _check_bound_direction(out, which=which, var_name=var_name, where="the bound Param")
        return out
    if isinstance(bound, (bool, np.bool_)):
        raise TypeError(
            f"add_var({var_name!r}): {which} bound must be a number or a "
            f"Param, got {type(bound).__name__}"
        )
    if isinstance(bound, np.ndarray):
        if bound.ndim != 0 or bound.dtype.kind not in "iuf":
            raise TypeError(
                f"add_var({var_name!r}): {which} bound array must be a 0-d "
                f"numeric numpy array (use a Param for per-element bounds), "
                f"got shape {bound.shape} dtype {bound.dtype}"
            )
        bound = float(bound)
    elif not isinstance(bound, numbers.Real):
        raise TypeError(
            f"add_var({var_name!r}): {which} bound must be a number or a "
            f"Param, got {type(bound).__name__}"
        )
    _check_bound_direction(float(bound), which=which, var_name=var_name, where="the scalar bound")
    return bound


def _mps_col_bound_lines(nm: str, lo: float, hi: float, fmt, integer: bool = False) -> str:
    """BOUNDS-section lines for ONE column with bounds ``[lo, hi]``.

    The same bound-shape ladder :meth:`Problem.write_mps` applies per
    scalar-bound family, evaluated for a single column (used for
    families with per-element bounds).  Returns ``""`` for the MPS
    default ``[0, +inf]`` of a continuous column; an *integer* column
    with ``[0, +inf]`` gets an explicit `` PL`` line, because MPS readers
    (HiGHS, CPLEX) read an integer column without bounds as binary
    ``[0, 1]``.
    """
    if math.isfinite(lo) and lo == 0.0 and math.isinf(hi) and hi > 0:
        return f" PL bnd  {nm}\n" if integer else ""
    if math.isinf(lo) and lo < 0 and math.isinf(hi) and hi > 0:
        return f" FR bnd  {nm}\n"
    if math.isinf(lo) and lo < 0 and math.isfinite(hi):
        return f" MI bnd  {nm}\n UP bnd  {nm}  {fmt(hi)}\n"
    if math.isfinite(lo) and math.isinf(hi) and hi > 0:
        return f" LO bnd  {nm}  {fmt(lo)}\n"
    if math.isfinite(lo) and math.isfinite(hi):
        return f" LO bnd  {nm}  {fmt(lo)}\n UP bnd  {nm}  {fmt(hi)}\n"
    out = ""
    if math.isfinite(lo):
        out += f" LO bnd  {nm}  {fmt(lo)}\n"
    if math.isfinite(hi):
        out += f" UP bnd  {nm}  {fmt(hi)}\n"
    return out


class Var:
    """A variable family.  ``frame`` carries columns ``*dims, col_id``.

    ``Var.frame`` stays an eager polars DataFrame — it's small (one row
    per LP column), produced once in :meth:`Problem.add_var`, and
    consumed by both flextool integration (``v.frame["col_id"].unique()``)
    and ``Problem.solve`` (col_id → bound/name lookups).  Algebra ops on
    Var lazify on the fly so the resulting ``_Term`` is lazy.

    ``lower`` / ``upper`` are each EITHER a scalar (one bound shared by
    every column of the family — the historical form, kept verbatim so
    existing callers emit a byte-identical LP) OR a float64
    ``np.ndarray`` of length ``frame.height`` holding one bound per
    column, positionally aligned with ``frame`` rows (i.e. with
    ``frame["col_id"]``).  :meth:`Problem.add_var` produces the array
    form when a :class:`Param` bound is given.  Bound consumers read
    them through :meth:`col_lower` / :meth:`col_upper` (scatter-ready
    values) and rescale them through :meth:`scale_bounds`.

    ``bound_param_names`` records the ``.name`` of every named
    :class:`Param` passed as a ``lower`` / ``upper`` bound.  Bound Params
    are resolved to numbers at :meth:`Problem.add_var` time and are NOT
    tracked afterwards, so :meth:`WarmProblem.declare_mutable` /
    :meth:`WarmProblem.update_param` refuse these names (change such
    bounds with :meth:`WarmProblem.set_col_bounds` instead).

    A Var built directly (not through :meth:`Problem.add_var`) may map
    several frame rows to one ``col_id`` — e.g. a variable that keeps one
    column over a run of time steps, indexed on every step.  Terms built
    from it are summed per ``(row, col)`` like any duplicate cell;
    :attr:`col_ids_unique` tells the builders that a Sum over its rows may
    combine coefficients."""

    __slots__ = (
        "name",
        "dims",
        "frame",
        "lower",
        "upper",
        "integer",
        "bound_param_names",
        "_col_ids_unique",
    )

    def __init__(
        self,
        name: str,
        dims: tuple[str, ...],
        frame: pl.DataFrame,
        lower: float = 0.0,
        upper: float = float("inf"),
        integer: bool = False,
    ):
        self.name = name
        self.dims = tuple(dims)
        # Var.frame is intentionally eager — see class docstring.
        if isinstance(frame, pl.LazyFrame):
            frame = frame.collect()
        self.frame = frame
        self.lower = lower
        self.upper = upper
        self.integer = integer
        self.bound_param_names: tuple[str, ...] = ()
        self._col_ids_unique: bool | None = None

    @property
    def col_ids_unique(self) -> bool:
        """True when every frame row has its own ``col_id`` (always for a
        family declared with :meth:`Problem.add_var` and its renamed
        views).  Computed once per Var."""
        if self._col_ids_unique is None:
            ids = self.frame["col_id"].to_numpy()
            self._col_ids_unique = bool(
                ids.size < 2 or (np.diff(ids) > 0).all() or np.unique(ids).size == ids.size
            )
        return self._col_ids_unique

    @property
    def has_elementwise_bounds(self) -> bool:
        """True when ``lower`` or ``upper`` is a per-column array."""
        return isinstance(self.lower, np.ndarray) or isinstance(self.upper, np.ndarray)

    def col_lower(self) -> float | np.ndarray:
        """Lower bound in scatter-ready form: ``float`` for a scalar bound
        (identical to the historical ``float(v.lower)``), else the
        per-column float64 array aligned with ``frame`` rows.  Use as
        ``col_lb[v.frame["col_id"].to_numpy()] = v.col_lower()``."""
        b = self.lower
        return b if isinstance(b, np.ndarray) else float(b)

    def col_upper(self) -> float | np.ndarray:
        """Upper-bound counterpart of :meth:`col_lower`."""
        b = self.upper
        return b if isinstance(b, np.ndarray) else float(b)

    def scale_bounds(self, factor: float) -> None:
        """Multiply every FINITE bound value by ``factor`` in place.

        Column-scaling hook (e.g. an autoscale Layer 2 column factor
        ``f`` maps ``x = f * x_scaled`` ⇒ bounds scale by ``1/f`` — the
        caller passes the factor it wants applied).  Infinite bounds are
        left untouched.  Scalar bounds stay scalars (``float(b) * f``,
        the exact historical arithmetic); per-column arrays are scaled
        element-wise with the same per-entry arithmetic, so each column
        is scaled exactly as a scalar bound with that value would be.
        """
        f = float(factor)
        self.lower = _scale_finite_bound(self.lower, f)
        self.upper = _scale_finite_bound(self.upper, f)

    def to_expr(self) -> Expr:
        f = self.frame.lazy().with_columns(coef=pl.lit(1.0)).select(*self.dims, "col_id", "coef")
        return Expr([_Term(f, self.dims, var_source=self)])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            f = (
                self.frame.lazy()
                .with_columns(coef=pl.lit(float(other)))
                .select(*self.dims, "col_id", "coef")
            )
            return Expr([_Term(f, self.dims, var_source=self, coef_scalar=float(other))])
        if isinstance(other, Param):
            shared = [d for d in self.dims if d in other.dims]
            new_dims = tuple(dict.fromkeys(self.dims + other.dims))
            lf = self.frame.lazy()
            if shared:
                other_lf = other.lazy
                if _composite_prune_applies(other, shared):
                    other_lf = _prune_composite_lazy(other._op, [lf], shared)
                lf, right_lf = _align_enum_join_keys(lf, other_lf, shared)
                j = lf.join(right_lf, on=shared, how="inner")
            else:
                j = lf.join(other.lazy, how="cross")
            j = j.rename({"value": "coef"}).select(*new_dims, "col_id", "coef")
            psrc = other._sources_for_propagation()
            return Expr(
                [
                    _Term(
                        j,
                        new_dims,
                        param_sources=psrc,
                        var_source=self,
                        coef_scalar=other._value_scalar,
                    )
                ]
            )
        return NotImplemented

    __rmul__ = __mul__

    def __neg__(self):
        return self.to_expr() * -1.0

    def __add__(self, o):
        return self.to_expr() + o

    def __sub__(self, o):
        return self.to_expr() - o

    def __radd__(self, o):
        return self.to_expr() + o

    def __rsub__(self, o):
        return _to_expr(o) - self.to_expr()


@dataclass(frozen=True)
class SumBlockMeta:
    """Inert reconstruction recipe captured at ``Sum``-time (Phase C-2).

    When a block-eligible term (``var_source`` present, non-empty
    ``param_sources`` list, non-empty ``over``) is reduced by
    :func:`Sum`, the aggregation clears ``var_source`` and survivor-
    filters ``param_sources`` on the returned term, discarding the
    information needed to rebuild the pre-Sum ``row_index → Var → P1 →
    P2 …`` chain and reduce it in-block.  :class:`SumBlockMeta` snapshots
    that pre-Sum state so a future block-COO classifier (Phase C-3) can
    evaluate the Sum-wrapped chain by rebuilding from leaves and reducing
    within the block.

    All fields are captured from the PRE-Sum term, *before* any clearing
    or survivor-filtering:

    * ``var_source`` — the originating :class:`Var`.
    * ``param_sources`` — the FULL pre-Sum ``list[(Param, direction)]``,
      NOT survivor-filtered: block-COO needs every factor, including
      Params whose dims are summed out (e.g. ``p_unitsize`` over ``p``).
    * ``coef_scalar`` — the cumulative constant scalar folded into coef.
    * ``where_frames`` — the pre-Sum deferred pure-filter frames and the
      Sum's own ``where=`` frame.
    * ``where_map_frames`` — the pre-Sum deferred map-effect frames.  Not the
      ones a Param multiply baked (``_Term.baked_map_frames``): the open dims
      then miss that frame's dims, and :func:`_sum_block_coo_classify`
      declines the recipe.
    * ``reduce_dims`` — the dims summed out (the Sum's ``over``).
    * ``keep`` — the post-Sum open dims (the returned term's dims).

    This class is currently INERT: nothing reads it (confirmed by grep).
    It is set ONLY at the point of reduction in :func:`Sum`, never
    propagated through later :class:`Expr` ops or a nested / re-reduced
    :func:`Sum` (those set it to ``None``), so a stale recipe can never
    attach to an already-reduced term.
    """

    var_source: Var
    param_sources: tuple[tuple[Param, int], ...]
    coef_scalar: float
    where_frames: tuple[pl.LazyFrame, ...] | None
    where_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None
    reduce_dims: tuple[str, ...]
    keep: tuple[str, ...]


def _forward_sum_block_meta_param_mul(
    meta: SumBlockMeta,
    q: Param,
    *,
    flip: bool,
) -> SumBlockMeta | None:
    """D1: forward a ``SumBlockMeta`` recipe through a post-Sum
    ``Expr * Param`` (``flip=False``) or ``Expr / Param`` (``flip=True``).

    The captured recipe rebuilds the pre-Sum ``Var × P1 × P2 …`` chain on
    the Var grid and reduces it in-block, so a Param multiplied AFTER the
    Sum can only ride along when its rows align with the rows the recipe
    already produces — i.e. its dims sit inside the surviving ``keep`` set
    and do NOT touch a summed-out ``reduce_dims`` (which would re-introduce
    a collapsed axis the recipe can no longer broadcast over).

    SAFE — ``set(q.dims) ⊆ set(meta.keep)`` AND
    ``set(q.dims) ∩ set(meta.reduce_dims) == ∅``: append ``q``'s atomic
    ``(Param, direction)`` constituents to ``param_sources`` (flipping
    direction for division, mirroring :func:`_merge_param_sources`) and
    fold ``q``'s folded constant ``_value_scalar`` into ``coef_scalar``
    exactly as the live Param arm folds it into ``_Term.coef_scalar``.
    Returns the forwarded recipe.

    DECLINE (option b) — ``q`` introduces a new dim (``⊄ keep``) or
    re-introduces a summed dim (``∩ reduce_dims``): the recipe cannot be
    reconstructed bit-equivalently, so return ``None`` (the term takes the
    bounded fallback) AND emit a loud, always-on marker naming the
    offending shape for a future "option a" dim-extending builder.
    """
    q_dims = set(q.dims)
    keep_set = set(meta.keep)
    reduce_set = set(meta.reduce_dims)
    if q_dims.issubset(keep_set) and not (q_dims & reduce_set):
        psrc_other = q._sources_for_propagation()
        merged = _merge_param_sources(list(meta.param_sources), psrc_other, flip_other=flip)
        new_scalar = (
            meta.coef_scalar / q._value_scalar if flip else meta.coef_scalar * q._value_scalar
        )
        return replace(
            meta,
            param_sources=tuple(merged) if merged is not None else (),
            coef_scalar=new_scalar,
        )
    # DECLINE — emit the always-on marker, then drop the recipe.
    import warnings

    op = "Expr / Param" if flip else "Expr * Param"
    new_dims = sorted(q_dims - keep_set)
    reintroduced = sorted(q_dims & reduce_set)
    qname = q.name if q.name is not None else "<anonymous>"
    warnings.warn(
        "[sum-block-meta DECLINE] post-Sum "
        f"{op} drops the block-COO reconstruction recipe: Param "
        f"{qname!r} dims={tuple(q.dims)!r} "
        f"introduces new dim(s)={new_dims!r} (not in keep) "
        f"and/or re-introduces summed dim(s)={reintroduced!r} "
        f"(in reduce_dims); term keep={meta.keep!r} "
        f"reduce_dims={meta.reduce_dims!r}. The term reverts to the "
        "bounded fallback. To carry it, extend the block builder with a "
        'dim-extending branch ("option a") for this Param shape.',
        UserWarning,
        stacklevel=2,
    )
    return None


class _Term:
    """One additive term inside an Expr.

    ``dims`` are the *open* dims of the term — the dims that have not
    been collapsed by ``Sum``.  When this term is bound to a
    constraint's ``over=`` index, ``dims`` must all appear in that
    index (or be empty).

    ``lazy`` is a :class:`polars.LazyFrame` carrying columns
    ``*dims, col_id, coef`` (or just ``col_id, coef`` for collapsed
    terms).  Stored lazy so a chain of algebra ops (mul / sub / Sum /
    Where / Lag) builds up a single fused query that polars
    materializes once at constraint emission.  The ``.frame`` property
    collects on demand.

    ``param_sources`` — opt-in metadata for :class:`WarmProblem`'s
    Param-tracked auto-update.  Lists ``(Param, direction)`` tuples for
    every named :class:`Param` that contributed to this term's ``coef``
    column (direction +1 numerator, -1 denominator).  ``None`` when no
    tracking is requested — terms flowing through unnamed Params pay no
    overhead.  The Param object is held by reference so :class:`WarmProblem`
    can read its current value frame at build time.

    ``var_source`` — opt-in metadata used by the LHS Param-chain prune-
    down path (mirror of the RHS prune-down in
    ``_build_canonical_matrix``).  Holds the originating :class:`Var`
    (``Var.frame`` is the col_id source) and the eager Param chain
    multiplicand list, so the canonical / streaming / warm builders can
    rebuild a ``row_index → Var → P1 → P2 …`` join chain that prunes one
    atomic at a time instead of materialising the fully-merged Var×Param×
    Param… intermediate inside ``term.lazy``.  Set by :meth:`Var.__mul__`
    / :meth:`Expr.__mul__` and preserved through ``Expr.__sub__`` /
    ``__neg__`` / scalar multiplies / pure-filter :func:`Where`.
    Cleared (set to ``None``) by operations that change the term's row
    identity — :func:`Sum`, :func:`Lag`, and the "map effect" branch of
    :func:`Where` (when the filter frame contributes extra dims) —
    because the rebuilt chain would no longer mirror the
    post-aggregation/extension row set.

    ``where_frames`` — opt-in tuple of deferred filter frames recorded by
    pure-filter :func:`Where` calls (shared cols only, no map effect).
    Each entry is a :class:`polars.LazyFrame`; the filter is *not* baked
    into ``lazy`` so downstream prune-down can stay leaf-level.  The
    canonical / streaming / warm LHS builders bake these against the
    rebuilt ``row_index → Var → P1 → P2 …`` chain via
    :func:`_apply_where_frames`.  Stored as a tuple so accidental shared
    mutation between sibling terms is impossible.  Cleared by
    :func:`Sum` / :func:`Lag` / map-effect :func:`Where` (after baking)
    and by fallback paths that materialise ``lazy`` directly.

    ``where_map_frames`` — opt-in tuple of deferred *map-effect*
    :func:`Where` frames.  Each entry is ``(frame_lf, extras_frozenset)``
    where ``extras_frozenset`` is the set of frame columns NOT in the
    term's dims at the time of the Where call (the new open dims the
    frame introduces, e.g. ``flow_to_n`` mapping ``(p, source, sink) →
    n``).  Like ``where_frames``, the inner-join is *not* baked into
    ``lazy`` — instead the term's dims are extended with the extras at
    the Where call while ``var_source`` / ``param_sources`` /
    ``coef_scalar`` / ``where_frames`` are PRESERVED, so the LHS
    prune-down (and, later, block-COO) can still reach the leaves.  The
    dim-extending inner-join is baked via :func:`_apply_where_map_frames`
    at leaf-rebuild time (``_build_lhs_pruned_plan``) or at Sum / Lag /
    consumer-fallback.  Stored as a tuple of immutable
    ``(LazyFrame, frozenset)`` pairs.

    ``baked_map_frames`` — the map-effect frames that ``lazy`` already
    holds although ``var_source`` survives: a Param on a dim that the
    frame added made :func:`_bake_map_before_mul` join it.  A consumer of
    ``lazy`` must not join them again; a rebuild from ``var_source`` must
    (:func:`_rebuild_map_frames`).

    ``sum_block_meta`` — opt-in :class:`SumBlockMeta` snapshot of the
    pre-Sum reconstruction recipe, set ONLY on the term returned by a
    block-eligible :func:`Sum` reduction (Phase C-2).  Captures the
    pre-Sum ``var_source`` / FULL (un-filtered) ``param_sources`` /
    ``coef_scalar`` / ``where_frames`` / ``where_map_frames`` plus the
    Sum's ``over`` (``reduce_dims``) and the surviving open dims
    (``keep``), so a future block-COO classifier can rebuild and reduce
    the chain in-block.  ``None`` for every other term, including
    non-block-eligible Sums and nested / re-reduced Sums (never
    propagated through later ops).  Currently INERT — read nowhere.

    ``shared_cols`` — the term may hold one ``col_id`` on several rows
    (see :attr:`Var.col_ids_unique`); propagated through every op so a
    later :func:`Sum` reduces it in a fixed order.
    """

    __slots__ = (
        "lazy",
        "dims",
        "param_sources",
        "var_source",
        "coef_scalar",
        "where_frames",
        "where_map_frames",
        "baked_map_frames",
        "sum_block_meta",
        "shared_cols",
    )

    def __init__(
        self,
        lazy: pl.LazyFrame | pl.DataFrame,
        dims: tuple[str, ...],
        param_sources: list[tuple[Param, int]] | None = None,
        var_source: Var | None = None,
        coef_scalar: float = 1.0,
        where_frames: tuple[pl.LazyFrame, ...] | None = None,
        where_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None = None,
        sum_block_meta: SumBlockMeta | None = None,
        shared_cols: bool = False,
        baked_map_frames: tuple[tuple[pl.LazyFrame, frozenset[str]], ...] | None = None,
    ):
        if isinstance(lazy, pl.DataFrame):
            lazy = lazy.lazy()
        self.lazy = lazy
        self.dims = tuple(dims)
        self.param_sources = param_sources
        self.var_source = var_source
        # ``coef_scalar`` records the cumulative constant scalar (negation,
        # ``Expr * float``, ``Var * float``, ``Expr / float``) folded into
        # ``coef`` outside the Param-chain factorisation.  The LHS prune-
        # down (``_build_lhs_pruned_plan``) starts from
        # ``coef=coef_scalar`` so the rebuilt
        # ``row_index → Var → P1 → P2 …`` chain reproduces ``term.lazy``'s
        # signed coefficient.  Param/Var multiplies leave it at 1.0
        # because their factor is the Param's value column (tracked
        # separately in ``param_sources``), not a constant scalar.  Sum/
        # Where/Lag null out ``var_source`` so prune-down doesn't fire on
        # those terms — ``coef_scalar`` is irrelevant there.
        self.coef_scalar = float(coef_scalar)
        # Normalise to None or a tuple (immutable).
        if where_frames is None or len(where_frames) == 0:
            self.where_frames = None
        else:
            self.where_frames = tuple(where_frames)
        if where_map_frames is None or len(where_map_frames) == 0:
            self.where_map_frames = None
        else:
            self.where_map_frames = tuple(where_map_frames)
        self.baked_map_frames = tuple(baked_map_frames) if baked_map_frames else None
        # Inert Phase C-2 reconstruction recipe; read nowhere yet.
        self.sum_block_meta = sum_block_meta
        # True when the term's columns may repeat over its rows: it comes from a Var whose rows share
        # columns (``Var.col_ids_unique`` False), through any later op (``_term_shares_cols``).  A ``Sum``
        # over such a term combines coefficients, so it sums them in a fixed order.
        self.shared_cols = bool(shared_cols)

    @property
    def frame(self) -> pl.DataFrame:
        """Collected eager view.  Each access re-collects — terms are
        usually consumed once at constraint emission, so we don't
        cache."""
        return collect_in_join_order(self.lazy)


def _term_shares_cols(t: _Term) -> bool:
    """Whether ``t``'s columns may repeat over its rows (``_Term.shared_cols``)."""
    return t.shared_cols or (t.var_source is not None and not t.var_source.col_ids_unique)


def _sum_groups_are_single_rows(t: _Term, reduced: list[str]) -> bool:
    """Whether a ``Sum`` of ``t`` over ``reduced`` leaves one row in every ``(keep…, col_id)`` group, so the
    reduction adds no coefficients and polars' hash ``group_by`` gives the same bits in every run.

    True for a pure relabel (:func:`_sum_is_relabel`: every reduced dim is a dim of a Var whose rows have
    their own columns) and for a Sum that reduces none of the term's dims; a term whose columns repeat over
    its rows (:func:`_term_shares_cols`) never qualifies.  (A group of rows equal in every dim — a Param with
    a repeated key — is not a relabel either way; a group of two adds the same in any order.)"""
    if _term_shares_cols(t):
        return False
    if not reduced:
        return True
    return t.var_source is not None and _sum_is_relabel(t.var_source, reduced)


def _sum_cells_in_fixed_order(f: pl.LazyFrame, keep: list[str], reduced: list[str]) -> pl.LazyFrame:
    """``Sum``'s reduction of a term whose ``(keep…, col_id)`` groups may hold several rows: one
    ``(keep…, col_id, coef)`` row per group, the group's coefficients summed in a fixed order.

    The rows of a group are several coefficients of one cell (a reduced dim that is not a Var dim, or a Var
    whose rows share columns).  Three or more of them give different bits when added in a different order —
    ``1e16 + 1 - 1e16`` is ``0`` or ``1`` — and neither the order the joins before produce nor the way a
    polars ``group_by`` splits a group into partial sums (per chunk, per thread, per streaming morsel) is the
    same from run to run.  So the rows are sorted by every dim of the term, then the coefficient (rows equal
    in every dim come from a repeated key and are then added smallest first), and each group is summed with
    ``numpy.add.reduceat`` on one contiguous array (one fixed association, whatever the chunking).  The plan stays lazy: the reduction runs
    when it is collected, on the whole frame at once (``map_batches``, not streamed in pieces)."""
    keys = [*keep, "col_id"]
    in_schema = f.collect_schema()
    out_schema = {k: in_schema[k] for k in keys}
    out_schema["coef"] = pl.Float64

    def _reduce(df: pl.DataFrame) -> pl.DataFrame:
        if df.height == 0:
            return df.select(*keys, pl.col("coef").cast(pl.Float64))
        # ``col_id`` first: it nearly always tells two groups apart, so the sort rarely compares strings.
        # One chunk, in memory: polars sorts a join's many small chunks, or on its streaming engine, several
        # times slower.
        df = collect_in_memory(df.rechunk().lazy().sort(["col_id", *keep, *reduced, "coef"]))
        new_group = pl.any_horizontal([pl.col(c).ne_missing(pl.col(c).shift(1)) for c in keys])
        starts = np.flatnonzero(df.select(new_group.fill_null(True))[:, 0].to_numpy())
        # A null coefficient is skipped, as polars' ``sum`` skips it (an all-null group sums to 0).
        coef = df["coef"].cast(pl.Float64).fill_null(0.0).to_numpy()
        sums = np.add.reduceat(coef, starts)
        return df[starts].select(keys).with_columns(coef=pl.Series("coef", sums, dtype=pl.Float64))

    # The pushdowns stay off (polars 2.x's default, not 1.x's): a filter or projection after the Sum pushed
    # into the input would act on the unsummed rows, or drop a column ``_reduce`` needs.
    return f.select(*keys, *reduced, "coef").map_batches(
        _reduce,
        schema=out_schema,
        predicate_pushdown=False,
        projection_pushdown=False,
        slice_pushdown=False,
    )


def _to_expr(x) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, Var):
        return x.to_expr()
    raise TypeError(f"cannot convert {type(x).__name__} to an Expr")


class Expr:
    """A sum of terms (decision-variable contributions).

    The terms can have different open-dim sets — they're concatenated,
    not broadcast.  Broadcasting happens once, at constraint emission,
    via a join to the constraint's ``over=`` row index."""

    __slots__ = ("terms",)

    def __init__(self, terms: list[_Term]):
        self.terms = terms

    def __add__(self, other):
        return Expr(self.terms + _to_expr(other).terms)

    def __sub__(self, other):
        # D1: route through ``self + (-other)`` so the subtracted operand's
        # terms inherit the scalar-``__mul__`` (×-1) recipe forwarding —
        # negating ``coef`` AND ``coef_scalar`` AND the recipe's
        # ``coef_scalar`` — instead of rebuilding the terms here and
        # dropping ``sum_block_meta``.  ``__add__`` concatenates verbatim,
        # so the ``self`` side is untouched.  Behaviourally identical to the
        # prior open-coded negate (``coef``/``coef_scalar`` negated, every
        # other field preserved).
        return self + (-_to_expr(other))

    def __radd__(self, other):
        return _to_expr(other) + self

    def __rsub__(self, other):
        return _to_expr(other) - self

    def __neg__(self):
        return self * -1.0

    def __mul__(self, scalar):
        if isinstance(scalar, (int, float)):
            s = float(scalar)
            return Expr(
                [
                    _Term(
                        t.lazy.with_columns(coef=pl.col("coef") * s),
                        t.dims,
                        param_sources=t.param_sources,
                        var_source=t.var_source,
                        coef_scalar=t.coef_scalar * s,
                        where_frames=t.where_frames,
                        where_map_frames=t.where_map_frames,
                        baked_map_frames=t.baked_map_frames,
                        # D1: a constant scalar folds into the recipe's
                        # ``coef_scalar`` exactly as it folds into
                        # ``_Term.coef_scalar`` (the walk seeds
                        # ``coef = coef_scalar``), so the rebuilt chain stays
                        # byte-identical — forward the recipe.
                        sum_block_meta=(
                            replace(
                                t.sum_block_meta,
                                coef_scalar=t.sum_block_meta.coef_scalar * s,
                            )
                            if t.sum_block_meta is not None
                            else None
                        ),
                        shared_cols=_term_shares_cols(t),
                    )
                    for t in self.terms
                ]
            )
        if isinstance(scalar, Param):
            psrc_other = scalar._sources_for_propagation()
            new = []
            for t in self.terms:
                use_lazy, use_dims, out_map, out_baked = _bake_map_before_mul(t, scalar.dims)
                # ``use_lazy`` may not physically carry every entry of
                # ``use_dims`` when extras are still deferred — compute
                # ``shared`` and the final ``.select`` against the
                # physical column set so we never touch a missing column.
                lazy_cols = set(use_lazy.collect_schema().names())
                shared = [d for d in use_dims if d in scalar.dims and d in lazy_cols]
                new_dims = tuple(dict.fromkeys(tuple(use_dims) + scalar.dims))
                if shared:
                    factor_lf = scalar.lazy
                    if _composite_prune_applies(scalar, shared):
                        sources = _composite_key_sources(t, use_lazy, shared)
                        factor_lf = _prune_composite_lazy(scalar._op, sources, shared)
                    left_lf, right_lf = _align_enum_join_keys(use_lazy, factor_lf, shared)
                    j = left_lf.join(right_lf, on=shared, how="inner")
                else:
                    j = use_lazy.join(scalar.lazy, how="cross")
                joined_cols = set(j.collect_schema().names())
                select_cols = [d for d in new_dims if d in joined_cols]
                j = j.with_columns(coef=pl.col("coef") * pl.col("value")).select(
                    *select_cols, "col_id", "coef"
                )
                merged = _merge_param_sources(t.param_sources, psrc_other, flip_other=False)
                # D1: forward the block-COO reconstruction recipe through
                # the post-Sum Param multiply when ``scalar`` rides existing
                # kept rows (SAFE); else DECLINE (drop the recipe + emit the
                # loud marker).
                fwd_meta = (
                    _forward_sum_block_meta_param_mul(t.sum_block_meta, scalar, flip=False)
                    if t.sum_block_meta is not None
                    else None
                )
                new.append(
                    _Term(
                        j,
                        new_dims,
                        param_sources=merged,
                        var_source=t.var_source,
                        coef_scalar=t.coef_scalar * scalar._value_scalar,
                        where_frames=t.where_frames,
                        where_map_frames=out_map,
                        baked_map_frames=out_baked,
                        sum_block_meta=fwd_meta,
                        shared_cols=_term_shares_cols(t),
                    )
                )
            return Expr(new)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return self * (1.0 / float(other))
        if isinstance(other, Param):
            psrc_other = other._sources_for_propagation()
            new = []
            for t in self.terms:
                use_lazy, use_dims, out_map, out_baked = _bake_map_before_mul(t, other.dims)
                lazy_cols = set(use_lazy.collect_schema().names())
                shared = [d for d in use_dims if d in other.dims and d in lazy_cols]
                new_dims = tuple(dict.fromkeys(tuple(use_dims) + other.dims))
                if shared:
                    # Never pruned (see ``_param_tree``): the quotient's
                    # bits depend on the divisor column's length.
                    left_lf, right_lf = _align_enum_join_keys(use_lazy, other.lazy, shared)
                    j = left_lf.join(right_lf, on=shared, how="inner")
                else:
                    j = use_lazy.join(other.lazy, how="cross")
                joined_cols = set(j.collect_schema().names())
                select_cols = [d for d in new_dims if d in joined_cols]
                j = j.with_columns(coef=pl.col("coef") / pl.col("value")).select(
                    *select_cols, "col_id", "coef"
                )
                merged = _merge_param_sources(t.param_sources, psrc_other, flip_other=True)
                # D1: forward the block-COO recipe through the post-Sum
                # Param divide (direction flipped) when SAFE; else DECLINE.
                fwd_meta = (
                    _forward_sum_block_meta_param_mul(t.sum_block_meta, other, flip=True)
                    if t.sum_block_meta is not None
                    else None
                )
                new.append(
                    _Term(
                        j,
                        new_dims,
                        param_sources=merged,
                        var_source=t.var_source,
                        coef_scalar=t.coef_scalar / other._value_scalar,
                        where_frames=t.where_frames,
                        where_map_frames=out_map,
                        baked_map_frames=out_baked,
                        sum_block_meta=fwd_meta,
                        shared_cols=_term_shares_cols(t),
                    )
                )
            return Expr(new)
        return NotImplemented


class _CstrProto:
    __slots__ = ("expr", "sense", "rhs")

    def __init__(self, expr: Expr, sense: str, rhs):
        self.expr = expr
        self.sense = sense
        self.rhs = rhs


class CstrRecord:
    """Read-only metadata for a registered constraint family.

    Returned by :meth:`Problem.cstrs_named` for emission-introspection
    tests.  ``proto`` carries the LHS ``Expr``, ``sense`` and ``rhs``
    structures; most callers only need ``over`` (whose ``height`` is the
    row count) and ``name``."""

    __slots__ = ("name", "over", "proto")

    def __init__(self, name: str, over, proto: _CstrProto):
        self.name = name
        self.over = over
        self.proto = proto

    def __repr__(self) -> str:
        n = "scalar" if self.over is None else self.over.height
        return f"CstrRecord(name={self.name!r}, rows={n})"


class _CanonicalMatrix:
    """Canonical CSC LP storage (Stage B1).

    Built once by :meth:`Problem.canonicalise`; consumers (currently only
    :meth:`Problem.write_mps`, more under B2/B3) walk the arrays
    read-only.  ``val`` / ``col_obj`` / ``row_lb`` / ``row_ub`` carry
    the POST-Layer-2 scaled coefficients — the side vectors have
    already been baked in.  Row indices are 0-based over CONSTRAINT
    rows only (no objective row); column indices are 0-based over the
    full ``Problem._next_col`` range.
    """

    __slots__ = (
        "n_rows",
        "n_cols",
        "nnz",
        "col_ptr",
        "row_idx",
        "val",
        "row_lb",
        "row_ub",
        "sense_char",
        "col_obj",
        "col_lb",
        "col_ub",
        "col_int",
        "col_names",
        "row_names",
    )

    def __init__(
        self,
        *,
        n_rows: int,
        n_cols: int,
        nnz: int,
        col_ptr: np.ndarray,
        row_idx: np.ndarray,
        val: np.ndarray,
        row_lb: np.ndarray,
        row_ub: np.ndarray,
        sense_char: np.ndarray,
        col_obj: np.ndarray,
        col_lb: np.ndarray,
        col_ub: np.ndarray,
        col_int: np.ndarray,
        col_names: list[str],
        row_names: list[str],
    ):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.nnz = nnz
        self.col_ptr = col_ptr
        self.row_idx = row_idx
        self.val = val
        self.row_lb = row_lb
        self.row_ub = row_ub
        self.sense_char = sense_char
        self.col_obj = col_obj
        self.col_lb = col_lb
        self.col_ub = col_ub
        self.col_int = col_int
        self.col_names = col_names
        self.row_names = row_names


class _LaggedSource:
    """A named Param inside a :func:`Lag`, as an entry of ``_Term.param_sources``.

    After the Lag a row of the term has the step ``t``, but the Param's value came from the step ``lag_col``
    of the lag frame.  :meth:`keys_of` goes back through the Lags to the labels the value was taken at, for
    ``WarmProblem``'s tracking.  Such a term has no ``var_source``, so no builder reads this entry."""

    __slots__ = ("param", "steps")

    def __init__(self, param: Param, steps: tuple[tuple, ...]):
        self.param = param
        # One (lag frame, time dim, lag column, other join columns) per Lag, the first written first.
        self.steps = steps

    @property
    def name(self) -> str | None:
        return self.param.name

    @property
    def dims(self) -> tuple[str, ...]:
        return self.param.dims

    @property
    def frame(self) -> pl.DataFrame:
        return self.param.frame

    @classmethod
    def after_lag(cls, source, step: tuple):
        """``source`` after one more Lag; unchanged when the Lag does not move its labels, or when nothing
        can track it (no name)."""
        if isinstance(source, cls):
            return cls(source.param, (*source.steps, step))
        if source.name is None or step[1] not in source.dims:
            return source
        return cls(source, (step,))

    def after_sum(self, over: set[str]) -> _LaggedSource:
        """After a Sum the term's rows no longer tell the labels of ``over``."""
        return _LaggedSource(
            self.param,
            tuple(
                (lf, None if dim in over else dim, col, [c for c in carry if c not in over])
                for lf, dim, col, carry in self.steps
            ),
        )

    def keys_of(self, rows: pl.DataFrame) -> pl.DataFrame | None:
        """The Param's labels for each of the term's ``rows``, or ``None`` when a row does not tell them:
        a step that looks at several steps, or a label that a Sum took away."""
        labels = rows.drop("_rid", "col_id", "coef", strict=False).with_row_index("__row")
        for lag_lf, time_dim, lag_col, carry in reversed(self.steps):
            if time_dim is None:
                return None
            on = [*carry, time_dim]
            look = lag_lf.select(*on, pl.col(lag_col).alias("__source")).unique()
            wanted, look = _align_enum_join_keys(labels.lazy(), look, on)
            look = collect_in_join_order(look.join(wanted.select(on).unique(), on=on, how="semi"))
            if look.select(on).n_unique() < look.height:
                return None
            labels = (
                _aligned_join(labels, look, on=on, how="left")
                .drop(time_dim)
                .rename({"__source": time_dim})
            )
        keys = labels.sort("__row").select(*self.dims)
        return keys.cast(dict(self.frame.select(*self.dims).schema), strict=False)


class _SummedSource:
    """A named Param one of whose dims a :func:`Sum` took away, as an entry of ``_Term.param_sources``.

    A coefficient of the term adds up values of several labels, so ``WarmProblem.update_param`` cannot
    place new values by label.  The entry stays so that it can say so, instead of doing nothing.  It lets go
    of the Param after a warm build (:meth:`release`)."""

    __slots__ = ("name", "param_dims", "frame_of")
    # It asks no label of the term's rows.
    dims: tuple[str, ...] = ()

    def __init__(self, param: Param):
        self.name = param.name
        self.param_dims = param.dims
        self.frame_of: Param | None = param

    def release(self) -> None:
        """Keep only the name: the Param can be large, and the build was the last to read its values."""
        self.frame_of = None

    @property
    def frame(self) -> pl.DataFrame | None:
        return None if self.frame_of is None else self.frame_of.frame


def _sources_after_sum(sources: list | None, over: set[str]) -> list | None:
    """``_Term.param_sources`` after a Sum over ``over``.  A Param without a name is dropped with its dims:
    nothing can track it."""
    out = []
    for p, s in sources or ():
        if over.isdisjoint(p.dims):
            out.append((p.after_sum(over) if isinstance(p, _LaggedSource) else p, s))
        elif p.name is not None:
            out.append((_SummedSource(p.param if isinstance(p, _LaggedSource) else p), s))
    return out or None


def _split_terms(terms: dict, side: str) -> tuple[Expr | None, Param | float]:
    """Sort {label: term} into (variable Expr, constant Param-or-float).
    Variable terms are summed into a single Expr; constant terms are
    summed into a single Param (or scalar if no Params)."""
    var_acc: Expr | None = None
    const_acc: Param | float = 0.0
    for label, t in terms.items():
        if isinstance(t, (Var, Expr)):
            e = t.to_expr() if isinstance(t, Var) else t
            var_acc = e if var_acc is None else var_acc + e
        elif isinstance(t, Param):
            const_acc = (
                t if isinstance(const_acc, (int, float)) and const_acc == 0 else const_acc + t
            )
        elif isinstance(t, (int, float)):
            const_acc = (
                const_acc + float(t)
                if isinstance(const_acc, (int, float))
                else const_acc + float(t)
            )
        else:
            raise TypeError(f"{side}_terms[{label!r}]: unsupported term type {type(t).__name__}")
    return var_acc, const_acc


def _sub_const(a, b):
    """Compute a − b where each is Param-or-scalar."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) - float(b)
    if isinstance(b, (int, float)) and b == 0.0:
        return a
    if isinstance(a, (int, float)) and a == 0.0:
        return -b
    return a - b


# ---------------------------------------------------------------------------
# Sum / Where


def Lag(var, lag_frame: pl.DataFrame, time_dim: str, lag_col: str) -> Expr:
    """Return an Expr that, for each (carry_dims, ``time_dim``) in
    ``lag_frame``, references ``var`` at (carry_dims, ``lag_col``).

    Used for shifting variables in time, e.g. for storage state-change:

        v_state[n, d, t]  -  v_state[n, d, t_prev]

      = v_state - Lag(v_state, dtttdt, "t", "t_prev_within_timeset")

    ``lag_frame`` carries the (d, t, t_prev) lookup; ``carry_dims`` are
    the columns shared between ``var`` and ``lag_frame`` other than the
    time dim itself (typically ``d``).
    """
    if isinstance(var, Var):
        var = var.to_expr()
    # accept either eager or lazy lag_frame; need column names up-front
    if isinstance(lag_frame, pl.LazyFrame):
        lag_lf = lag_frame
        lag_cols = lag_lf.collect_schema().names()
    else:
        lag_lf = lag_frame.lazy()
        lag_cols = lag_frame.columns
    new_terms: list[_Term] = []
    for t in var.terms:
        # We need to know if time_dim is among the term's columns.  The
        # term's lazy schema mirrors its dims + (col_id, coef), so
        # checking t.dims is enough.
        if time_dim not in t.dims:
            new_terms.append(t)
            continue
        # Bake any deferred Where filters before the rename — Lag
        # changes row identity (time-shift) so the filter must be
        # applied first.  Both pure-filter and map-effect frames bake
        # here; the map-effect bake extends the term's dims with extras.
        t_lazy, term_dims = _apply_deferred_wheres(
            t.lazy, t.dims, t.where_frames, t.where_map_frames
        )
        carry = [c for c in lag_cols if c in term_dims and c != time_dim and c != lag_col]
        lagged = t_lazy.rename({time_dim: "_lag_src"})
        # Align Enum dtypes on the carry columns (symmetric keys) and on
        # the asymmetric (lag_col, _lag_src) pair.  The asymmetric pair
        # is handled by temporarily renaming so we can reuse the
        # subset-aware helper, then rename back.
        lag_lf_a, lagged_a = _align_enum_join_keys(lag_lf, lagged, carry)
        lag_keyed = lag_lf_a.rename({lag_col: "__lag_join_key"})
        lagged_keyed = lagged_a.rename({"_lag_src": "__lag_join_key"})
        lag_keyed, lagged_keyed = _align_enum_join_keys(lag_keyed, lagged_keyed, ["__lag_join_key"])
        lag_lf_a = lag_keyed.rename({"__lag_join_key": lag_col})
        lagged_a = lagged_keyed.rename({"__lag_join_key": "_lag_src"})
        j = lag_lf_a.join(
            lagged_a, left_on=carry + [lag_col], right_on=carry + ["_lag_src"], how="inner"
        )
        new_terms.append(
            _Term(
                j.select(*[d for d in term_dims if d != time_dim], time_dim, "col_id", "coef"),
                term_dims,
                param_sources=None
                if t.param_sources is None
                else [
                    (_LaggedSource.after_lag(p, (lag_lf, time_dim, lag_col, carry)), s)
                    for p, s in t.param_sources
                ],
                shared_cols=_term_shares_cols(t),
            )
        )
    return Expr(new_terms)


def Where(expr, frame: pl.DataFrame) -> Expr:
    """Inner-join an Expr against ``frame``.  Two effects in one op:

    * Filter — rows of the term whose shared-column values don't
      appear in ``frame`` are dropped (e.g. ``Where(v_flow, wind_only)``
      keeps only the wind rows).
    * Map — any columns of ``frame`` that the term doesn't already
      carry become *new open dims* of the resulting term (e.g.
      ``Where(v_flow, flow_to_n)`` where ``flow_to_n`` has columns
      ``(p, source, sink, n)`` adds ``n`` so the term can be bound
      to a constraint indexed by ``(n, t)``).

    The pure-filter case (no extras) does *not* bake the join into
    ``t.lazy`` — it records ``frame`` into ``_Term.where_frames`` so
    the LHS prune-down (``_build_lhs_pruned_plan``) can apply it at the
    leaf-rebuild step (where the row count is bounded by the smaller of
    ``Var.frame`` and the row_index key set).  ``var_source`` / Param
    chain / ``coef_scalar`` are preserved.

    The map-effect case (extras non-empty) ALSO defers: ``frame`` is
    recorded into ``_Term.where_map_frames`` as ``(frame_lf,
    frozenset(extras))``, the term's dims are extended with the extras,
    and ``var_source`` / Param chain / ``coef_scalar`` / ``where_frames``
    are preserved.  The deferred inner-join (which produces the extras
    dim columns) is baked at leaf-rebuild time (or at Sum / Lag /
    consumer fallback) via :func:`_apply_where_map_frames`.  Param
    multiplies AFTER the map-effect Where bake first iff their dims
    overlap any pending extras (correctness); otherwise the deferral
    propagates through.

    A baked frame stays in the term's recipe (``baked_map_frames``).

    Set ``POLAR_HIGH_DISABLE_WHERE_PUSHDOWN=1`` for an eager join with
    cleared metadata in BOTH branches.
    """
    if isinstance(expr, Var):
        expr = expr.to_expr()
    if isinstance(frame, pl.LazyFrame):
        frame_lf = frame
        frame_cols = frame_lf.collect_schema().names()
    else:
        frame_lf = frame.lazy()
        frame_cols = frame.columns
    disabled = _where_pushdown_disabled()
    new: list[_Term] = []
    for t in expr.terms:
        # Term schema = dims + (col_id, coef).  Only dims overlap with
        # ``frame``'s join keys (col_id is internal).
        term_cols = set(t.dims) | {"col_id", "coef"}
        shared = [c for c in frame_cols if c in term_cols]
        extra = tuple(c for c in frame_cols if c not in term_cols)
        if disabled:
            # Safety fallback: join at once and clear all leaf-rebuild
            # metadata, with the rows of the deferred path: a pure filter is
            # a semi-join (:func:`_apply_where_frames`), a frame that adds
            # dims an inner join, or a cross join without a common column
            # (:func:`_apply_where_map_frames`).
            f = t.lazy
            if not extra:
                f = _apply_where_frames(f, t.dims, (frame_lf,))
            elif shared:
                f, frame_lf_a = _align_enum_join_keys(f, frame_lf, shared)
                f = f.join(frame_lf_a, on=shared, how="inner")
            else:
                f = f.join(frame_lf, how="cross")
            new.append(
                _Term(
                    f,
                    t.dims + extra,
                    param_sources=t.param_sources,
                    shared_cols=_term_shares_cols(t),
                )
            )
            continue
        if extra:
            # Map effect — the frame introduces new open dims (extras).
            # DEFER (pushdown enabled): record ``(frame_lf,
            # frozenset(extras))`` into ``where_map_frames``, extend the
            # term's dims with the extras, and PRESERVE
            # ``var_source`` / ``param_sources`` / ``coef_scalar`` /
            # ``where_frames`` so the LHS prune-down (and, later,
            # block-COO) can still reach the leaves.  The dim-extending
            # inner-join is baked at leaf-rebuild / Sum / Lag / fallback
            # via :func:`_apply_where_map_frames`.  Param multiplies bake
            # first iff their dims overlap any pending extras (see
            # :func:`_bake_map_before_mul`).
            prev_map = t.where_map_frames or ()
            # D1: forward the block-COO recipe through a post-Sum map-effect
            # Where (the nodeBalance ``n``-introduction is supported).
            # Record the same ``(frame_lf, frozenset(extras))`` the
            # classifier consumes and grow ``keep`` by the extras so the
            # rebuilt open-dim set still partitions into keep ∪ reduce_dims.
            fwd_meta = None
            if t.sum_block_meta is not None:
                m = t.sum_block_meta
                fwd_meta = replace(
                    m,
                    where_map_frames=(m.where_map_frames or ()) + ((frame_lf, frozenset(extra)),),
                    keep=tuple(m.keep) + tuple(d for d in extra if d not in m.keep),
                )
            new.append(
                _Term(
                    t.lazy,
                    t.dims + extra,
                    param_sources=t.param_sources,
                    var_source=t.var_source,
                    coef_scalar=t.coef_scalar,
                    where_frames=t.where_frames,
                    where_map_frames=prev_map + ((frame_lf, frozenset(extra)),),
                    baked_map_frames=t.baked_map_frames,
                    sum_block_meta=fwd_meta,
                    shared_cols=_term_shares_cols(t),
                )
            )
            continue
        # Pure-filter — defer.  When ``shared`` is empty the filter is a
        # no-op for this term's row set (no shared keys to constrain
        # on); pass the term through unchanged.  Otherwise record the
        # frame into ``where_frames`` so prune-down / fallback can apply
        # it leaf-level.
        if not shared:
            # D1: no-op filter for this term's row set — forward the recipe
            # verbatim (the term itself is passed through unchanged).
            new.append(
                _Term(
                    t.lazy,
                    t.dims,
                    param_sources=t.param_sources,
                    var_source=t.var_source,
                    coef_scalar=t.coef_scalar,
                    where_frames=t.where_frames,
                    where_map_frames=t.where_map_frames,
                    baked_map_frames=t.baked_map_frames,
                    sum_block_meta=t.sum_block_meta,
                    shared_cols=_term_shares_cols(t),
                )
            )
            continue
        prev = t.where_frames or ()
        # D1: forward the block-COO recipe through a post-Sum pure-filter
        # Where, recording the filter into the recipe's ``where_frames`` so
        # the in-block rebuild applies it leaf-level (no dim change).
        fwd_meta = None
        if t.sum_block_meta is not None:
            m = t.sum_block_meta
            fwd_meta = replace(m, where_frames=(m.where_frames or ()) + (frame_lf,))
        new.append(
            _Term(
                t.lazy,
                t.dims,
                param_sources=t.param_sources,
                var_source=t.var_source,
                coef_scalar=t.coef_scalar,
                where_frames=prev + (frame_lf,),
                where_map_frames=t.where_map_frames,
                baked_map_frames=t.baked_map_frames,
                sum_block_meta=fwd_meta,
                shared_cols=_term_shares_cols(t),
            )
        )
    return Expr(new)


def Sum(expr, over: tuple[str, ...] | str | None = None, where: pl.DataFrame | None = None) -> Expr:
    """Aggregate an Expr.  ``over`` lists the dims to sum out; the
    remaining dims become the term's open dims.  ``where`` is an index
    frame that pre-filters the term frames (inner join on shared
    columns) before the group-by-sum.

    ``Sum(expr)`` with ``over=None`` collapses every open dim — useful
    for a scalar (objective term, single-row constraint).

    Any deferred :func:`Where` filters recorded on each term
    (``t.where_frames``) are baked into ``t.lazy`` *before* the
    aggregation — Sum collapses dims so the filter could not be
    applied at the leaf level downstream.  The result clears
    ``var_source`` / ``where_frames`` (today's behaviour); the
    per-term ``where`` kwarg is applied on top, unchanged.
    """
    if isinstance(expr, Var):
        expr = expr.to_expr()
    if over is None:
        # collapse every open dim that appears in any term
        all_dims = []
        for t in expr.terms:
            for d in t.dims:
                if d not in all_dims:
                    all_dims.append(d)
        over = tuple(all_dims)
    elif isinstance(over, str):
        over = (over,)
    else:
        over = tuple(over)

    where_lf = None
    where_cols: list[str] = []
    if where is not None:
        if isinstance(where, pl.LazyFrame):
            where_lf = where
            where_cols = where_lf.collect_schema().names()
        else:
            where_lf = where.lazy()
            where_cols = where.columns

    new_terms: list[_Term] = []
    for t in expr.terms:
        # Bake any deferred Where filters before the per-term ``where``
        # kwarg join — Sum collapses dims, so the filter has to land
        # at the leaf level.  Pure-filter frames first (semi-join), then
        # map-effect frames (inner-join, dim-extending) — the latter
        # produces the extras columns that ``term_dims`` claims.
        f, term_dims = _apply_deferred_wheres(t.lazy, t.dims, t.where_frames, t.where_map_frames)
        meta_where_frames = t.where_frames
        if where_lf is not None:
            shared = [c for c in where_cols if c in term_dims]
            if shared:
                where_sub = where_lf.select(shared).unique()
                # The block-COO recipe does not start from ``f``: it needs this filter too.
                meta_where_frames = (t.where_frames or ()) + (where_sub,)
                f, where_sub = _align_enum_join_keys(f, where_sub, shared)
                f = f.join(where_sub, on=shared, how="inner")
        keep = tuple(d for d in term_dims if d not in over)
        # Phase C-2 (INERT): capture the pre-Sum reconstruction recipe
        # BEFORE the survivor filter below mutates ``psrc``.  Set ONLY at
        # the point of a block-eligible reduction — ``var_source`` present,
        # a non-empty ``param_sources`` list, and a non-empty ``over``.
        # ``param_sources`` is captured FULL (NOT survivor-filtered) so
        # block-COO sees every factor, including Params whose dims are
        # summed out (e.g. ``p_unitsize`` over ``p``).  A nested / re-
        # reduced Sum (``t`` already carries a recipe) sets the new term's
        # to None so a stale recipe never propagates.  Nothing reads this
        # field yet, so the capture is behaviorally inert.
        block_meta: SumBlockMeta | None = None
        if (
            t.var_source is not None
            and isinstance(t.param_sources, list)
            and len(t.param_sources) > 0
            and over
            and t.sum_block_meta is None
        ):
            block_meta = SumBlockMeta(
                var_source=t.var_source,
                param_sources=tuple(t.param_sources),
                coef_scalar=t.coef_scalar,
                where_frames=meta_where_frames,
                where_map_frames=t.where_map_frames,
                reduce_dims=tuple(over),
                keep=keep,
            )
        # If the Sum collapses any of the source-Param's dim columns,
        # multiple cells (with different param values) get merged into
        # one — we can no longer recover the per-cell param contribution
        # from the aggregated coef.  Such a named Param stays as a
        # :class:`_SummedSource`.
        psrc = _sources_after_sum(t.param_sources, set(over)) if over else t.param_sources
        shares = _term_shares_cols(t)
        reduced = [d for d in term_dims if d not in keep]
        if not _sum_groups_are_single_rows(t, reduced):
            f = _sum_cells_in_fixed_order(f, list(keep), reduced)
        elif keep:
            f = (
                f.group_by(list(keep) + ["col_id"])
                .agg(pl.col("coef").sum())
                .select(*keep, "col_id", "coef")
            )
        else:
            f = f.group_by("col_id").agg(pl.col("coef").sum())
        # D1: collapse-all preserve.  When the resolved ``over`` is EMPTY
        # this Sum is a no-op relabel over an already-collapsed term (e.g.
        # ``set_objective``'s outer ``Sum(expr, over=None)`` over already-
        # scalar objective terms) — forward the incoming recipe verbatim
        # instead of dropping it.  A re-reducing outer Sum (non-empty
        # ``over``) over a meta-bearing term still drops the recipe: the
        # capture guard above blocks re-capture, and this forward clause is
        # gated on ``not over`` so it fires ONLY for the no-op collapse.
        out_meta = (
            block_meta if block_meta is not None else (t.sum_block_meta if not over else None)
        )
        new_terms.append(
            _Term(f, keep, param_sources=psrc, sum_block_meta=out_meta, shared_cols=shares)
        )
    return Expr(new_terms)


# ---------------------------------------------------------------------------
# Problem container


class Problem:
    """LP container.  Generic — no flextool-specific knowledge."""

    def __init__(self, dense_axes: tuple[str, ...] | None = None) -> None:
        """Construct an empty LP container.

        Pure polar-high is a generic LP kernel; scaling decisions are
        left to the caller.  See :mod:`polar_high.autoscale` for the
        opt-in autoscaler (Layer 1 detect + Layer 3 recommendation)
        that callers (e.g. FlexTool) use to drive
        ``user_bound_scale`` / ``user_objective_scale`` automatically.

        ``dense_axes`` — the explicit client contract for the block-COO
        LHS arm.  When the client (e.g. FlexTool) declares the dense
        trailing axes once here (e.g. ``Problem(dense_axes=("d", "t"))``),
        it makes a binding PROMISE about every frame it passes that
        contains those columns:

            the frame is globally lexicographically sorted by
            ``(other_dims_in_declared_order..., *dense_axes)`` — i.e. the
            declared dense axes are the trailing sort keys, in the given
            order, and the leading dims form a sorted prefix.

        This lets block-COO slice the dense suffix of each Var with NO
        re-sort (a re-sort would cost more than the multiply itself).
        polar-high VERIFIES this promise cheaply (a single-pass monotonic
        scan — see :func:`_verify_dense_sorted`) on every Var that the
        block-COO arm classifies + fires on, and RAISES a clear
        ``ValueError`` naming the Var if the client breaks it.  Frames
        that do not contain the dense axes (e.g. an investment Var
        ``("p", "d")`` when ``dense_axes=("d", "t")``) simply do not fire
        block-COO and are unaffected.  ``None`` (default) leaves the
        block-COO arm dormant — it only fires once dense axes are declared
        (here or via :meth:`declare_dense_axes`).
        """
        self._dense_axes: tuple[str, ...] | None = None
        self.declare_dense_axes(dense_axes)
        self._vars: dict[str, Var] = {}
        self._cstrs: list[tuple[str, _CstrProto, pl.DataFrame | None]] = []
        self._next_col = 0
        self._obj_terms: list[_Term] = []
        self._obj_sense = "min"
        self._obj_offset: float = 0.0
        # The objective given to ``set_objective`` / ``add_obj_constant`` is
        # this factor times the objective in user units (see
        # :meth:`set_objective_scale`).  Objective-valued solver options are
        # read in user units.
        self._obj_scale: float = 1.0
        # Generic small-coefficient cutoff.  When > 0.0, any constraint-
        # matrix coefficient OR row-bound (RHS) term whose absolute value
        # is strictly LESS THAN this threshold is floored to exactly
        # ``0.0`` at LP-assembly time, just before the coefficients are
        # handed to HiGHS.  Values exactly equal to the threshold are
        # kept; ``±inf`` row-bound sentinels are never affected
        # (``abs(inf) < thr`` is false).  Applied in BOTH build paths:
        # :meth:`_solve_streaming` (per-family ``addRows``) and
        # :meth:`_build_canonical_matrix` (the CSC ``val`` + ``row_lb`` /
        # ``row_ub`` arrays consumed by the non-streaming ``passModel``
        # path and by :class:`WarmProblem`).  polar-high knows nothing
        # about why a caller wants this; it is a pure numeric floor.
        # Default ``0.0`` ⇒ OFF — behaviour is byte-identical to code
        # that never sets it.  The floor REPLACES the value with 0.0; it
        # never drops a matrix entry, so matrix structure/determinism is
        # preserved.
        self.coef_zero_threshold: float = 0.0
        # Generic small-OBJECTIVE-coefficient cutoff (the matrix / RHS floor
        # above never touches the cost vector).  A column's summed objective
        # coefficient whose user-space |value| is strictly below
        #     max(obj_coef_zero_threshold,
        #         2**floor(log2(obj_coef_zero_rel_threshold * ref_max)))
        # is replaced by exactly 0.0, where ref_max is the largest user-space
        # |coefficient| of any objective term.  Judged before Layer-2 side
        # vectors and Layer-3 ``user_objective_scale`` (both power-of-two
        # conditioning transforms), and applied in every build path
        # (canonical matrix → write_mps / passModel / WarmProblem, streaming
        # solve), in the pre-solve range readout that drives Layer 3, and in
        # the WarmProblem cost updates (with the cutoff resolved at build).
        # Purpose: a float residue (e.g. 1e-17 from an algebraic cancellation)
        # must not stretch the cost range and drive the objective centring.
        # Both default 0.0 ⇒ OFF — byte-identical to earlier releases.
        self.obj_coef_zero_threshold: float = 0.0
        self.obj_coef_zero_rel_threshold: float = 0.0
        # The resolved objective cutoff of the last build (0.0 = none);
        # read by WarmProblem's cost updates.
        self._obj_zero_floor: float = 0.0
        # HiGHS option-name → value applied via setOptionValue at solve()
        # time.  Populated by ``set_solver_options`` (or by flextool's
        # ``build_flextool`` when ``FlexData.solver_options`` is set).
        # An explicit ``options`` kwarg on ``solve()`` overrides this.
        self._solver_options: dict | None = None
        # ``save_memory=True`` on :meth:`solve` flips this flag once
        # the Python-side LP source-of-truth has been dropped (see
        # :meth:`_release_python_lp_inputs`).  Subsequent ``solve()``
        # calls then raise — there is no LP left to re-emit.
        self._released: bool = False
        # Layer 2 side-vector scaling — see :mod:`flextool.engine_polars.
        # autoscale._layer2`.  When set (by ``apply_layer2``), the four
        # LP consumers (``write_mps``, ``_build_lp_arrays``,
        # ``_solve_streaming``, ``WarmProblem._initial_build``) multiply
        # each collected LHS / objective / RHS coefficient by these
        # power-of-two factors at emit time instead of mutating the
        # underlying lazy plans.  ``None`` = no scaling (default;
        # consumers behave identically to pre-Layer-2 code).
        #
        # ``_layer2_col_factor[col_id]``: applied to LHS and cost terms
        # (cost = ``col_factor[col_id]`` only — there is no objective
        # row in the row-factor array).  Column bounds are NOT scaled
        # here; ``apply_layer2`` mutates ``Var.lower`` / ``Var.upper``
        # in place for that.
        # ``_layer2_row_factor[row_id]``: applied to LHS and RHS;
        # ``row_id`` is the 0-based index over constraint rows in the
        # order constraints appear in ``self._cstrs`` (NOT including
        # the objective row, which has no row factor).
        # ``_layer2_locked``: when True, ``add_cstr`` raises — the side
        # vectors are sized for the constraints that existed at
        # ``apply_layer2`` time, so adding more rows would silently
        # leave them un-scaled.  Set by a later commit's
        # ``apply_layer2`` rewrite; this commit only adds the attr.
        self._layer2_col_factor: np.ndarray | None = None
        self._layer2_row_factor: np.ndarray | None = None
        self._layer2_locked: bool = False
        # Stage B1 — canonical CSC store.  Populated lazily by
        # :meth:`canonicalise`; consumed (currently) only by
        # :meth:`write_mps`.  ``_canonical_dirty`` flips to ``True`` on
        # ``add_var`` / ``add_cstr`` (and should be flipped by future
        # ``apply_layer2`` reruns) so the next ``canonicalise`` call
        # rebuilds.  Side vectors (``_layer2_col_factor`` /
        # ``_layer2_row_factor``) are baked into ``_matrix.val`` /
        # ``col_obj`` / ``row_lb`` / ``row_ub`` at build time per
        # orchestrator decision D8.
        self._matrix: _CanonicalMatrix | None = None
        self._canonical_dirty: bool = True
        # Warm-start / basis-injection intent recorded by
        # :meth:`set_named_basis`.  The solve-time hook (added separately;
        # streaming path, just before ``h.run()``) reads these to build a
        # HiGHS basis via :func:`polar_high._warm_basis.build_highs_basis`
        # and call ``h.setBasis``.  ``None`` (default) ⇒ cold start.
        self._warm_basis: NamedBasis | None = None
        self._warm_basis_policy: str | None = None
        # Partial primal-seed intent recorded by :meth:`seed_primal`
        # (Phase 3 Step 3a).  The solve-time hook (streaming path, just
        # before ``h.run()``, right after the basis block) reads these to
        # build a HiGHS partial solution and call ``h.setSolution``.
        # ``_primal_seed`` maps column *name* → value; ``_primal_seed_frame``
        # is ``"user"`` (converted to scaled space via
        # ``_layer2_col_factor``) or ``"scaled"`` (used as-is).  ``None``
        # (default) ⇒ no seed.  MUTUALLY EXCLUSIVE with ``_warm_basis``:
        # ``setSolution`` and ``setBasis`` clobber each other on the same
        # handle, so when a basis is pending the seed is skipped (basis
        # wins for an LP).
        self._primal_seed: dict[str, float] | None = None
        self._primal_seed_frame: str | None = None
        # Structural basis-fingerprint of the model written by the most
        # recent :meth:`write_mps`.  Always taken over the REAL column /
        # constraint-row names, also when the file carries generic
        # ``C``/``R`` names (``emit_names=False``), so a downstream
        # ``save_memory`` subprocess warm-start arm can key a basis-cache
        # file by the model's name-set, BEFORE ``release`` drops
        # ``_cstrs``.  ``None`` until the first ``write_mps``.
        self._last_mps_fingerprint: str | None = None

    def declare_dense_axes(self, axes: tuple[str, ...] | None) -> None:
        """Declare the dense trailing axes for block-COO (see __init__ contract).

        Equivalent to passing ``dense_axes=`` to the constructor; provided so
        callers that receive an already-constructed Problem (e.g. FlexTool's
        ``build_flextool`` step, which builds the Problem first and populates
        it afterwards) can declare them.  Pass ``None`` to clear.
        """
        if axes is None:
            self._dense_axes = None
            return
        if not isinstance(axes, (tuple, list)) or not all(isinstance(a, str) for a in axes):
            raise TypeError(
                f"declare_dense_axes expects a tuple/list of str (or None); got {axes!r}"
            )
        self._dense_axes = tuple(axes) if axes else None

    def set_solver_options(self, options: dict | None) -> None:
        """Store HiGHS options to be applied in ``solve()``.  Pass ``None``
        to clear.  Keys are HiGHS canonical option names (``presolve``,
        ``solver``, ``parallel``, ``time_limit`` etc); values must be
        already coerced to the type HiGHS expects (str/int/float/bool).
        Unknown keys are tolerated (a warning is emitted at solve time)."""
        self._solver_options = dict(options) if options else None

    def set_solver_option(self, name: str, value) -> None:
        """Set a single HiGHS option, leaving the rest untouched.

        Convenience for callers that want to add one knob without
        re-passing the whole dict (e.g. ``user_bound_scale`` set by
        the autoscaler).  Equivalent to a dict merge plus
        :meth:`set_solver_options`.
        """
        opts = dict(self._solver_options) if self._solver_options else {}
        opts[name] = value
        self._solver_options = opts

    def get_solver_option(self, name: str):
        """Return the caller-set value of ``name`` (or ``None`` if unset).

        Reads ``self._solver_options`` only — does NOT consult HiGHS
        (the option may not have been pushed to a live ``Highs``
        instance yet).  Returns ``None`` for unset options so callers
        can use ``if get_solver_option(...) is not None`` to test
        explicit setting.
        """
        if not self._solver_options:
            return None
        return self._solver_options.get(name)

    # -- variables -------------------------------------------------------

    def add_var(
        self,
        name: str,
        dims: tuple[str, ...] | str,
        index: pl.DataFrame,
        lower: float | Param = 0.0,
        upper: float | Param = float("inf"),
        integer: bool = False,
    ) -> Var:
        """Declare a variable family with one column per ``index`` row.

        ``lower`` / ``upper`` are either scalars (one bound for every
        column — the historical form, emitted byte-identically) or a
        :class:`Param` giving per-element bounds:

        * The Param's dims must be a SUBSET of ``dims`` (``ValueError``
          otherwise).  Its rows are aligned to the variable's index rows
          by joining on the Param's dims, so a lower-dim Param broadcasts
          over the remaining variable dims.
        * Variable elements with NO matching Param row get the default
          bound (``lower`` 0.0, ``upper`` +inf): a sparse bound Param only
          tightens the elements it has rows for.
        * ``null`` / ``NaN`` Param values likewise mean "default".
          ``+inf`` / ``-inf`` are allowed (e.g. ``lower=-inf`` frees an
          element).
        * Duplicate Param rows on its dims raise ``ValueError``.

        * Param rows matching no variable row are ignored (sparse
          tighten) — including rows whose key lies outside the variable's
          ``pl.Enum`` vocabulary.  Null keys never match, so such
          elements keep the default.  An ``Enum`` vs ``Utf8`` key dtype
          mismatch is aligned automatically; ``Enum`` keys with disjoint
          (non-nested) category sets raise ``ValueError``; other dtype
          mismatches (e.g. ``Utf8`` vs ``Int64``) raise polars' join
          error.
        * A ``+inf`` lower or ``-inf`` upper bound raises ``ValueError``
          (Param element or scalar alike).  An element with
          ``lower > upper`` is accepted here and makes the LP infeasible
          at solve time, exactly as a scalar ``lower > upper`` does.

        Scalars may be any ``numbers.Real`` (``int`` / ``float`` / numpy
        scalar ...) or a 0-d numeric numpy array; ``bool`` is rejected.

        Param bounds are resolved eagerly here into a per-column float64
        array stored on :attr:`Var.lower` / :attr:`Var.upper`; column
        order and ids are unaffected by the bound form.  The values are
        NOT tracked afterwards: the names of named bound Params are
        recorded on :attr:`Var.bound_param_names` and
        :meth:`WarmProblem.declare_mutable` / :meth:`WarmProblem.update_param`
        raise for them — change bounds on a built problem with
        :meth:`WarmProblem.set_col_bounds`.
        """
        if self._layer2_locked:
            raise RuntimeError(
                "Problem.add_var called after apply_layer2 — adding "
                "variables after Layer 2 is not supported (would need "
                "to extend the col_factor side vector)."
            )
        if isinstance(dims, str):
            dims = (dims,)
        dims = tuple(dims)
        for d in dims:
            if d not in index.columns:
                raise ValueError(f"index frame {index.columns} missing dim {d!r}")
        if name in self._vars:
            raise ValueError(f"variable {name!r} already declared")

        n = index.height
        col_ids = np.arange(self._next_col, self._next_col + n, dtype=np.int64)
        if dims:
            frame = index.select(*dims).with_columns(col_id=pl.Series(col_ids))
        else:
            # Dimless family: ``index.select()`` is a 0x0 frame, and
            # polars >= 2.0 refuses to add a length-n column to a
            # zero-height frame — build the one-column frame directly.
            frame = pl.DataFrame({"col_id": pl.Series(col_ids)})
        # Resolve bounds BEFORE committing the column ids so a rejected
        # bound leaves the Problem untouched.
        lower_arg, upper_arg = lower, upper
        lower = _resolve_var_bound(
            lower, which="lower", default=0.0, var_name=name, var_dims=dims, var_frame=frame
        )
        upper = _resolve_var_bound(
            upper,
            which="upper",
            default=float("inf"),
            var_name=name,
            var_dims=dims,
            var_frame=frame,
        )
        bound_param_names = tuple(
            dict.fromkeys(b.name for b in (lower_arg, upper_arg) if isinstance(b, Param) and b.name)
        )
        self._next_col += n
        v = Var(name, dims, frame, lower, upper, integer)
        v.bound_param_names = bound_param_names
        self._vars[name] = v
        self._canonical_dirty = True
        return v

    # -- constraints -----------------------------------------------------

    def add_cstr(
        self,
        name: str,
        *,
        over: pl.DataFrame | None = None,
        sense: str,
        lhs_terms: dict[str, Var | Expr | Param | int | float],
        rhs_terms: dict[str, Var | Expr | Param | int | float] | None = None,
    ) -> None:
        """Add a constraint of the form  ``Σ lhs_terms  sense  Σ rhs_terms``.

        Each term entry is either:
          * a ``Var`` or ``Expr``   — variable contribution, or
          * a ``Param``, ``int`` or ``float`` — constant contribution.

        The engine sorts variables and constants out per side, builds
        ``(lhs_var − rhs_var) sense (rhs_const − lhs_const)``, and adds
        the row to highspy at solve time.  Labels (the dict keys) are
        used in row names and diagnostics.
        """
        if self._layer2_locked:
            raise RuntimeError(
                "Problem.add_cstr called after apply_layer2 — adding "
                "constraints after Layer 2 is not supported (would need "
                "to extend the row_factor side vector)."
            )
        if rhs_terms is None:
            rhs_terms = {}
        if not isinstance(lhs_terms, dict) or not isinstance(rhs_terms, dict):
            raise TypeError("lhs_terms and rhs_terms must be dicts {label: term}")
        if sense not in ("<=", ">=", "=="):
            raise ValueError(f"sense must be '<=', '>=' or '=='; got {sense!r}")
        if name in {n for n, _, _ in self._cstrs}:
            raise ValueError(f"constraint {name!r} already declared")

        lhs_var, lhs_const = _split_terms(lhs_terms, "lhs")
        rhs_var, rhs_const = _split_terms(rhs_terms, "rhs")

        # combine into canonical (var_expr, sense, rhs_const) form
        var_expr = lhs_var if lhs_var is not None else Expr([])
        if rhs_var is not None:
            var_expr = var_expr - rhs_var

        # net constant on the RHS:  rhs_const − lhs_const
        const = _sub_const(rhs_const, lhs_const)

        proto = _CstrProto(var_expr, sense, const)
        self._cstrs.append((name, proto, over))
        self._canonical_dirty = True

    # -- introspection ---------------------------------------------------

    def cstr_names(self) -> list[str]:
        """All constraint family names currently registered, in declaration
        order.  Useful for emission audits and debugging."""
        return [n for n, _, _ in self._cstrs]

    def cstrs_named(self, name: str) -> list[CstrRecord]:
        """Return constraint metadata records matching ``name``.

        An exact-name match returns the single record; otherwise a prefix
        match returns every record whose name starts with ``name + "_"``
        (so passing ``"minimum_uptime"`` returns both
        ``minimum_uptime_linear`` and ``minimum_uptime_integer``).

        Each :class:`CstrRecord` carries:
          * ``name``: full registered name of the constraint family;
          * ``over``: the polars DataFrame of axis tuples (``len(over)``
            is the row count);
          * ``proto``: the underlying ``_CstrProto`` (``expr``, ``sense``,
            ``rhs``) for advanced introspection.
        """
        # Exact match first.
        for n, proto, over in self._cstrs:
            if n == name:
                return [CstrRecord(name=n, over=over, proto=proto)]
        prefix = name + "_"
        return [
            CstrRecord(name=n, over=over, proto=proto)
            for n, proto, over in self._cstrs
            if n.startswith(prefix)
        ]

    def set_named_basis(self, nb: NamedBasis, *, policy: str = "exact") -> None:
        """Record a warm-start basis to inject at the next ``solve`` (spec §4.1).

        This is the in-process (non-``save_memory``) primitive: it only
        RECORDS INTENT — it stores the carrier on ``self._warm_basis`` and
        the policy on ``self._warm_basis_policy``.  It does NOT build or
        inject anything.  The solve-time hook (streaming path, just before
        ``h.run()``) constructs the sized HiGHS basis via
        :func:`polar_high._warm_basis.build_highs_basis` and calls
        ``h.setBasis``.

        ``policy="exact"`` transfers 1:1 by name and requires the carrier's
        fingerprint to match this model's; a mismatch under ``"exact"`` is
        expected to be caught by the hook, which then falls back safely to
        a cold solve.  ``policy="alien"`` maps shared names and lets HiGHS
        repair the remainder.
        """
        if policy not in ("exact", "alien"):
            raise ValueError(f"policy must be 'exact' or 'alien', got {policy!r}")
        self._warm_basis = nb
        self._warm_basis_policy = policy

    def basis_name_fingerprint(self) -> str | None:
        """Structural fingerprint of THIS model's LP name-set (spec §4.5).

        A cheap, side-effect-free accessor the orchestrator uses as the
        cache key for a captured :class:`NamedBasis`: it is the
        :func:`polar_high._warm_basis.basis_fingerprint` of this model's
        rendered column + constraint-row names, so a basis captured off one
        build and re-injected into an identically-shaped build key on the
        same string.  It mirrors what :meth:`write_mps` stashes as
        ``_last_mps_fingerprint`` (same ``basis_fingerprint(col_names,
        m.row_names)`` inputs) but is callable without writing an MPS.

        Uses the canonical matrix's names (``m = self.canonicalise()``);
        ``canonicalise`` is memoized, and LP names are Layer-2-invariant, so
        the value is valid pre- or post-scaling and stable across repeated
        calls.  Returns ``None`` when the problem has been released or has no
        columns (no meaningful key).
        """
        if getattr(self, "_released", False) or self._next_col == 0:
            return None
        m = self.canonicalise()
        return basis_fingerprint(m.col_names, m.row_names)

    def seed_primal(
        self,
        values: dict[str, float],
        *,
        frame: Literal["user", "scaled"],
        missing: str = "skip",
    ) -> None:
        """Record a partial primal seed to inject at the next ``solve``.

        Phase 3 Step 3a primitive.  Like :meth:`set_named_basis` this only
        RECORDS INTENT — it stores the seed on ``self._primal_seed`` and the
        frame on ``self._primal_seed_frame``.  It does NOT build or inject
        anything: the solve-time hook (streaming path, just before
        ``h.run()``, immediately after the basis block) resolves each name to
        a column index, converts + sanitises the value, and calls
        ``h.setSolution``.

        ``values`` maps column *name* (rendered exactly as
        ``Solution.col_names`` — ``"name[d0,d1,...]"`` for indexed vars, the
        bare ``name`` for scalars) to a numeric value.  A **partial** seed is
        legal and expected: names present in the model are seeded, names
        absent are silently skipped (the subset behaviour, ``missing="skip"``).

        ``frame`` is REQUIRED and has NO default (a silent default frame is a
        corruption vector).  (The :class:`WarmProblem` ``update_rhs`` /
        ``update_obj_coef`` methods do default to ``frame="user"``: that is
        backward compatible when no Layer-2 side vectors are set, and under
        Layer 2 it is the deliberate fix — the values mean what they mean at
        build.)  ``frame="scaled"`` uses each value as-is in the
        solver's post-Layer-2 scaled space.  ``frame="user"`` converts with
        the model's own Layer-2 side-vector
        (``x_scaled = x_user / _layer2_col_factor[col_id]``; identity when
        Layer 2 was not applied), so callers can seed in natural units.

        Feasibility-safety: a primal seed is only a *starting point* for the
        solver — it never binds the optimum.  A non-optimal (or even
        infeasible-looking) seed cannot change the objective HiGHS returns,
        with presolve on or off.

        MUTUALLY EXCLUSIVE with a warm basis.  ``setSolution`` and
        ``setBasis`` clobber each other on the same handle (last writer wins;
        ``setSolution`` invalidates a previously-set basis).  For an LP a
        basis dominates a partial seed, so the hook enforces the rule "if a
        basis is set, it wins": when ``self._warm_basis`` is also set the seed
        is skipped.

        In-process (streaming) ONLY — there is no subprocess / MPS channel
        for a primal seed; a ``save_memory`` solve ignores the seed.

        A seed over integer columns is a MIP-start.  (Noted for a future
        UC5; not implemented or specialised here — integer columns are seeded
        the same way and HiGHS treats them as a MIP-start.)
        """
        if frame not in ("user", "scaled"):
            raise ValueError(f"frame must be 'user' or 'scaled', got {frame!r}")
        if missing != "skip":
            raise ValueError(f"missing must be 'skip' (only value supported), got {missing!r}")
        self._primal_seed = dict(values)
        self._primal_seed_frame = frame

    def cstr_row_count(self, name: str) -> int:
        """Total LP-row count across all constraint families matching
        ``name`` (exact or prefix; see :meth:`cstrs_named`).  Returns 0
        when no families match — letting callers distinguish "absent"
        from "empty" without exception handling.  A scalar constraint
        (``over=None``) counts as one row."""
        total = 0
        for rec in self.cstrs_named(name):
            total += 1 if rec.over is None else int(rec.over.height)
        return total

    def cstr_index(self) -> list[tuple[str, pl.DataFrame | None]]:
        """``[(name, over)]`` of every constraint family, in LP row order.

        A family has ``over.height`` consecutive rows in the order of its
        ``over`` frame, or one row when ``over`` is ``None``; the first
        family starts at row 0.  The frames are references, not copies.

        Pass it as ``Solution(constraints=...)`` when building a
        :class:`Solution` from an out-of-process solve, so that
        :meth:`Solution.dual` works.  Call it BEFORE
        ``write_mps(release=True)``, which drops the families; on a
        released Problem it raises :class:`RuntimeError`.
        """
        if self._released:
            raise RuntimeError(
                "Problem.cstr_index: the constraint families of this Problem were released; "
                "call it before write_mps(release=True) / solve(save_memory=True)"
            )
        return [(name, over) for name, _proto, over in self._cstrs]

    # -- objective -------------------------------------------------------

    def set_objective(self, expr: Expr | Var, sense: str = "min") -> None:
        if isinstance(expr, Var):
            expr = expr.to_expr()
        scalar = Sum(expr, over=None)  # collapse every dim
        for t in scalar.terms:
            if t.dims:
                raise RuntimeError(f"objective term still has open dims {t.dims}")
        self._obj_terms = scalar.terms
        if sense not in ("min", "max"):
            raise ValueError(f"sense must be 'min' or 'max'; got {sense!r}")
        self._obj_sense = sense

    def _floor_objective(
        self,
        col_obj: np.ndarray,
        ref_max: float,
        col_factor: np.ndarray | None,
    ) -> np.ndarray:
        """Zero the summed objective coefficients below the objective cutoff.

        ``col_obj`` is the per-column cost vector as handed to the solver
        (Layer-2 column factors baked in when ``col_factor`` is set);
        ``ref_max`` is the largest user-space ``|coefficient|`` over the
        objective terms.  The cut is judged on the user-space magnitude
        ``|col_obj| / col_factor`` (scale-invariant, as the matrix floor) and
        the resolved cutoff is remembered on ``self._obj_zero_floor`` for
        :class:`WarmProblem`'s cost updates.  Both thresholds ``0.0`` ⇒ the
        input is returned unchanged.
        """
        floor = _objective_zero_floor(
            float(self.obj_coef_zero_threshold or 0.0),
            float(self.obj_coef_zero_rel_threshold or 0.0),
            ref_max,
        )
        self._obj_zero_floor = floor
        if floor <= 0.0:
            return col_obj
        uns = None if col_factor is None else 1.0 / np.abs(col_factor)
        return _floor_small_coefs(col_obj, floor, uns)

    def add_obj_constant(self, value: float) -> None:
        """Accumulate a constant into the objective offset.

        The constant is in the same units as the objective given to
        :meth:`set_objective` (scaled by :meth:`set_objective_scale` like
        the rest of the objective).  It shows up in ``Solution.obj`` even
        though no decision variable carries it.  polar-high keeps it out of
        HiGHS and adds it to the objective HiGHS reports, so HiGHS'
        ``user_objective_scale`` and its MIP gaps see only the variable part
        of the objective (a raw ``Solution.highs.getObjectiveValue()``
        excludes it).  Used for pure-Param objective terms like an existing
        entity's fixed cost."""
        self._obj_offset += float(value)

    def set_objective_scale(self, factor: float) -> None:
        """Declare that the objective given to :meth:`set_objective` and
        :meth:`add_obj_constant` is ``factor`` times the objective in user
        units, the units the caller thinks in (e.g. ``1e-6`` for a cost in currency built as
        million currency).

        Objective-valued solver options (targets, bounds, cutoffs, absolute
        gaps; see :mod:`polar_high.objective_options`) are then read in user
        units: polar-high multiplies them by ``factor`` (and by
        HiGHS' ``2**user_objective_scale``) before they reach HiGHS, and
        :meth:`objective_transform` gives the same mapping for other
        solvers.  ``Solution.objective_in_user_units`` is ``Solution.obj /
        factor``.  ``factor`` must be finite and > 0; the default is 1.0.
        """
        f = float(factor)
        if not (math.isfinite(f) and f > 0.0):
            raise ValueError(f"set_objective_scale: factor must be finite and > 0; got {factor!r}")
        self._obj_scale = f

    @property
    def objective_scale(self) -> float:
        """The factor set by :meth:`set_objective_scale` (1.0 by default)."""
        return self._obj_scale

    def objective_transform(
        self,
        solver: str,
        io: str = "direct",
        options: dict | None = None,
    ):
        """The :class:`~polar_high.objective_options.ObjectiveTransform` that
        maps an objective value in user units to ``solver``'s value
        for this Problem.

        ``solver``: ``"highs"``, ``"gurobi"``, ``"cplex"``, ``"xpress"`` or
        ``"copt"``.  ``io``: ``"direct"`` (the solver gets the model through
        its API, e.g. in-process HiGHS or ``polar_high.solvers.solve``) or
        ``"mps"`` (the solver reads a file from :meth:`write_mps`, which
        does not carry the objective constant).  ``options``: the option
        dict the solver gets; for HiGHS its ``user_objective_scale = N``
        gives the factor ``2**N`` (``None`` reads the options stored with
        :meth:`set_solver_options`).  Every other solver has factor 1,
        whatever the options hold.
        """
        from .solvers._objective_options import ObjectiveTransform, solver_keeps_offset

        keeps = solver_keeps_offset(solver, io)
        factor = 1.0
        if solver == "highs":
            opts = options if options is not None else self._solver_options
            factor = _highs_objective_factor(opts)
        offset = float(self._obj_offset)
        return ObjectiveTransform(
            objective_scale=self._obj_scale,
            solver_factor=factor,
            offset=offset,
            solver_offset=offset if keeps else 0.0,
            sense=self._obj_sense,
        )

    # -- release ---------------------------------------------------------

    def _release_python_lp_inputs(self) -> None:
        """Drop the Python-side LP source-of-truth.

        Called from :meth:`_solve_streaming` after all columns + rows
        have been emitted to HiGHS, when ``solve(save_memory=True)``
        was requested.  Why this exists: ``HiGHS.run()`` no longer needs
        any of the polars LazyFrames, numpy COO buffers, or rhs Param
        frames that polar-high accumulated while building the model —
        HiGHS owns its own copy.  Releasing the polar side here makes
        steady-state RSS during ``run()`` comparable to solvers that
        serialise the LP to disk and free their Python representation
        (the comparison this exists to make fair).

        What stays alive: ``self._vars`` and each :class:`Var.frame`
        (its ``col_id`` column maps HiGHS column indices back to user-
        space dim tuples, which :meth:`Solution.value` reads on demand).
        ~288 MB at N=3000 dense — acceptable; without it the Solution
        is unusable.

        What goes: every ``_Term.lazy`` plan (objective and constraint
        LHS), every ``_CstrProto.rhs`` reference (which may pin a Param
        frame), every ``_Term.sum_block_meta`` recipe (whose FULL,
        un-survivor-filtered ``param_sources`` pins the summed-out dense
        Params for the Problem's lifetime — see below), and the
        constraint-family list itself.  Sets :attr:`_released` so
        :meth:`solve` refuses to run again — the Problem is no longer
        re-emittable.

        Why ``sum_block_meta`` must go too: a ``Sum``-reduced term clears
        its own ``var_source`` and *survivor-filters* ``param_sources``
        (dropping the summed-out factors), but the captured
        :class:`SumBlockMeta` recipe snapshots the FULL pre-Sum chain —
        including those summed-out ``(d,t)`` Params (e.g. a profile ×
        availability product collapsed by a ``Sum``).  The matrix build
        is the recipe's last reader; once HiGHS owns the assembled LP the
        recipe is dead weight that would otherwise keep every snapshotted
        dense Param (and its eager source frame) alive past release,
        defeating the save_memory contract.  Nulling ``t.lazy`` /
        ``t.param_sources`` alone does NOT release them — the recipe is a
        separate, independent reference.
        """
        # Objective terms: drop lazy plans first so any Param objects
        # referenced via ``param_sources`` aren't extended past the
        # constraint walk below.  Also drop the SumBlockMeta recipe, whose
        # FULL param chain independently pins the summed-out dense Params.
        for t in self._obj_terms:
            t.lazy = None  # type: ignore[assignment]
            t.param_sources = None
            t.sum_block_meta = None
        self._obj_terms = []

        # Constraint families: clear each Expr's term list and drop the
        # rhs reference (which may be a Param holding a sizeable eager
        # frame).  Clearing the term list drops each term object whole,
        # so its ``sum_block_meta`` recipe (and the dense Params that
        # recipe pins) goes with it — no separate null needed here.  We
        # don't touch ``over`` — it's typically the row-index DataFrame,
        # already small compared to the LHS plans we just dropped, and
        # stripping it would complicate any future diagnostic that wants
        # to report which family came last.
        for _name, proto, _over in self._cstrs:
            proto.expr.terms = []
            proto.rhs = None
        self._cstrs = []

        # Stage B1 — drop the canonical store too.  It's the same data
        # in a different shape; carrying it past release would defeat
        # the save_memory contract.  The next ``canonicalise`` call
        # would have nothing to read from anyway (``_cstrs`` and
        # ``_obj_terms`` are empty).
        self._matrix = None
        self._canonical_dirty = True

        self._released = True

    # -- solve -----------------------------------------------------------

    def solve(
        self,
        *,
        options: dict | None = None,
        keep_solver: bool = False,
        streaming: bool = True,
        save_memory: bool = False,
        tmp_dir: str | os.PathLike | None = None,
        highs_names: str = "always",
        pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None] | None = None,
    ) -> Solution:
        """Solve the LP and return a :class:`Solution`.

        Parameters
        ----------
        options
            Per-call HiGHS options dict (overrides ``set_solver_options``).
            Objective-valued options (``objective_target``,
            ``objective_bound``, ``mip_abs_gap``) are read in user units and
            in the objective's sense and mapped to HiGHS' (see
            :meth:`set_objective_scale` and
            :mod:`polar_high.objective_options`); the dict is not changed.
        keep_solver
            When ``True``, the live HiGHS instance is kept on the returned
            :class:`Solution` so callers can inspect it post-solve (e.g.
            ``sol.highs.writeModel("model.mps")``).  Default ``False`` —
            the C-side LP storage is released as soon as primal/dual/
            objective have been extracted.
        streaming
            When ``True`` (default), columns are added once via ``addCols``
            and each constraint family is emitted to HiGHS via ``addRows``
            immediately after its COO triples are built; the family's local
            arrays then go out of scope before the next family is processed.
            This caps peak memory at one family's COO + the running HiGHS
            LP.  When ``False``, the entire model is assembled into a single
            :class:`highspy.HighsLp` and loaded via ``passModel`` —
            numerically identical results either way; ``False`` is mostly
            useful for benchmarking the legacy path.
        save_memory
            Single one-shot knob that trades wall time for peak RSS.  When
            ``True``, two things happen right before ``HiGHS.run()``:

            1. polar-high's polars/numpy LP source-of-truth (constraint
               family ``Expr.terms`` lists, ``_CstrProto.rhs`` Param
               frames, objective ``_Term.lazy`` plans, the caller-side
               ``col_names`` / ``row_names`` lists) is dropped.  Only the
               per-:class:`Var` ``col_id`` frames survive — they are
               needed by :meth:`Solution.value` to map column indices
               back to user-space dim tuples.
            2. The HiGHS instance is round-tripped through disk: the LP
               is written to a temp MPS file, the original ``Highs()`` is
               cleared and discarded, ``malloc_trim(0)`` is called (best
               effort, Linux only), a fresh ``Highs()`` is created, the
               same solver options are re-applied, and the MPS file is
               read back.  This resets the HiGHS allocator's high-water
               mark — the C++ side accumulates ~5 GB of slack from the
               incremental ``addRows`` loading path that ``readModel``
               avoids by sizing once up front.

            Cost: ~+90 s of MPS file I/O at N=3000 dense.  Benefit: peak
            RSS drops by ~5 GB on the same problem.  Intended for one-
            shot single-solve benchmarks where warm-start / re-solve
            isn't needed.  After the call returns, the :class:`Problem`
            is in a "released" state and any further :meth:`solve` call
            raises ``RuntimeError`` (the polar-side source AND the
            original HiGHS instance with its basis have both been
            discarded, so neither a fresh re-solve nor a WarmProblem-
            style update is possible).  Honoured only by the streaming
            path; on ``streaming=False`` a warning is emitted and the
            flag is ignored.  Default ``False``.
        tmp_dir
            Directory for the temporary MPS file written by the
            ``save_memory=True`` round-trip.  ``None`` (default) uses
            the system temp dir (``$TMPDIR`` / ``/tmp``).  Set when the
            caller wants the spill file on a specific volume (e.g. the
            same filesystem as its workspace, or a per-job scratch
            directory) instead of the system default.  Ignored when
            ``save_memory=False``.
        highs_names
            When the column / row names are passed to HiGHS (see
            :data:`HIGHS_NAME_OPTIONS`): ``"always"`` (default), ``"auto"``
            (just before ``run()``, only if a name-writing HiGHS option is
            on) or ``"never"``.  HiGHS does not use names to solve, so the
            solution is the same in every mode; leaving them out saves
            HiGHS' copy of every name.  ``Solution.col_names`` /
            ``row_names`` are unchanged; ``Solution.highs_names_passed``
            says whether the kept HiGHS instance has them, and
            :meth:`Solution.pass_names_to_highs` passes them later.  A
            ``save_memory`` solve always passes them: its MPS round trip
            through HiGHS carries the names.
        pre_run_check
            Called once, right before ``HiGHS.run()``, as
            ``pre_run_check(ranges, highs)``: ``ranges`` is the
            ``streamed_lp_ranges`` dict of the LP HiGHS holds, with the
            scaling-check keys added (see :attr:`Solution.streamed_lp_ranges`:
            ``col_bound_meaningful`` / ``row_bound_meaningful``, ``(b_lo*,
            b_hi)`` over the continuous-column bounds and the row bounds below
            ``infinite_bound``, the small end leaving out entries whose model-
            unit magnitude is below ``residue_floor`` = 10 × the primal
            feasibility tolerance in the effective options;
            ``bound_rhs_residue`` ``(count, largest model-unit magnitude)``;
            ``bound_rhs_beyond_infinite``; ``residue_floor``;
            ``infinite_bound``); ``highs`` is the live handle.  It may set
            options on ``highs`` (e.g. ``user_bound_scale``), return a mapping
            of HiGHS options to set, or raise — then no solve runs and the
            exception propagates.  The ranges also carry the
            ``matrix_continuous`` / ``integer_matrix``, ``cost_continuous`` /
            ``integer_cost`` and ``integer_bound`` ``(min, max)`` pairs (HiGHS
            multiplies an integer column's matrix entries and cost by
            ``2**user_bound_scale``).  The names decision of
            ``highs_names="auto"`` is taken after the hook, so an option it
            sets that writes names is honoured.  Honoured by the streaming
            path only (``ValueError`` with ``streaming=False``); also taken by
            :meth:`build_only` and by the first :meth:`WarmProblem.solve`.
        """
        _check_highs_names(highs_names)
        if pre_run_check is not None and not streaming:
            raise ValueError("pre_run_check is honoured by the streaming path only")
        # Guard against re-entry on a Problem whose LP source has
        # already been dropped — see ``save_memory`` above.  We can
        # neither rebuild the matrix from ``self._cstrs`` (cleared) nor
        # recompute the objective from ``self._obj_terms`` (cleared);
        # the caller must construct a fresh :class:`Problem`.
        if getattr(self, "_released", False):
            raise RuntimeError(
                "Problem.solve(save_memory=True) was called previously; "
                "the LP source has been released and the Problem cannot be "
                "solved again.  Rebuild from scratch, or use the default "
                "save_memory=False for re-solvable Problems."
            )

        if streaming:
            # Column arrays are built inside ``_solve_streaming`` so they
            # die at the end of that frame rather than persisting through
            # ``HiGHS.run()`` in this caller's locals.  The non-streaming
            # path below recomputes its own column arrays inside the
            # HiGHS adapter (``LpView.from_problem``), so we don't build
            # them here either.
            return self._solve_streaming(
                options=options,
                keep_solver=keep_solver,
                save_memory=save_memory,
                tmp_dir=tmp_dir,
                highs_names=highs_names,
                pre_run_check=pre_run_check,
            )

        if save_memory:
            # The non-streaming path delegates to the HiGHS adapter,
            # which builds a full :class:`HighsLp` via ``passModel``
            # before ``h.run()`` — there is no in-tree hook where the
            # polar-side source could be dropped or the HiGHS allocator
            # round-tripped between matrix emission and solve.  Warn and
            # proceed without releasing rather than hard-failing, so
            # callers that pair the two flags don't get surprised when
            # toggling ``streaming``.
            import warnings

            warnings.warn(
                "Problem.solve(save_memory=True) is honoured only by "
                "the streaming path; ignoring on streaming=False.",
                stacklevel=2,
            )

        # Non-streaming path now delegates to the HiGHS adapter behind
        # :mod:`polar_high.solvers`.  The adapter recomputes the column +
        # LP arrays from ``self``, runs HiGHS via ``passModel``, and
        # returns a :class:`SolverResult`.  We then convert that back
        # into the legacy :class:`Solution` shape so callers see no
        # breaking change.  The adapter stashes the raw numpy arrays as
        # private attributes on the result for zero-copy round-trip; the
        # public dict fields exist for cross-solver consumers.
        #
        # NOTE: the streaming path above is HiGHS-only and intentionally
        # bypasses :mod:`polar_high.solvers`.  See ``_highs.py``'s module
        # docstring for the locked rationale.
        from .solvers._base import SolverStatus
        from .solvers._highs import run as _highs_run
        from .solvers._lp_view import LpView

        _sp_emit_ns, _sp_on_ns = _make_solve_profile_emitter()
        if _sp_on_ns:
            _sp_emit_ns(
                "nonstreaming_enter",
                n_vars=len(self._vars),
                n_cstrs=len(self._cstrs),
            )

        view = LpView.from_problem(self)
        if _sp_on_ns:
            _sp_emit_ns("nonstreaming_lpview_built")
        # Per-call ``options`` wins over what was stored on the Problem.
        # Objective-valued options are mapped to HiGHS' units (a new dict;
        # the stored options keep the caller's values).
        opts = _highs_objective_options(
            self, options if options is not None else self._solver_options
        )
        result = _highs_run(
            view,
            options=opts,
            keep_solver=keep_solver,
            highs_names=highs_names,
        )
        if _sp_on_ns:
            _sp_emit_ns("nonstreaming_highs_run_done")

        # SolverResult → Solution round-trip.  All of these private
        # attributes are populated unconditionally by ``_highs.run``;
        # cross-solver code paths read the public ``primal`` / ``dual``
        # dicts instead.
        col_value: np.ndarray = result._col_value
        row_dual: np.ndarray = result._row_dual
        col_dual: np.ndarray = result._col_dual
        col_names_out: list[str] = result._col_names
        row_names_out: list[str] = result._row_names
        sol_highs: highspy.Highs | None = result._highs_instance

        # Pre-Phase-2 behaviour: ``Solution.obj`` carried the HiGHS-reported
        # objective regardless of model status.  SolverResult zeros the
        # ``objective`` field for non-optimal solves, so we read the raw
        # HiGHS objective off the private ``_objective_raw`` field for
        # bit-identical round-trip.
        return Solution(
            optimal=result.status == SolverStatus.OPTIMAL,
            obj=result._objective_raw,
            col_value=col_value,
            row_dual=row_dual,
            col_dual=col_dual,
            col_names=col_names_out,
            row_names=row_names_out,
            vars=dict(self._vars),
            highs=sol_highs,
            highs_names_passed=result._highs_names_passed,
            highs_name_passer=result._highs_name_passer if sol_highs is not None else None,
            obj_offset=float(view.obj_offset),
            objective_scale=self._obj_scale,
            constraints=self.cstr_index(),
        )

    def build_only(
        self,
        mps_path: str,
        *,
        options: dict | None = None,
        pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Build the LP into HiGHS, write to ``mps_path``, release everything.

        For callers that want to drive the actual solve out-of-process —
        typically a subprocess HiGHS reading the MPS file in a clean
        address space.  After this call:

        * ``mps_path`` exists and contains the LP in MPS format.
        * polar-side LP source-of-truth has been dropped
          (:meth:`_release_python_lp_inputs`).
        * The live :class:`highspy.Highs` instance has been torn down
          and the glibc allocator trimmed (Linux best-effort).
        * ``self._released`` is True — further calls to :meth:`solve`
          will raise.

        What stays alive: ``self._vars`` and each :class:`Var.frame`,
        so the caller can later construct a :class:`Solution` from
        externally-produced ``col_value`` / ``row_dual`` arrays via
        ``Solution(..., vars=dict(self._vars), ...)``.

        Honoured only on the streaming path; the non-streaming
        (passModel) path is not supported here.  Raises
        ``RuntimeError`` if called on an already-released Problem.

        Parameters
        ----------
        mps_path
            Where to write the MPS file.  Caller owns the file —
            polar-high will not delete it.
        options
            HiGHS solver options to apply during the build (mainly
            ``presolve`` / ``solver`` / ``simplex_scale_strategy`` —
            options that affect what ``writeModel`` serialises).
            ``None`` uses :attr:`_solver_options`.
        pre_run_check
            As on :meth:`solve`: called once with the ranges of the built
            LP and the HiGHS handle, before the MPS file is written; it may
            raise (no file is written).  The MPS file carries no options, so
            the options the hook returns or sets on the handle are returned
            for the caller to pass to its solver.

        Returns
        -------
        dict
            The HiGHS options ``pre_run_check`` returned or set on the
            handle (those set on the handle are read back from highspy's
            ``HighsOptions`` record, so return an option to be sure it is
            carried); empty without a hook.
        """
        if getattr(self, "_released", False):
            raise RuntimeError(
                "Problem.build_only() called on an already-released "
                "Problem.  Construct a fresh Problem.",
            )
        if self._obj_offset:
            import warnings

            warnings.warn(
                f"Problem.build_only: the MPS file does not carry the objective "
                f"constant {self._obj_offset!r} (polar-high keeps it out of "
                f"HiGHS).  Objectives read from the external solve are off by "
                f"this amount; add it back.",
                UserWarning,
                stacklevel=2,
            )
        return self._solve_streaming(
            options=options,
            keep_solver=False,
            save_memory=True,
            _mps_out_path=mps_path,
            _build_only=True,
            pre_run_check=pre_run_check,
        )

    # ------------------------------------------------------------------
    # Canonical CSC store (Stage B1)
    #
    # GLPK-style: build the LP matrix once, then have every consumer
    # walk read-only arrays.  Currently only :meth:`write_mps` reads
    # ``_matrix``; :meth:`_build_lp_arrays`, :meth:`_solve_streaming`,
    # :class:`WarmProblem`, and :class:`LpView` keep their Stage A
    # multiply-at-emit code until B2/B3.
    # ------------------------------------------------------------------
    def canonicalise(self) -> _CanonicalMatrix:
        """Build (or return cached) the canonical CSC matrix + metadata.

        Idempotent: returns the cached ``_matrix`` unless
        ``_canonical_dirty`` is set (which ``add_var`` / ``add_cstr``
        flip).  Side vectors (``_layer2_col_factor`` /
        ``_layer2_row_factor``) are baked into the returned arrays at
        build time per orchestrator decision D8.
        """
        if self._matrix is not None and not self._canonical_dirty:
            return self._matrix
        self._matrix = self._build_canonical_matrix()
        self._canonical_dirty = False
        return self._matrix

    def _build_canonical_matrix(self) -> _CanonicalMatrix:
        """One-shot LP build: walks ``_cstrs`` + ``_obj_terms`` once,
        applies Layer-2 side vectors, global-dedups, and returns a
        canonical CSC ``_CanonicalMatrix``.  See :meth:`canonicalise`.
        """
        # Per-family profile gate — same env var as write_mps so the
        # canonicalise step appears in the same `[write_mps profile]`
        # stream.  Emits the per-family checkpoints that used to live
        # inline in write_mps (D8 moved the family walk here).
        _profile = os.environ.get("POLAR_HIGH_WRITE_MPS_PROFILE") == "1"
        _cm_emit = None  # type: ignore[assignment]
        if _profile:
            try:
                import psutil as _ps_cm

                _cm_proc = _ps_cm.Process()
                _cm_t0 = time.monotonic()

                def _cm_emit(phase: str, **extras) -> None:  # noqa: E306
                    rss = _cm_proc.memory_info().rss / (1024**3)
                    wall = time.monotonic() - _cm_t0
                    extras_str = "\t".join(f"{k}={v}" for k, v in extras.items())
                    sys.stderr.write(
                        f"[write_mps profile]\tphase={phase}"
                        f"\trss_gb={rss:.2f}\twall_s={wall:.2f}"
                        + (f"\t{extras_str}" if extras_str else "")
                        + "\n"
                    )
                    sys.stderr.flush()

                _cm_emit("canonicalise_enter", n_cstrs=len(self._cstrs))
            except ImportError:
                _profile = False

        n_cols = int(self._next_col)

        # Side vectors (BAKE site per D8).  After this method returns,
        # ``_matrix.val`` / ``col_obj`` / ``row_lb`` / ``row_ub`` carry
        # post-Layer-2 coefficients and consumers do NOT re-multiply.
        _rf = self._layer2_row_factor
        _cf = self._layer2_col_factor

        # ---- Pass 1: walk families to build row metadata + LHS triples.
        triple_rows: list[np.ndarray] = []
        triple_cols: list[np.ndarray] = []
        triple_vals: list[np.ndarray] = []
        rows_lb_chunks: list[np.ndarray] = []
        rows_ub_chunks: list[np.ndarray] = []
        sense_chunks: list[np.ndarray] = []
        row_names: list[str] = []
        next_row = 0  # 0-based over constraint rows (no objective row).

        for _fam_idx, (cname, proto, over) in enumerate(self._cstrs):
            expr, sense, rhs = proto.expr, proto.sense, proto.rhs

            if over is None:
                row_count = 1
                row_index = pl.DataFrame({"_rid": [0]})
                axis_cols: list[str] = []
            else:
                row_count = int(over.height)
                axis_cols = list(over.columns)
                row_index = over.with_columns(_rid=pl.int_range(0, over.height, dtype=pl.Int64))

            if _profile:
                _cm_emit(
                    "family_start",
                    family=cname,
                    family_idx=_fam_idx,
                    row_count=row_count,
                    term_count=len(expr.terms),
                )

            base_row = next_row
            next_row += row_count

            # ---- RHS vector (Param / scalar / Var-on-RHS fold).
            rhs_vec = np.zeros(row_count, dtype=np.float64)
            if isinstance(rhs, (int, float)):
                rhs_vec[:] = float(rhs)
            elif isinstance(rhs, Param):
                missing = [d for d in rhs.dims if d not in axis_cols]
                if missing:
                    raise ValueError(
                        f"constraint {cname!r}: rhs Param has dim {missing} not in over={axis_cols}"
                    )
                on = list(rhs.dims)
                # Prefer the prune-down path when the composite RHS Param
                # tracks its atomic constituents via ``_sources`` (length
                # >= 2).  Walking the chain one atomic at a time and
                # semi-joining each atomic to the running accumulator's
                # key projection keeps the intermediate bounded to
                # ``row_count`` rows — avoiding the wide Cartesian-on-shared-
                # dim intermediates that ``Param.__mul__``'s nested inner
                # joins otherwise materialise (e.g. DES
                # ``profile_flow_upper_limit`` RHS = profile_value *
                # process_existing_count * process_availability, where the
                # first inner join on ``d`` alone exploded to many hundred
                # MB of (f, p, d, t)-keyed rows).
                #
                # Single-Param RHS (``_sources is None`` or len <= 1) and
                # anonymous chains (``_sources is None``) fall back to the
                # original merged-lazy + semi-join-prune path verbatim so
                # we don't perturb existing parity.
                sources = rhs._sources if isinstance(rhs._sources, list) else None
                use_prune_down = (
                    on and sources is not None and len(sources) >= 2 and not _prune_down_disabled()
                )
                if use_prune_down:
                    # Start the accumulator from row_index with value=1.0.
                    # Each atomic contributes either as a left-joined value
                    # column (multiplied / divided in) or, for scalar
                    # atomics, as a literal scalar factor.
                    # Seed the accumulator with rhs._value_scalar so the
                    # rebuilt chain honours scalar multiplies on the
                    # composite Param (``Param.__mul__`` / ``__truediv__``
                    # / ``__neg__`` with int/float).  Atomic Params keep
                    # ``_value_scalar=1.0`` so this is the identity for
                    # the common no-scalar chain.
                    acc = row_index.lazy().with_columns(
                        value=pl.lit(float(rhs._value_scalar), dtype=pl.Float64)
                    )
                    for atomic, direction in sources:
                        atomic_on = [d for d in atomic.dims if d in axis_cols]
                        if atomic_on:
                            # Pre-prune the atomic to only rows whose keys
                            # exist in the accumulator's projection.  Each
                            # join is wrapped in _align_enum_join_keys so
                            # Enum dtype mismatches between row_index keys
                            # and atomic keys don't silently drop rows.
                            acc_for_keys, atomic_lazy = _align_enum_join_keys(
                                acc, atomic.lazy, atomic_on
                            )
                            keys_lazy = acc_for_keys.select(atomic_on).unique()
                            keys_a, atomic_a = _align_enum_join_keys(
                                keys_lazy, atomic_lazy, atomic_on
                            )
                            atomic_pruned = atomic_a.join(keys_a, on=atomic_on, how="semi")
                            acc_a, atomic_pruned_a = _align_enum_join_keys(
                                acc_for_keys, atomic_pruned, atomic_on
                            )
                            joined = acc_a.join(
                                atomic_pruned_a,
                                on=atomic_on,
                                how="left",
                                suffix="__rhs_chain",
                            )
                            if direction >= 0:
                                acc = joined.with_columns(
                                    value=pl.col("value") * pl.col("value__rhs_chain")
                                ).drop("value__rhs_chain")
                            else:
                                acc = joined.with_columns(
                                    value=pl.col("value") / pl.col("value__rhs_chain")
                                ).drop("value__rhs_chain")
                        else:
                            # Scalar atomic — fold the constant into the
                            # running value column directly.
                            scalar_val = float(atomic.frame["value"][0])
                            if direction >= 0:
                                acc = acc.with_columns(value=pl.col("value") * scalar_val)
                            else:
                                acc = acc.with_columns(
                                    value=_div_by_scalar(pl.col("value"), scalar_val)
                                )
                    if _profile:
                        _cm_emit(
                            "family_rhs_pruned_down",
                            family=cname,
                            family_idx=_fam_idx,
                            n_atomics=len(sources),
                        )
                    _plan = acc.select("_rid", "value")
                    j = _collect_streaming(_plan)
                    if j.height != row_count:
                        raise ValueError(
                            f"constraint {cname!r}: rhs Param chain produced "
                            f"{j.height} rows from row_index (rows={row_count})"
                            " — likely duplicate keys in one of the atomic "
                            f"Params {[a.name for a, _ in sources]!r}."
                        )
                    rhs_vec = (
                        j.sort("_rid")["value"]
                        .fill_null(0.0)
                        .to_numpy()
                        .astype(np.float64, copy=False)
                    )
                elif on:
                    ri_a, rf_a = _align_enum_join_keys(
                        row_index.lazy(),
                        rhs.lazy,
                        on,
                    )
                    keys_lazy = ri_a.select(on).unique()
                    rf_pruned = rf_a.join(keys_lazy, on=on, how="semi")
                    _plan = ri_a.join(rf_pruned, on=on, how="left")
                    j = collect_streaming_in_join_order(_plan)
                    if j.height != row_count:
                        raise ValueError(
                            f"constraint {cname!r}: rhs Param has duplicate "
                            f"keys on {on!r} — left join from row_index "
                            f"(rows={row_count}) produced {j.height} rows."
                        )
                    rhs_vec = (
                        j.sort("_rid")["value"]
                        .fill_null(0.0)
                        .to_numpy()
                        .astype(np.float64, copy=False)
                    )
                else:
                    rhs_vec[:] = float(rhs.frame["value"][0])
            else:
                raise TypeError(f"constraint {cname!r}: unsupported rhs type {type(rhs).__name__}")

            if _profile:
                _cm_emit(
                    "family_rhs_evaluated",
                    family=cname,
                    family_idx=_fam_idx,
                )

            # ---- Layer 2 row-factor on RHS (BAKE).
            if _rf is not None and row_count:
                rhs_vec = rhs_vec * _rf[base_row : base_row + row_count]

            if _profile:
                _cm_emit(
                    "family_rhs_l2baked",
                    family=cname,
                    family_idx=_fam_idx,
                )

            # ---- sense → lb/ub vectors.
            if sense == "<=":
                sc = "L"
                lb_vec = np.full(row_count, -np.inf, dtype=np.float64)
                ub_vec = rhs_vec
            elif sense == ">=":
                sc = "G"
                lb_vec = rhs_vec
                ub_vec = np.full(row_count, np.inf, dtype=np.float64)
            elif sense == "==":
                sc = "E"
                lb_vec = rhs_vec
                ub_vec = rhs_vec
            else:
                raise ValueError(
                    f"constraint {cname!r}: sense must be '<=', '>=' or '=='; got {sense!r}"
                )
            rows_lb_chunks.append(lb_vec)
            rows_ub_chunks.append(ub_vec)
            sense_chunks.append(np.full(row_count, ord(sc), dtype=np.uint8))

            if _profile:
                _cm_emit(
                    "family_senses_built",
                    family=cname,
                    family_idx=_fam_idx,
                )

            # ---- row names.
            if over is None:
                row_names.append(cname)
            else:
                row_names.extend(
                    over.select(
                        pl.format(
                            "{}[{}]",
                            pl.lit(cname),
                            pl.concat_str(
                                [pl.col(d).cast(pl.String) for d in axis_cols],
                                separator=",",
                            ),
                        ).alias("__rn")
                    )["__rn"].to_list()
                )

            if _profile:
                _cm_emit(
                    "family_rownames_built",
                    family=cname,
                    family_idx=_fam_idx,
                )

            # ---- LHS term plans (same semi-join + streaming pattern as
            # write_mps' Stage A code).
            row_index_lf = row_index.lazy()
            # Each entry: (kind, plan, on_dims) — on_dims is the shared
            # join keys for "dim" terms, or [] for "scalar" terms.
            term_plans: list[tuple] = []
            for _term_idx, term in enumerate(expr.terms):
                if term.dims:
                    missing = [d for d in term.dims if d not in axis_cols]
                    if missing:
                        raise ValueError(
                            f"constraint {cname!r}: term has open dims "
                            f"{term.dims}, but constraint axes are "
                            f"{axis_cols}; aggregate {missing} via Sum() "
                            f"before adding."
                        )
                    on = [d for d in term.dims if d in axis_cols]
                    # Prefer LHS prune-down when the term carries both a
                    # surviving Var reference and a Param-chain with >= 2
                    # atomics — mirror of the RHS prune-down above.  Same
                    # rationale: avoid the wide ``Var ⋈ P1 ⋈ P2 …``
                    # intermediate that ``term.lazy`` materialises before
                    # the row_index semi-join can prune it.  Single-Param
                    # / no-Param / Sum-collapsed terms (var_source is
                    # None after Sum/Where/Lag) fall through to the
                    # original semi-join path verbatim.
                    _lhs_psrc = term.param_sources if isinstance(term.param_sources, list) else None
                    _use_lhs_prune = (
                        term.var_source is not None
                        and _lhs_psrc is not None
                        and len(_lhs_psrc) >= 2
                        and not _prune_down_disabled()
                    )
                    # Block-COO is a sibling arm for dense-axis non-Sum
                    # Var×Param chains — it key-aligns factors and does the
                    # final multiply in numpy on contiguous value buffers
                    # while staying bit-identical (same factor order, same
                    # row set, same IEEE-double ops).  It is default ON;
                    # POLAR_HIGH_DISABLE_BLOCK_COO=1 is the off switch (see
                    # DECISIONS D5).  It fires ONLY when the Problem declares
                    # dense_axes AND the term matches the suffix contract, so
                    # default-on is inert for callers that don't declare
                    # dense_axes.  Conservatively gated by the classifier;
                    # any shape it can't reproduce exactly returns None →
                    # fall through to prune-down / fallback unchanged.
                    # (Sites 2/3 — streaming / warm — are left on the
                    # prune-down path; a separate task wires them.)
                    _block_spec = None
                    if not _block_coo_disabled():
                        _block_spec = _block_coo_classify(term, axis_cols, on, self._dense_axes)
                    # A deferred map-effect Where (non-None
                    # where_map_frames) introduces extras dims that the
                    # block-COO seed (Var dims only) cannot carry.  The
                    # classifier already declines such terms (``on`` then
                    # includes an extra ∉ var.dims), but guard explicitly:
                    # bake-before-block keeps the path byte-identical and
                    # routes the term to the prune / fallback arms which
                    # handle where_map_frames.  Phase C-3 will teach
                    # block-COO to assemble the map-join itself.
                    if term.where_map_frames is not None:
                        _block_spec = None
                    _use_block_coo = _block_spec is not None
                    # Sum-block-COO (Phase C-3a) is a SIBLING arm for
                    # ``Sum``-wrapped Var×Param chains (var_source cleared by
                    # Sum, but a SumBlockMeta recipe captured).  It rebuilds
                    # the unreduced product from the recipe on the pre-sorted
                    # Var grid, bakes the map-effect Where, then reduces over
                    # ``over`` to ``keep`` — without polars' join + group_by.
                    # Same off-switch as the non-Sum arm; fires only when the
                    # Problem declares dense_axes AND the recipe matches the
                    # suffix contract.  Conservatively gated by
                    # ``_sum_block_coo_classify``; anything it can't
                    # reproduce bit-equivalently returns None → the term
                    # reads its reduced ``term.lazy`` exactly as today.
                    # Mutually exclusive with the non-Sum arm (a Sum term has
                    # var_source=None so _block_spec is already None here).
                    _sum_block_spec = None
                    if not _use_block_coo and not _block_coo_disabled():
                        _sum_block_spec = _sum_block_coo_classify(
                            term, axis_cols, on, self._dense_axes
                        )
                    _use_sum_block_coo = _sum_block_spec is not None
                    if _use_block_coo:
                        # Verify the client's dense_axes sort contract on
                        # the Var BEFORE building — a mis-ordered frame
                        # would silently corrupt the dense-suffix slice, so
                        # raise a clear, actionable error instead.
                        _verify_dense_sorted(
                            term.var_source.frame,
                            _block_spec["non_dense_dims"],
                            _block_spec["dense_dims"],
                            getattr(term.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        # Block-COO collects eagerly inside the helper; wrap
                        # the result lazy so the shared per-term collect loop
                        # (_collect_one) consumes it like every other plan.
                        plan = _build_block_coo_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            term.coef_scalar,
                            term.where_frames,
                            _block_spec,
                        )
                        if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                            _blk_wall = time.monotonic() - _t_blk0
                            _n_rows = int(plan.height)
                            _dense = _block_spec["dense_dims"]
                            _nb = _block_spec["dense_card"]
                            _avg = (_n_rows / _nb) if _nb else 0.0
                            sys.stderr.write(
                                f"[block_coo profile]\tphase=block_coo_term"
                                f"\tfamily={cname}\tfamily_idx={_fam_idx}"
                                f"\tterm_idx={_term_idx}"
                                f"\tdense_dims={','.join(_dense)}"
                                f"\tn_blocks={_nb}"
                                f"\tavg_block_size={_avg:.2f}"
                                f"\twall_s={_blk_wall:.4f}\n"
                            )
                            sys.stderr.flush()
                        plan = plan.lazy()
                    elif _use_sum_block_coo:
                        # Verify the dense_axes sort contract on the RECIPE's
                        # Var (the seed block-COO slices) before building.
                        _sm = term.sum_block_meta
                        _verify_dense_sorted(
                            _sm.var_source.frame,
                            _sum_block_spec["non_dense_dims"],
                            _sum_block_spec["dense_dims"],
                            getattr(_sm.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        try:
                            plan = _build_sum_block_coo_plan(
                                row_index_lf,
                                axis_cols,
                                _sm,
                                on,
                                _sum_block_spec,
                            )
                            _sum_block_fired = True
                        except _SumBlockCooFallback:
                            # Shape the rebuild can't reduce bit-equivalently
                            # ⇒ use the reduced ``term.lazy`` path verbatim
                            # (byte-identical to the block-COO-off run).
                            _sum_block_fired = False
                            plan = None
                        if _sum_block_fired:
                            if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                                _blk_wall = time.monotonic() - _t_blk0
                                _n_rows = int(plan.height)
                                _dense = _sum_block_spec["dense_dims"]
                                _nb = _sum_block_spec["dense_card"]
                                _avg = (_n_rows / _nb) if _nb else 0.0
                                sys.stderr.write(
                                    f"[block_coo profile]\tphase=block_coo_term"
                                    f"\tkind=sum\tfamily={cname}"
                                    f"\tfamily_idx={_fam_idx}"
                                    f"\tterm_idx={_term_idx}"
                                    f"\tdense_dims={','.join(_dense)}"
                                    f"\tn_blocks={_nb}"
                                    f"\tavg_block_size={_avg:.2f}"
                                    f"\twall_s={_blk_wall:.4f}\n"
                                )
                                sys.stderr.flush()
                            plan = plan.lazy()
                        else:
                            # Reduced-``term.lazy`` fallback (identical to the
                            # final else arm): bake any deferred filters, then
                            # the row_index semi-join + inner-join.
                            term_lazy_filtered, _ = _apply_deferred_wheres(
                                term.lazy, term.dims, term.where_frames, term.where_map_frames
                            )
                            rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                            keys_lazy = rl_a.select(on).unique()
                            tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                            plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                                "_rid", "col_id", "coef"
                            )
                    elif _use_lhs_prune:
                        plan = _build_lhs_pruned_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            coef_scalar=term.coef_scalar,
                            where_frames=term.where_frames,
                            where_map_frames=_rebuild_map_frames(term),
                        ).select("_rid", "col_id", "coef")
                        if _profile:
                            _cm_emit(
                                "family_term_pruned_down",
                                family=cname,
                                family_idx=_fam_idx,
                                term_idx=_term_idx,
                                n_atomics=len(_lhs_psrc),
                            )
                    else:
                        # Bake any deferred Where filters before the
                        # semi-join — fallback path must apply them
                        # since prune-down isn't firing here.  Pure-filter
                        # first, then map-effect (dim-extending) so the
                        # plan carries the extras columns ``on`` may need.
                        term_lazy_filtered, _ = _apply_deferred_wheres(
                            term.lazy, term.dims, term.where_frames, term.where_map_frames
                        )
                        rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                        keys_lazy = rl_a.select(on).unique()
                        tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                        plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                            "_rid", "col_id", "coef"
                        )
                    term_plans.append(("dim", plan, list(on)))
                else:
                    term_plans.append(("scalar", term.lazy.select("col_id", "coef"), []))

            if _profile:
                _cm_emit(
                    "family_term_plans_built",
                    family=cname,
                    family_idx=_fam_idx,
                    lhs_term_count=len(term_plans),
                )
                # Optional .explain() dump per family-term (cheap I/O,
                # gated on env var).  Skipped silently on any failure
                # so it can't introduce new failure modes.
                try:
                    import os as _os_pl

                    _plans_dir = "/tmp/polar_high_canonicalise_plans"
                    _os_pl.makedirs(_plans_dir, exist_ok=True)
                    _safe_cname = "".join(
                        c if c.isalnum() or c in "._-" else "_" for c in str(cname)
                    )
                    for _i, (_kind, _p, _on) in enumerate(term_plans):
                        _fname = f"{_plans_dir}/{_fam_idx:04d}_{_safe_cname}_term{_i}.txt"
                        try:
                            _txt = _p.explain(optimized=True)
                        except Exception:
                            try:
                                _txt = _p.explain(optimized=False)
                            except Exception:
                                _txt = "<explain unavailable>"
                        try:
                            with open(_fname, "w") as _fh:
                                _fh.write(
                                    f"# family={cname} family_idx={_fam_idx}\n"
                                    f"# term_idx={_i} term_kind={_kind} "
                                    f"on={_on}\n"
                                )
                                _fh.write(_txt)
                        except Exception:
                            pass
                except Exception:
                    pass

            if not term_plans:
                if _profile:
                    _cm_emit(
                        "family_collected",
                        family=cname,
                        family_idx=_fam_idx,
                        fam_nnz=0,
                        lhs_term_count=0,
                    )
                continue

            # Collect one-at-a-time to bound peak memory; same fallback
            # chain (streaming engine → streaming kwarg → plain collect)
            # write_mps' Stage A code uses.
            def _collect_one(p: pl.LazyFrame) -> pl.DataFrame:
                return collect_streaming_in_join_order(p)

            # Explicit loop (was a list comprehension) so we can emit
            # per-term collect_start/collected checkpoints without
            # changing collection order or semantics.
            collected: list[pl.DataFrame] = []
            for _i, (_kind, _p, _on) in enumerate(term_plans):
                if _profile:
                    _cm_emit(
                        "family_term_collect_start",
                        family=cname,
                        family_idx=_fam_idx,
                        term_idx=_i,
                        term_kind=_kind,
                        on=_on,
                    )
                _j = _collect_one(_p)
                collected.append(_j)
                if _profile:
                    _cm_emit(
                        "family_term_collected",
                        family=cname,
                        family_idx=_fam_idx,
                        term_idx=_i,
                        term_kind=_kind,
                        term_rows=int(_j.height),
                    )
            fam_nnz = 0
            for (kind, _, _), j in zip(term_plans, collected):
                if kind == "dim":
                    if j.height == 0:
                        continue
                    rids_local = j["_rid"].to_numpy().astype(np.int64, copy=False)
                    abs_rows = (base_row + rids_local).astype(np.int64, copy=False)
                    cids = j["col_id"].to_numpy().astype(np.int64, copy=False)
                    vals = j["coef"].to_numpy().astype(np.float64, copy=False)
                    # BAKE side vectors into LHS values.
                    if _rf is not None:
                        vals = vals * _rf[abs_rows]
                    if _cf is not None:
                        vals = vals * _cf[cids]
                    triple_rows.append(abs_rows)
                    triple_cols.append(cids)
                    triple_vals.append(vals)
                    fam_nnz += abs_rows.size
                else:
                    cids = j["col_id"].to_numpy().astype(np.int64, copy=False)
                    vals = j["coef"].to_numpy().astype(np.float64, copy=False)
                    if cids.size == 0:
                        continue
                    rs = np.repeat(
                        np.arange(base_row, base_row + row_count, dtype=np.int64),
                        cids.size,
                    )
                    tiled_cols = np.tile(cids, row_count)
                    tiled_vals = np.tile(vals, row_count)
                    if _rf is not None:
                        tiled_vals = tiled_vals * _rf[rs]
                    if _cf is not None:
                        tiled_vals = tiled_vals * _cf[tiled_cols]
                    triple_rows.append(rs)
                    triple_cols.append(tiled_cols)
                    triple_vals.append(tiled_vals)
                    fam_nnz += rs.size
            del collected

            if _profile:
                _cm_emit(
                    "family_lhs_scattered",
                    family=cname,
                    family_idx=_fam_idx,
                )
                _cm_emit(
                    "family_collected",
                    family=cname,
                    family_idx=_fam_idx,
                    fam_nnz=fam_nnz,
                    lhs_term_count=len(term_plans),
                )

        n_constraint_rows = next_row

        # ---- Pass 2: global dedup-sum on (col, row) keys (D9).  Same
        # pattern as ``_build_lp_arrays`` post-Stage-A: polars group_by.
        if triple_rows:
            tr = np.concatenate(triple_rows)
            tc = np.concatenate(triple_cols)
            tv = np.concatenate(triple_vals)
            del triple_rows, triple_cols, triple_vals
            tr, tc, tv = _dedup_sum_coo(tr, tc, tv)
            tr = tr.astype(np.int64, copy=False)
            tc = tc.astype(np.int64, copy=False)
        else:
            tr = np.zeros(0, dtype=np.int64)
            tc = np.zeros(0, dtype=np.int64)
            tv = np.zeros(0, dtype=np.float64)

        if _profile:
            _cm_emit("global_deduped", nnz=int(tr.size))

        # ---- Pass 3: CSC sort + col_ptr.  Mirrors ``_build_lp_arrays``
        # at engine.py:~2538 (idx_dtype choice and lexsort + np.add.at).
        nnz = int(tr.size)
        idx_dtype = np.int32 if nnz < (1 << 31) else np.int64
        if nnz:
            order = np.lexsort((tr, tc))  # primary: col, secondary: row
            sorted_r = tr[order].astype(idx_dtype)
            sorted_c = tc[order].astype(idx_dtype)
            sorted_v = tv[order].astype(np.float64)
        else:
            sorted_r = np.zeros(0, dtype=idx_dtype)
            sorted_c = np.zeros(0, dtype=idx_dtype)
            sorted_v = np.zeros(0, dtype=np.float64)
        del tr, tc, tv

        col_ptr = np.zeros(n_cols + 1, dtype=idx_dtype)
        if sorted_c.size:
            np.add.at(col_ptr[1:], sorted_c, 1)
        col_ptr = np.cumsum(col_ptr).astype(idx_dtype)

        if _profile:
            _cm_emit("csc_built", nnz=nnz)

        # ---- Pass 4: objective.  BAKE col_factor (no row_factor —
        # the cost row is NOT in the row_factor vector per GLPK
        # convention; orchestrator principle #4).
        col_obj = np.zeros(n_cols, dtype=np.float64)
        _obj_rel_on = float(self.obj_coef_zero_rel_threshold or 0.0) > 0.0
        _obj_ref = 0.0
        for t in self._obj_terms:
            # Bake any deferred Where pushdown frames before the collect.
            # Objective terms flow through Sum(over=None), which already
            # bakes both slots, so this is a defensive no-op on the
            # production path — but it keeps the bake-before-consume
            # invariant uniform across every ``term.lazy`` consumer.
            _obj_lazy, _ = _apply_deferred_wheres(
                t.lazy, t.dims, t.where_frames, t.where_map_frames
            )
            f = collect_in_join_order(_obj_lazy)
            if f.height == 0:
                del f
                continue
            cids = f["col_id"].to_numpy().astype(np.int64, copy=False)
            vals = f["coef"].to_numpy().astype(np.float64, copy=False)
            if _obj_rel_on:
                _obj_ref = _abs_finite_max(vals, _obj_ref)
            if _cf is not None:
                vals = vals * _cf[cids]
            # np.add.at handles duplicate col_ids across obj terms.
            np.add.at(col_obj, cids, vals)
            del f
        col_obj = self._floor_objective(col_obj, _obj_ref, _cf)

        # ---- Pass 5: col metadata.  ``Var.lower``/``upper`` are
        # already mutated in place by ``apply_layer2``; no further
        # scaling needed here (BOUNDS section gets these verbatim).
        col_lb = np.zeros(n_cols, dtype=np.float64)
        col_ub = np.full(n_cols, np.inf, dtype=np.float64)
        col_int = np.zeros(n_cols, dtype=np.int8)
        # ---- Pass 6: col names.  Used by write_mps + (future)
        # write_lp / diagnostic emitters.  Not gated on emit_names —
        # the canonical store always carries them; write_mps can
        # override with generic R/C names at emit time.  Merged with
        # the bounds/integrality scatter above so each var.frame's
        # col_id materialisation runs once instead of twice.
        col_names: list[str] = [""] * n_cols
        for v in self._vars.values():
            ids = v.frame["col_id"].to_numpy()
            col_lb[ids] = v.col_lower()
            col_ub[ids] = v.col_upper()
            if v.integer:
                col_int[ids] = 1
            if v.dims:
                tagged = (
                    v.frame.select(
                        pl.format(
                            "{}[{}]",
                            pl.lit(v.name),
                            pl.concat_str(
                                [pl.col(d).cast(pl.String) for d in v.dims],
                                separator=",",
                            ),
                        ).alias("__name")
                    )
                )["__name"].to_list()
                for cid, nm in zip(ids.tolist(), tagged):
                    col_names[cid] = nm
            else:
                col_names[int(ids[0])] = v.name

        # Concat row metadata into final arrays.
        if rows_lb_chunks:
            row_lb = np.concatenate(rows_lb_chunks)
            row_ub = np.concatenate(rows_ub_chunks)
            sense_char = np.concatenate(sense_chunks)
        else:
            row_lb = np.zeros(0, dtype=np.float64)
            row_ub = np.zeros(0, dtype=np.float64)
            sense_char = np.zeros(0, dtype=np.uint8)

        # Small-coefficient cutoff (0.0 ⇒ OFF).  Floors the CSC matrix
        # coefficients and the row bounds (RHS) so this canonical matrix —
        # consumed by the non-streaming ``passModel`` path AND by
        # :class:`WarmProblem` — carries the same floored values the
        # streaming path produces.  Replaces |value| < threshold with 0.0;
        # ±inf row-bound sentinels survive (abs(inf) < thr is False).
        _coef_zero_thr = float(getattr(self, "coef_zero_threshold", 0.0) or 0.0)
        if _coef_zero_thr > 0.0:
            # Scale-invariant cutoff: judge negligibility on the USER-space
            # magnitude so Layer 2's power-of-two conditioning never floors
            # a structurally-essential coefficient that only looks small
            # after scaling (see _floor_small_coefs / _layer2_matrix_unscale).
            _m_uns = _layer2_matrix_unscale(sorted_r, sorted_c, _rf, _cf)
            sorted_v = _floor_small_coefs(sorted_v, _coef_zero_thr, _m_uns)
            # Row bounds (RHS) carry ``* row_factor`` (baked above); unscale
            # by ``1/row_factor`` per row (aligned: row i ↔ _rf[i]).
            _rb_uns = None if _rf is None else 1.0 / _rf
            row_lb = _floor_small_coefs(row_lb, _coef_zero_thr, _rb_uns)
            row_ub = _floor_small_coefs(row_ub, _coef_zero_thr, _rb_uns)

        if _profile:
            _cm_emit(
                "canonicalise_exit",
                n_rows=n_constraint_rows,
                n_cols=n_cols,
                nnz=nnz,
            )

        return _CanonicalMatrix(
            n_rows=n_constraint_rows,
            n_cols=n_cols,
            nnz=nnz,
            col_ptr=col_ptr,
            row_idx=sorted_r,
            val=sorted_v,
            row_lb=row_lb,
            row_ub=row_ub,
            sense_char=sense_char,
            col_obj=col_obj,
            col_lb=col_lb,
            col_ub=col_ub,
            col_int=col_int,
            col_names=col_names,
            row_names=row_names,
        )

    # ------------------------------------------------------------------
    # Direct polars → MPS writer
    #
    # Independent of the HiGHS-backed ``build_only`` path: walks the
    # polar-side LP source-of-truth (``_vars``, ``_cstrs``, ``_obj_terms``)
    # and streams an MPS file out without ever instantiating
    # :class:`highspy.Highs` or :class:`LpView`.  Intended for the very
    # large LPs where HiGHS' own ``writeModel`` serialiser hits its memory
    # ceiling (see ``specs/`` for the motivating profile).
    # ------------------------------------------------------------------
    def write_mps(
        self,
        path: str | os.PathLike,
        *,
        free_format: bool = True,
        column_order_strict: bool = True,
        emit_names: bool = True,
        release: bool = False,
        name: str = "POLAR_HIGH",
        pre_run_check: Callable[[dict, Any], Mapping[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Stream the LP/MIP to ``path`` as a free-format MPS file.

        This is an in-house writer that consumes the polar-side LP
        source-of-truth (``_vars``, ``_cstrs``, ``_obj_terms``) directly
        and emits MPS without ever instantiating :class:`highspy.Highs`
        or building an :class:`LpView`.  The motivation is peak-memory:
        HiGHS' own ``writeModel`` serialiser materialises ~20× more
        transient state than the in-process LP itself, which OOMs on
        very large LPs (~10 M rows × 5 M cols × 20 M nonzeros).  This
        writer targets ~2-3 GB peak on that same LP.

        Parameters
        ----------
        path
            Output MPS file path.  Caller owns the file; this writer
            does not delete on failure.
        free_format
            Reserved for future use.  Currently always free-format MPS
            (the modern default — HiGHS, Gurobi, CPLEX, Xpress all
            accept it).  Fixed 8-char-column MPS is not yet implemented.
        column_order_strict
            When ``True`` (default), all nonzeros for a single column
            are emitted contiguously in the COLUMNS section, sorted by
            ``(col_id, row_id)``.  This is the spec-compliant ordering
            every MPS reader accepts.  ``False`` is currently not
            implemented — see :ref:`Open follow-ups` in the module docs.
        emit_names
            When ``True`` (default), row and column names come from the
            variable family name + dim tuple and the constraint family
            name + dim tuple (matching the format used by
            :meth:`Problem.solve` for ``Solution.col_names`` /
            ``Solution.row_names``).  When ``False``, generic
            ``C0000001`` / ``R0000001`` names are emitted instead —
            saves ~30-50% file size at the cost of losing the
            dim-tuple → column mapping in the MPS itself.  Callers
            using ``emit_names=False`` must use index-based solution
            readback (column 0 in the MPS is column 0 in the polars
            ``Var.frame`` ordering, etc.).  The objective row name is
            always ``cost`` regardless — it's a reserved unique name.
        release
            When ``True``, calls :meth:`_release_python_lp_inputs`
            after the write completes.  Mirrors the
            ``solve(save_memory=True)`` semantics — drops the polars
            LazyFrames, constraint family list, and rhs Param frames
            while keeping ``self._vars`` (so solutions read back from an
            external solver can still be mapped to user-space dim
            tuples via the surviving ``Var.frame["col_id"]`` columns).
            After release the :class:`Problem` is no longer solvable —
            :meth:`solve` will raise.
        name
            MPS ``NAME`` header; default ``"POLAR_HIGH"``.
        pre_run_check
            As on :meth:`solve`, for a caller that solves the file in
            another process: called once as ``pre_run_check(ranges, None)``
            before anything is written, with the ranges of the LP in the
            file (the same keys as on :meth:`solve`, read from the
            canonical matrix as a :class:`WarmProblem` build does).  There
            is no solver instance (``None``), so the hook returns the
            options it wants; they are returned for the caller to pass to
            its solver.  An exception from it propagates and no file is
            written.

        Returns
        -------
        dict
            The options ``pre_run_check`` returned (empty without one).

        Raises
        ------
        RuntimeError
            If called on a :class:`Problem` whose source has already
            been released (by an earlier ``solve(save_memory=True)``,
            ``build_only(...)``, or ``write_mps(..., release=True)``).
        ValueError
            If any coefficient is NaN or infinite (silent filtering
            would hide model bugs).  The error message identifies at
            least one offending ``(col_id, row_id)`` pair.
        OSError
            File I/O failures (passed through from ``open()``).

        Notes
        -----
        - The MPS format has no portable encoding for an objective
          constant offset.  If ``self._obj_offset != 0.0`` this method
          emits a :class:`UserWarning` and writes the LP without the
          offset.  Solutions from any downstream solver will then be
          off by ``self._obj_offset`` — the caller must add it back
          manually if needed.
        - Integer columns are bracketed with ``MARKER 'INTORG'`` /
          ``MARKER 'INTEND'`` in the COLUMNS section, per MPS
          convention.
        - The writer is single-pass per family and uses one global
          polars sort to put the COLUMNS section into column-major
          order.  Streaming-engine fallback to disk activates
          automatically for triple counts that don't fit in RAM.
        - Stashes ``self._last_mps_fingerprint`` — a structural
          basis-fingerprint (:func:`polar_high._warm_basis.basis_fingerprint`)
          over the model's real column/constraint-row name-set — computed
          before any ``release``, and the same whether ``emit_names`` is
          True or False (the generic names are never hashed).  Consumed by
          the ``save_memory`` subprocess warm-start arm to key a basis-cache
          file.
        - Every column is written in the COLUMNS section, in ``col_id``
          order.  A column with no matrix entry and no objective
          coefficient gets one explicit ``cost 0`` entry, so MPS readers
          keep it in place with its bounds and integrality (a column
          present only in BOUNDS is moved to the end or dropped by some
          readers, e.g. HiGHS).
        """
        import warnings

        if getattr(self, "_released", False):
            raise RuntimeError(
                "Problem.write_mps() called on an already-released "
                "Problem.  Construct a fresh Problem.",
            )

        # ------------------------------------------------------------------
        # Optional memory-profiling instrumentation.
        #
        # Activated by ``POLAR_HIGH_WRITE_MPS_PROFILE=1``.  When inactive
        # (the default) this entire block adds one env-var read and
        # leaves ``profile`` False — no psutil import, no time.monotonic
        # calls inside the hot loop, no stderr output.  Call sites below
        # are guarded by ``if profile:`` so the closure is never invoked
        # in the off-path.
        # ------------------------------------------------------------------
        profile = os.environ.get("POLAR_HIGH_WRITE_MPS_PROFILE") == "1"
        _emit = None  # type: ignore[assignment]
        if profile:
            try:
                import time as _time

                import psutil as _psutil
            except ImportError:
                sys.stderr.write(
                    "[write_mps profile] psutil not installed — "
                    "profiling disabled (install psutil to enable).\n"
                )
                sys.stderr.flush()
                profile = False
            else:
                _proc = _psutil.Process()
                _t0 = _time.monotonic()
                _state = {"prev_rss_gb": _proc.memory_info().rss / (1024**3)}

                def _emit(  # noqa: E306 — closure local to write_mps
                    phase: str,
                    *,
                    family: str = "-",
                    family_idx: object = "-",
                    **extra: object,
                ) -> None:
                    rss_gb = _proc.memory_info().rss / (1024**3)
                    delta_gb = rss_gb - _state["prev_rss_gb"]
                    _state["prev_rss_gb"] = rss_gb
                    wall_s = _time.monotonic() - _t0
                    parts = [
                        "[write_mps profile]",
                        f"phase={phase}",
                        f"family={family}",
                        f"family_idx={family_idx}",
                        f"rss_gb={rss_gb:.2f}",
                        f"delta_gb={delta_gb:+.2f}",
                        f"wall_s={wall_s:.2f}",
                    ]
                    for k, v in extra.items():
                        parts.append(f"{k}={v}")
                    sys.stderr.write("\t".join(parts) + "\n")
                    sys.stderr.flush()

                # Reset wall clock & rss baseline so the enter checkpoint
                # reports wall_s=0.0 and delta_gb=+0.00.
                _state["prev_rss_gb"] = _proc.memory_info().rss / (1024**3)
                _t0 = _time.monotonic()
                _emit("enter")

        if not column_order_strict:
            # The user-doc kwarg is kept on the signature so a future
            # implementation doesn't break callers; for now strict order
            # is the only supported mode (HiGHS' own writer also emits
            # strict order, so portability matches the existing path).
            raise NotImplementedError(
                "write_mps(column_order_strict=False) is not implemented; "
                "use the default strict ordering.",
            )

        if self._obj_offset:
            warnings.warn(
                f"Problem.write_mps: dropping non-zero objective offset "
                f"{self._obj_offset!r} — MPS has no portable encoding for "
                f"the offset.  Solutions from the downstream solver will be "
                f"off by this amount; add it back manually if needed.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Stage B1 — read from the canonical CSC matrix.  Per D8, side
        # vectors are already baked into ``m.val`` / ``m.col_obj`` /
        # ``m.row_lb`` / ``m.row_ub`` so this method does NOT multiply
        # by ``_layer2_*_factor`` itself.
        # ------------------------------------------------------------------
        if profile:
            _emit("canonicalise_start")
        m = self.canonicalise()
        if profile:
            _emit("canonicalise_done", nnz=m.nnz, n_rows=m.n_rows, n_cols=m.n_cols)

        n_cols = m.n_cols
        n_constraint_rows = m.n_rows

        # Hard-error on NaN / inf coefficients (silent filtering would
        # hide real model bugs; the MPS spec has no representation).
        # Checks both the matrix values and the objective row — both
        # are written to the COLUMNS section.  (RHS rows skip non-finite
        # entries below, matching the prior emit behaviour where
        # ``inf`` rhs on an L/G row collapses to no entry.)
        if m.nnz:
            bad_mask = ~np.isfinite(m.val)
            if bad_mask.any():
                bad_k = int(np.nonzero(bad_mask)[0][0])
                raise ValueError(
                    f"Problem.write_mps: {int(bad_mask.sum())} matrix "
                    f"coefficient(s) are NaN or infinite — refusing to "
                    f"write a corrupt MPS. First offender (row, col, coef): "
                    f"({int(m.row_idx[bad_k])}, ?, {float(m.val[bad_k])})"
                )
        if n_cols:
            obj_bad = ~np.isfinite(m.col_obj)
            if obj_bad.any():
                bad_j = int(np.nonzero(obj_bad)[0][0])
                raise ValueError(
                    f"Problem.write_mps: {int(obj_bad.sum())} objective "
                    f"coefficient(s) are NaN or infinite — refusing to "
                    f"write a corrupt MPS. First offender (col, coef): "
                    f"({bad_j}, {float(m.col_obj[bad_j])})"
                )

        # ---- The caller's check of the LP it is about to receive, before
        # anything is written (a raise leaves no file).  O(rows + cols + nnz)
        # over the canonical matrix, no walk and no solver instance.
        hook_options: dict[str, Any] = {}
        if pre_run_check is not None:
            hook_ranges = _warm_pre_run_ranges(self, m, getattr(self, "_solver_options", None))
            hook_options = dict(pre_run_check(dict(hook_ranges), None) or {})
            del hook_ranges

        # ---- Structural basis-fingerprint of the model's name-set.  Always
        # taken over the REAL column / constraint-row names (``m.col_names``
        # / ``m.row_names``), before any generic C/R substitution below, so
        # a caller that writes generic names (``emit_names=False``) and maps
        # them back by position still gets a cross-run cache key identical
        # to the ``emit_names=True`` one.  Keyed off the CONSTRAINT rows
        # (NOT the "cost"-prefixed ``row_names``) so it matches the set the
        # ``.bas`` / cache file keys on.  Computed here, while ``m`` /
        # ``_cstrs`` are still alive, i.e. before the optional ``release``
        # below drops the row source.
        self._last_mps_fingerprint = basis_fingerprint(m.col_names, m.row_names)

        # ---- Names.  ``cn(j)`` is the MPS name of column ``j`` and
        # ``rn(i)`` the MPS name of constraint row ``i`` (0-based over the
        # constraint rows; the objective row is always "cost").  With
        # ``emit_names`` they index the canonical matrix's name lists.
        # Without, each generic name is built when its line is written, so
        # no full generic name list (~0.8 GB at 7 M cols + 7 M rows) is
        # held for the whole write.  The cost row appears as "cost" and the
        # constraint rows as R0000002, R0000003, ..., so the generic
        # numbering counts rows 1-indexed the way a user would in the file.
        def _generic_cn(j: int) -> str:
            return f"C{j + 1:07d}"

        def _generic_rn(i: int) -> str:
            return f"R{i + 2:07d}"

        cn: Callable[[int], str]
        rn: Callable[[int], str]
        if emit_names:
            cn = m.col_names.__getitem__
            rn = m.row_names.__getitem__
        else:
            cn = _generic_cn
            rn = _generic_rn

        # ---- Integer-col set from m.col_int (1 bit per column).
        integer_cols: set[int] = set(int(c) for c in np.nonzero(m.col_int)[0].tolist())

        # Sense characters per constraint row, decoded from m.sense_char.
        sense_chars = m.sense_char.tobytes().decode("ascii") if n_constraint_rows else ""

        # MPS coefficient formatting: %.17g preserves round-trip for
        # float64 across solvers.  Names emit verbatim — the caller is
        # responsible for whitespace-free names.
        def _fmt(v: float) -> str:
            return f"{float(v):.17g}"

        # Open in text mode with utf-8; a moderately large buffer cuts
        # syscall overhead on the very-large LP target.
        with open(path, "w", encoding="utf-8", buffering=1 << 20) as f:
            # NAME header.
            f.write(f"NAME          {name}\n")

            # OBJSENSE.
            f.write("OBJSENSE\n")
            f.write("    MAX\n" if self._obj_sense == "max" else "    MIN\n")

            # ROWS section.
            f.write("ROWS\n")
            f.write(" N  cost\n")
            for rid in range(n_constraint_rows):
                f.write(f" {sense_chars[rid]}  {rn(rid)}\n")

            # COLUMNS section — walk CSC column-by-column and write EVERY
            # column, in col_id order.  For each column j, emit the
            # objective entry (if present) first then the constraint
            # coefficients in row order; an empty column gets one
            # explicit ``cost 0`` entry so its position is kept.
            f.write("COLUMNS\n")
            in_integer = False
            int_marker_id = 0
            col_ptr = m.col_ptr
            row_idx = m.row_idx
            val = m.val
            col_obj = m.col_obj
            for j in range(n_cols):
                start = int(col_ptr[j])
                end = int(col_ptr[j + 1])
                obj_v = float(col_obj[j])
                obj_nz = obj_v != 0.0 and math.isfinite(obj_v)
                # Integer-marker flip at column boundary.
                is_int = j in integer_cols
                if is_int and not in_integer:
                    int_marker_id += 1
                    f.write("    MARKER                 'MARKER'                 'INTORG'\n")
                    in_integer = True
                elif (not is_int) and in_integer:
                    f.write("    MARKER                 'MARKER'                 'INTEND'\n")
                    in_integer = False
                cname = cn(j)
                if obj_nz:
                    f.write(f"    {cname}  cost  {_fmt(obj_v)}\n")
                elif start == end:
                    # Empty column (no matrix entry, no objective
                    # coefficient): still declare it here with an
                    # explicit zero cost.  A column that appears only in
                    # BOUNDS (or nowhere) is moved to the end or dropped
                    # by MPS readers such as HiGHS, which shifts every
                    # later column's position (and loses an integer
                    # column's integrality).  Columns with matrix
                    # entries but zero cost need no cost line.
                    f.write(f"    {cname}  cost  0\n")
                # Matrix entries — row_idx is 0-based over constraint
                # rows; MPS row name is rn(rid).
                for k in range(start, end):
                    r = int(row_idx[k])
                    f.write(f"    {cname}  {rn(r)}  {_fmt(val[k])}\n")
            if in_integer:
                f.write("    MARKER                 'MARKER'                 'INTEND'\n")
                in_integer = False

            if profile:
                _emit("columns_emitted")

            # RHS section — one entry per constraint row that has a
            # finite non-zero rhs.  For L sense the rhs lives in ub;
            # for G in lb; for E both are equal so either works.
            f.write("RHS\n")
            if n_constraint_rows:
                # Pick the finite side as rhs.  np.where short-circuits
                # the inf masking on the two halves.
                lb = m.row_lb
                ub = m.row_ub
                lb_fin = np.isfinite(lb)
                # Prefer ub for L (lb=-inf), lb for G (ub=+inf), and lb
                # for E (lb==ub).  Equivalent: pick lb if finite, else ub.
                rhs_arr = np.where(lb_fin, lb, ub)
                nz = np.nonzero(np.isfinite(rhs_arr) & (rhs_arr != 0.0))[0]
                for rid in nz.tolist():
                    f.write(f"    rhs  {rn(rid)}  {_fmt(rhs_arr[rid])}\n")

            if profile:
                _emit("rhs_emitted")

            # BOUNDS section — per-variable-family scalar bounds.  Emit
            # only when the column deviates from the MPS default
            # ``[0, +inf]``.  Walks ``self._vars`` (not ``m.col_lb`` /
            # ``m.col_ub``) to preserve the per-family bound-shape
            # classification — every column in a family shares the
            # same lo/hi, so per-family is the natural grouping.  The
            # values come from ``Var.lower`` / ``Var.upper`` which
            # ``apply_layer2`` mutates in place; ``m.col_lb`` /
            # ``m.col_ub`` are built from those same values (see
            # _build_canonical_matrix pass 5), so the BOUNDS section is
            # bit-for-bit identical to the pre-B1 output.
            #
            # Families with per-element (array) bounds — see
            # :meth:`Problem.add_var` — cannot share one classification,
            # so they take the per-column branch below, which applies
            # the SAME bound-shape ladder column by column (a column
            # whose bounds equal a scalar family's gets the identical
            # lines).  Scalar families keep the per-family fast path.
            f.write("BOUNDS\n")
            for v in self._vars.values():
                if v.has_elementwise_bounds:
                    ids = v.frame["col_id"].to_numpy()
                    n_v = ids.size
                    lo_arr = np.broadcast_to(np.asarray(v.col_lower(), dtype=np.float64), (n_v,))
                    hi_arr = np.broadcast_to(np.asarray(v.col_upper(), dtype=np.float64), (n_v,))
                    for cid, lo, hi in zip(ids.tolist(), lo_arr.tolist(), hi_arr.tolist()):
                        f.write(_mps_col_bound_lines(cn(int(cid)), lo, hi, _fmt, v.integer))
                    continue
                lo = float(v.lower)
                hi = float(v.upper)
                if math.isfinite(lo) and lo == 0.0 and math.isinf(hi) and hi > 0:
                    # MPS default [0, +inf] -- except for an integer column, which readers
                    # (HiGHS, CPLEX) take as binary [0, 1] without a bound line.
                    if v.integer:
                        for cid in v.frame["col_id"].to_numpy().tolist():
                            f.write(f" PL bnd  {cn(int(cid))}\n")
                    continue
                ids = v.frame["col_id"].to_numpy()
                if math.isinf(lo) and lo < 0 and math.isinf(hi) and hi > 0:
                    for cid in ids.tolist():
                        f.write(f" FR bnd  {cn(int(cid))}\n")
                elif math.isinf(lo) and lo < 0 and math.isfinite(hi):
                    for cid in ids.tolist():
                        nm = cn(int(cid))
                        f.write(f" MI bnd  {nm}\n")
                        f.write(f" UP bnd  {nm}  {_fmt(hi)}\n")
                elif math.isfinite(lo) and math.isinf(hi) and hi > 0:
                    if lo != 0.0:
                        for cid in ids.tolist():
                            f.write(f" LO bnd  {cn(int(cid))}  {_fmt(lo)}\n")
                elif math.isfinite(lo) and math.isfinite(hi):
                    for cid in ids.tolist():
                        nm = cn(int(cid))
                        f.write(f" LO bnd  {nm}  {_fmt(lo)}\n")
                        f.write(f" UP bnd  {nm}  {_fmt(hi)}\n")
                else:
                    for cid in ids.tolist():
                        nm = cn(int(cid))
                        if math.isfinite(lo):
                            f.write(f" LO bnd  {nm}  {_fmt(lo)}\n")
                        if math.isfinite(hi):
                            f.write(f" UP bnd  {nm}  {_fmt(hi)}\n")

            f.write("ENDATA\n")

        if profile:
            _emit("bounds_emitted")

        if release:
            self._release_python_lp_inputs()

        if profile:
            _emit("exit")
        return hook_options

    # ------------------------------------------------------------------
    # Shared non-streaming LP-array builder
    #
    # Historically also fed :meth:`peek_lp_ranges` (removed in 1.3.0;
    # callers now read ``Solution.streamed_lp_ranges`` populated during
    # the streaming solve).  Retained for the non-streaming
    # ``solve(streaming=False)`` benchmark path through
    # :mod:`polar_high.solvers`.
    def _build_lp_arrays(
        self,
    ) -> tuple[
        np.ndarray,  # col_lb_h
        np.ndarray,  # col_ub_h
        np.ndarray,  # row_lb_h
        np.ndarray,  # row_ub_h
        np.ndarray,  # sorted_v (matrix values, CSC order)
        np.ndarray,  # sorted_r (row indices, CSC order)
        np.ndarray,  # starts (CSC column starts)
        list[str],  # row_names
        int,  # n_rows
    ]:
        """Build the per-row + matrix arrays for the non-streaming path.

        Stage B2: this function now delegates to :meth:`canonicalise` for
        the family-walk + dedup + CSC build (which bakes in Layer 2 side
        vectors per D8).  The pre-B2 body — per-family LHS collect, RHS
        Param resolve, Stage A multiply-at-emit, global dedup + sort —
        has been moved into :meth:`_build_canonical_matrix`.

        Returns
        -------
        tuple of numpy arrays + list[str] + int
            ``(col_lb_h, col_ub_h, row_lb_h, row_ub_h, sorted_v, sorted_r,
            starts, row_names, n_rows)``.  The bound arrays use HiGHS'
            ``kHighsInf`` sentinel in place of ``np.inf`` so they're
            ready for ``HighsLp.row_lower_`` / ``row_upper_``.
        """
        m = self.canonicalise()

        # The canonical matrix stores ±inf for portability across solver
        # adapters; HiGHS specifically wants ``kHighsInf``, so substitute
        # at the boundary.
        inf = highspy.kHighsInf
        col_lb_h = np.where(m.col_lb == -np.inf, -inf, m.col_lb).astype(np.float64, copy=False)
        col_ub_h = np.where(m.col_ub == np.inf, inf, m.col_ub).astype(np.float64, copy=False)
        row_lb_h = np.where(m.row_lb == -np.inf, -inf, m.row_lb).astype(np.float64, copy=False)
        row_ub_h = np.where(m.row_ub == np.inf, inf, m.row_ub).astype(np.float64, copy=False)

        return (
            col_lb_h,
            col_ub_h,
            row_lb_h,
            row_ub_h,
            m.val,
            m.row_idx,
            m.col_ptr,
            m.row_names,
            m.n_rows,
        )

    # ------------------------------------------------------------------
    # Streaming variant: opt-in alternative to the passModel fast path.
    #
    # Sets up columns once, then for each constraint family in
    # ``self._cstrs`` builds that family's COO contribution, converts to
    # row-CSR, and feeds it to HiGHS via ``addRows``.  The family's local
    # arrays go out of scope at the end of each iteration so peak
    # memory is bounded by one family's COO + the running HiGHS LP.
    #
    # Numerically identical to the passModel path: same primal, same
    # duals (HiGHS row indexing continues monotonically across
    # ``addRows`` calls so per-family ``base_row`` is preserved), same
    # objective value.  The lazy plans on each ``_Term`` survive
    # untouched so re-solves and ``WarmProblem`` stay valid.
    def _solve_streaming(
        self,
        *,
        options: dict | None,
        keep_solver: bool,
        save_memory: bool = False,
        _mps_out_path: str | None = None,
        _build_only: bool = False,
        tmp_dir: str | os.PathLike | None = None,
        highs_names: str = "always",
        pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None] | None = None,
    ) -> Solution | dict[str, Any]:
        _sp_emit, _sp_on = _make_solve_profile_emitter()
        # The save_memory round trip writes the MPS through HiGHS and reads
        # the names back from it, so names always go to HiGHS there.
        names_mode = "always" if (save_memory or _build_only) else _check_highs_names(highs_names)
        # Small-coefficient cutoff threshold (0.0 ⇒ OFF).  Read once here
        # so every per-family floor below shares the same value.
        _coef_zero_thr = float(getattr(self, "coef_zero_threshold", 0.0) or 0.0)
        if _sp_on:
            _sp_emit(
                "enter",
                n_vars=len(self._vars),
                n_cstrs=len(self._cstrs),
                n_obj_terms=len(self._obj_terms),
                save_memory=int(save_memory),
                keep_solver=int(keep_solver),
            )
        # Build the per-column arrays inside this frame (rather than in
        # the public ``solve`` caller) so they die at the end of the
        # streaming solve rather than living through ``HiGHS.run()`` on
        # the outer stack.  The contents are identical to what
        # :class:`LpView` materialises for the non-streaming path; the
        # two builders diverge only on which downstream sink they feed
        # (``addCols`` vs ``HighsLp`` slots).
        n_cols = self._next_col
        col_lb = np.zeros(n_cols, dtype=np.float64)
        col_ub = np.full(n_cols, np.inf, dtype=np.float64)
        col_obj = np.zeros(n_cols, dtype=np.float64)
        col_int = np.zeros(n_cols, dtype=np.int8)  # 1 = integer column
        col_names: list[str] = [None] * n_cols  # type: ignore[list-item]
        if _sp_on:
            _sp_emit("col_arrays_alloc", n_cols=n_cols)

        for v in self._vars.values():
            ids = v.frame["col_id"].to_numpy()
            col_lb[ids] = v.col_lower()
            col_ub[ids] = v.col_upper()
            if v.integer:
                col_int[ids] = 1
            if v.dims:
                # Build the formatted "name[tag]" strings inside polars in
                # one expression, then a single .to_list() — avoids the
                # per-row Python f-string formatting loop.
                tagged = (
                    v.frame.select(
                        pl.format(
                            "{}[{}]",
                            pl.lit(v.name),
                            pl.concat_str(
                                [pl.col(d).cast(pl.String) for d in v.dims], separator=","
                            ),
                        ).alias("__name")
                    )
                )["__name"].to_list()
                # ids is a 1-D int64 numpy array — Python int conversion is
                # cheap; loop body has zero arithmetic now.
                ids_list = ids.tolist()
                for cid, nm in zip(ids_list, tagged):
                    col_names[cid] = nm
            else:
                cid0 = int(ids[0])
                col_names[cid0] = v.name

        if _sp_on:
            _sp_emit("var_loop_done", n_cols=n_cols)

        # objective — scatter-add via np.add.at (one numpy op per term,
        # no per-nonzero Python iteration).  np.add.at handles the rare
        # case where a term frame contains duplicate col_ids correctly.
        # NOTE: materialize each term into a *local* DataFrame and let it
        # drop at the end of the iteration — we deliberately do NOT
        # populate any cache on _Term, so the eager frame is released
        # once the COO contribution is built.  WarmProblem and any
        # subsequent solve re-collect from the surviving lazy plan.
        # Layer 2 col-factor (off ⇒ no-op).  Objective gets col_factor
        # only — there is no row_factor entry for the cost row.
        _cf_obj = self._layer2_col_factor
        _obj_rel_on = float(self.obj_coef_zero_rel_threshold or 0.0) > 0.0
        _obj_ref = 0.0
        for t in self._obj_terms:
            # Defensive bake-before-consume (see _build_canonical_matrix
            # objective loop) — Sum(over=None) already bakes both slots.
            _obj_lazy, _ = _apply_deferred_wheres(
                t.lazy, t.dims, t.where_frames, t.where_map_frames
            )
            f = collect_in_join_order(_obj_lazy)
            cids = f["col_id"].to_numpy()
            vals = f["coef"].to_numpy()
            if _obj_rel_on:
                _obj_ref = _abs_finite_max(vals, _obj_ref)
            if _cf_obj is not None:
                vals = vals * _cf_obj[cids]
            np.add.at(col_obj, cids, vals)
            del f
        col_obj = self._floor_objective(col_obj, _obj_ref, _cf_obj)

        if _sp_on:
            _sp_emit("obj_terms_collected", n_obj_terms=len(self._obj_terms))

        inf = highspy.kHighsInf

        # Translate +/-inf in the column bounds to HiGHS's sentinel.
        col_lb_h = np.where(col_lb == -np.inf, -inf, col_lb).astype(np.float64, copy=False)
        col_ub_h = np.where(col_ub == np.inf, inf, col_ub).astype(np.float64, copy=False)
        col_obj_h = col_obj.astype(np.float64, copy=False)

        if _sp_on:
            _sp_emit("col_bounds_translated", n_cols=n_cols)

        h = highspy.Highs()
        if _sp_on:
            _sp_emit("highs_constructed")

        # Apply solver options BEFORE any model state is established —
        # mirrors the non-streaming path (``presolve`` and friends must
        # be set before HiGHS sees the LP to take effect on run()).
        # Objective-valued options are mapped to HiGHS' units here, once, in
        # a new dict (the stored options keep the caller's values, so a
        # re-solve translates them afresh); the save_memory re-apply below
        # reuses this dict.
        opts = _highs_objective_options(
            self, options if options is not None else self._solver_options
        )
        # HiGHS lazily initialises a process-global thread scheduler on
        # the first Highs construction with whatever ``threads`` default
        # is in force (typically ``getRunningHardwareThreads()`` =
        # however many cores the box has).  Setting ``threads`` to a
        # different value AFTER that point fails with "global scheduler
        # has already been initialized to use N threads".  If the
        # caller has passed an explicit ``threads`` (or ``parallel`` —
        # the same scheduler is consulted for parallel-on dispatch),
        # tear the global down BEFORE the option loop so the new value
        # takes effect.  ``resetGlobalScheduler(False)`` is a safe no-op
        # when no scheduler is active.
        _wants_threads = opts is not None and ("threads" in opts or "parallel" in opts)
        if _wants_threads:
            try:
                h.resetGlobalScheduler(False)
            except Exception:
                pass
        if opts:
            import warnings

            ok_status = getattr(highspy.HighsStatus, "kOk", None)
            for key, val in opts.items():
                try:
                    status = h.setOptionValue(key, val)
                except Exception as exc:
                    warnings.warn(
                        f"HiGHS rejected option {key}={val!r}: {exc}",
                        stacklevel=2,
                    )
                    continue
                if ok_status is not None and status != ok_status:
                    warnings.warn(
                        f"HiGHS rejected option {key}={val!r} (status={status!r})",
                        stacklevel=2,
                    )

        if _sp_on:
            _sp_emit(
                "options_applied",
                n_opts=(len(opts) if opts else 0),
            )

        # Route HiGHS' log through Python ``sys.stdout`` now — BEFORE any
        # model op (the version banner is emitted on HiGHS' first log call,
        # which can precede ``run()``), so the whole log is captured under
        # Jupyter / Spine-Toolbox on Windows where fd 1 is not forwarded.
        route_highs_log_to_stdout(h)

        # Objective sense up front; column data comes next.  The objective
        # constant (``add_obj_constant``) is NOT passed to HiGHS: HiGHS does
        # not scale it with ``user_objective_scale``, which corrupts its MIP
        # bounds and gap.  It is added to the reported objective instead.
        h.changeObjectiveSense(
            highspy.ObjSense.kMaximize if self._obj_sense == "max" else highspy.ObjSense.kMinimize
        )

        if _sp_on:
            _sp_emit("obj_meta_set")

        # Add all columns in one shot — no nonzeros yet (rows arrive
        # afterwards via addRows).  highspy expects int32 for
        # start/index even when num_new_nz == 0.
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_f64 = np.zeros(0, dtype=np.float64)
        h.addCols(
            int(n_cols),
            col_obj_h,
            col_lb_h,
            col_ub_h,
            0,
            empty_i32,
            empty_i32,
            empty_f64,
        )

        if _sp_on:
            _sp_emit("add_cols_done", n_cols=n_cols)

        # Integrality — same vectorized HighsVarType lookup as the
        # passModel path; only set when at least one column is integer.
        if col_int.any():
            kCont = int(highspy.HighsVarType.kContinuous)
            kInt = int(highspy.HighsVarType.kInteger)
            integ_arr = np.where(col_int, kInt, kCont).astype(np.uint8)
            all_idx = np.arange(n_cols, dtype=np.int32)
            h.changeColsIntegrality(int(n_cols), all_idx, integ_arr)

        if _sp_on:
            _sp_emit("integrality_set", n_int_cols=int(col_int.sum()))

        # Column names — passColName is per-item but cheap.  Unless
        # ``highs_names="always"``, they wait for the decision before run().
        def _pass_col_names(h: highspy.Highs) -> None:
            for i, nm in enumerate(col_names):
                if nm is not None:
                    h.passColName(i, nm)

        if names_mode == "always":
            _pass_col_names(h)
            if _sp_on:
                _sp_emit("col_names_passed", n_cols=n_cols)

        # Under save_memory, HiGHS now owns the canonical name
        # storage, so we can drop the Python-side list.  At N=3000 dense
        # this is 18 M PyUnicode objects (~1.1 GB).  Cost: the returned
        # Solution.col_names becomes empty and Solution.constraint_dual()
        # won't find named columns — same trade as releasing the LP
        # source-of-truth.
        if save_memory:
            col_names = []

        # Stream-time LP-range accumulation.  Cost is a handful of O(n)
        # numpy scans on arrays we already build (per-family for matrix
        # / row_bound, once here for cost / col_bound), so peak memory
        # is unchanged.  Exposed on the returned :class:`Solution` as
        # ``streamed_lp_ranges`` for caller diagnostics — and consumed
        # by :mod:`polar_high.autoscale` to drive Layer 1 detection and
        # Layer 3 ``user_*_scale`` recommendation.
        _r_matrix_lo, _r_matrix_hi = math.inf, 0.0
        _r_row_lo, _r_row_hi = math.inf, 0.0
        _r_cost_lo, _r_cost_hi = _running_finite_nonzero_min_max(col_obj_h, math.inf, 0.0)
        # col bounds: drop the HiGHS infinity sentinel as well as zeros
        # (zeros aren't bounds in the scaling-decision sense).  Process
        # col_lb_h and col_ub_h separately — concatenating into a single
        # 2·n_cols array doubles the transient working set for no reason.
        _r_cb_lo, _r_cb_hi = _running_finite_nonzero_min_max(col_lb_h, math.inf, 0.0)
        _r_cb_lo, _r_cb_hi = _running_finite_nonzero_min_max(col_ub_h, _r_cb_lo, _r_cb_hi)

        # Scaling-check pools for ``pre_run_check`` (built only when one is
        # given): continuous-column bounds and row bounds, each reported
        # value paired with its model-unit magnitude.
        _guard = None
        if pre_run_check is not None:
            _guard = _StreamGuardPools(opts, col_int)
            _guard.fold_columns(col_lb, col_ub, self._layer2_col_factor)
            _guard.fold_costs(col_obj_h)

        # HiGHS has its own internal copies of the column bound / cost
        # arrays after addCols; we don't reference these locals again.
        # Releasing them now (~6·n_cols·8 bytes = ~864 MB at N=3000
        # dense for col_lb, col_ub, col_obj, col_lb_h, col_ub_h, col_obj_h
        # combined; ``col_obj_h`` may alias ``col_obj`` and ``col_lb_h``
        # / ``col_ub_h`` are fresh ``np.where`` outputs) lets the
        # steady-state RSS during the family loop and ``h.run()`` come
        # down accordingly.  Done now (rather than at the end of solve)
        # because we no longer hold these arrays on the outer caller
        # frame — the column build moved inside this method.
        # Retain the pre-sentinel-translation column bounds (with real
        # ``±inf`` for unbounded, so ``math.isfinite`` reads correctly in
        # the basis-legality sanitation) ONLY when a warm-start basis is
        # pending on the in-process path.  These get consumed by the
        # ``h.setBasis`` injection just before ``h.run()`` below; the
        # ``del`` unbinds the loop-local names but the arrays survive via
        # these references.  Zero cost on the cold path (guard short-
        # circuits) and on ``save_memory`` (warm-start is skipped there).
        _warm_col_lb = None
        _warm_col_ub = None
        if self._warm_basis is not None and not save_memory:
            _warm_col_lb = col_lb
            _warm_col_ub = col_ub
        # Same retention for the partial-primal-seed hook (Phase 3 Step 3a):
        # the seed clamps each scaled value to the target column's scaled
        # ``[lb, ub]`` so ``setSolution`` never trips its atomic
        # out-of-bounds reject.  Only needed when a seed is pending, no
        # basis is set (mutual exclusion — the basis wins), and we are on
        # the in-process path.  Zero cost otherwise (guard short-circuits).
        _seed_col_lb = None
        _seed_col_ub = None
        if self._primal_seed is not None and self._warm_basis is None and not save_memory:
            _seed_col_lb = col_lb
            _seed_col_ub = col_ub

        del col_lb_h, col_ub_h, col_obj_h
        del col_lb, col_ub, col_obj, col_int

        if _sp_on:
            _sp_emit("col_arrays_dropped")

        # Walk the constraint families one at a time.  For each family
        # we collect that family's term plans, build local COO arrays,
        # convert to row-CSR, and call addRows.  All locals fall out of
        # scope at iteration end.
        row_names: list[str] = []
        next_row = 0

        # For :meth:`Solution.dual`; taken before ``save_memory`` drops the families.
        cstr_index = self.cstr_index()
        for _fam_idx, (name, proto, over) in enumerate(self._cstrs):
            expr, sense, rhs = proto.expr, proto.sense, proto.rhs

            if over is None:
                row_count = 1
                row_index = pl.DataFrame({"_rid": [0]})
                axis_cols: list[str] = []
            else:
                row_count = over.height
                axis_cols = list(over.columns)
                row_index = over.with_columns(_rid=pl.int_range(0, over.height, dtype=pl.Int64))

            if _sp_on:
                _sp_emit(
                    "fam_start",
                    family=name,
                    family_idx=_fam_idx,
                    row_count=row_count,
                    term_count=len(expr.terms),
                )

            # base_row for this family is ``next_row``; HiGHS appends
            # rows in monotonic order via addRows, so per-family row
            # ranges are implicit — we just bump the counter.
            base_row = next_row
            next_row += row_count

            # rhs vector — Expr/Var on rhs gets moved to lhs as -terms.
            rhs_vec = np.zeros(row_count, dtype=np.float64)
            if isinstance(rhs, (int, float)):
                rhs_vec[:] = float(rhs)
            elif isinstance(rhs, Param):
                missing = [d for d in rhs.dims if d not in axis_cols]
                if missing:
                    raise ValueError(
                        f"constraint {name!r}: rhs Param has dim {missing} not in over={axis_cols}"
                    )
                on = list(rhs.dims)
                if on:
                    # Bound the peak RAM of multi-Param rhs products.
                    # rhs.lazy may be a chain of Param * Param * ... whose
                    # eager materialisation (``rhs.frame``) explodes
                    # intermediate join buffers by orders of magnitude
                    # vs the constraint's row_count (FlexTool's
                    # ``p_profile_value * p_process_existing_count *
                    # p_process_availability`` allocates ~30 GB for a
                    # constraint whose final row count is ~76k).
                    #
                    # Pre-prune via a semi-join against row_index's
                    # actual join keys, then collect through polars's
                    # streaming engine.  The semi-join gives the
                    # optimiser an explicit "keep only these keys" hint;
                    # the streaming engine bounds intermediate buffers
                    # while the upstream Param product runs.
                    ri_a, rf_a = _align_enum_join_keys(
                        row_index.lazy(),
                        rhs.lazy,
                        on,
                    )
                    # Build the semi-join key set from the ALIGNED row
                    # index so it shares the join-key dtypes with rf_a.
                    # Building from the un-aligned ``row_index.lazy()``
                    # raises a polars SchemaError on Enum mismatch when
                    # rhs.lazy carries a subset-aligned Enum on the join
                    # column (e.g. flextool's Lagrangian-region path).
                    keys_lazy = ri_a.select(on).unique()
                    rf_pruned = rf_a.join(keys_lazy, on=on, how="semi")
                    _plan = ri_a.join(rf_pruned, on=on, how="left")
                    j = collect_streaming_in_join_order(_plan)
                    if j.height != row_count:
                        dup_rids = (
                            j.group_by("_rid")
                            .agg(pl.len().alias("__n"))
                            .filter(pl.col("__n") > 1)
                            .sort("_rid")
                            .head(5)["_rid"]
                            .to_list()
                        )
                        sample = (
                            j.filter(pl.col("_rid").is_in(dup_rids))
                            .select(*on, "_rid", "value")
                            .head(10)
                        )
                        raise ValueError(
                            f"constraint {name!r}: rhs Param has duplicate keys on "
                            f"{on!r} — left join from row_index (rows={row_count}) "
                            f"produced {j.height} rows. Sample duplicates:\n{sample}"
                        )
                    rhs_vec = (
                        j.sort("_rid")["value"]
                        .fill_null(0.0)
                        .to_numpy()
                        .astype(np.float64, copy=False)
                    )
                else:
                    rhs_vec[:] = float(rhs.frame["value"][0])
            else:
                raise TypeError(f"constraint {name!r}: unsupported rhs type {type(rhs).__name__}")

            # Layer 2 row-factor on RHS (off ⇒ no-op).  base_row is
            # the 0-based absolute constraint row id; row_factor is
            # 0-indexed over constraints (HiGHS row index space starts
            # at 0 here — no cost row in the constraint space).
            _rhs_model = rhs_vec if _guard is not None else None
            if self._layer2_row_factor is not None and row_count:
                rhs_vec = rhs_vec * self._layer2_row_factor[base_row : base_row + row_count]

            if sense == "<=":
                row_lb = np.full(row_count, -inf, dtype=np.float64)
                row_ub = np.where(rhs_vec == np.inf, inf, rhs_vec).astype(np.float64, copy=False)
            elif sense == ">=":
                row_lb = np.where(rhs_vec == -np.inf, -inf, rhs_vec).astype(np.float64, copy=False)
                row_ub = np.full(row_count, inf, dtype=np.float64)
            elif sense == "==":
                rhs_h = np.where(rhs_vec == -np.inf, -inf, rhs_vec)
                rhs_h = np.where(rhs_h == np.inf, inf, rhs_h).astype(np.float64, copy=False)
                row_lb = rhs_h
                row_ub = rhs_h
            else:
                raise ValueError(f"sense must be '<=', '>=' or '=='; got {sense!r}")

            # Small-coefficient cutoff on the RHS (row bounds).  Floors
            # finite |bound| < threshold to 0.0; ±inf sentinels survive.
            # Scale-invariant: judge on the USER-space RHS by unscaling the
            # ``* row_factor`` bake (see _floor_small_coefs).
            if _coef_zero_thr > 0.0:
                _srf = self._layer2_row_factor
                _rb_uns = None if _srf is None else 1.0 / _srf[base_row : base_row + row_count]
                row_lb = _floor_small_coefs(row_lb, _coef_zero_thr, _rb_uns)
                row_ub = _floor_small_coefs(row_ub, _coef_zero_thr, _rb_uns)

            if _guard is not None:
                # One value per row (the side the sense bounds), as HiGHS
                # receives it after the small-coefficient cutoff.
                _guard.fold_rows(row_ub if sense == "<=" else row_lb, _rhs_model)
                del _rhs_model

            if _sp_on:
                _sp_emit(
                    "fam_rhs_built",
                    family=name,
                    family_idx=_fam_idx,
                    row_count=row_count,
                )

            # Row names — same polars-side formatting as the
            # non-streaming path; stash for later passRowName loop.
            if over is None:
                row_names.append(name)
            else:
                row_names.extend(
                    over.select(
                        pl.format(
                            "{}[{}]",
                            pl.lit(name),
                            pl.concat_str(
                                [pl.col(d).cast(pl.String) for d in axis_cols], separator=","
                            ),
                        ).alias("__rn")
                    )["__rn"].to_list()
                )

            # Build this family's COO contribution.  Each term yields
            # either a "dim" plan (joined to row_index) or a "scalar"
            # plan (tiled across row_count rows).  We collect_all per
            # family so polars can still parallelize within a family,
            # but the materialised frames go out of scope at the end of
            # this iteration.
            row_index_lf = row_index.lazy()
            term_plans: list[tuple] = []
            for _term_idx, term in enumerate(expr.terms):
                if term.dims:
                    missing = [d for d in term.dims if d not in axis_cols]
                    if missing:
                        raise ValueError(
                            f"constraint {name!r}: term has open dims {term.dims}, "
                            f"but constraint axes are {axis_cols}; aggregate "
                            f"{missing} via Sum() before adding."
                        )
                    on = [d for d in term.dims if d in axis_cols]
                    # Prefer LHS prune-down when the term carries a Var
                    # reference + Param-chain (>=2 atomics) — mirror of
                    # _build_canonical_matrix's LHS prune-down branch.
                    # Single-Param / Sum-collapsed terms (var_source is
                    # None) keep the original semi-join path verbatim.
                    _lhs_psrc = term.param_sources if isinstance(term.param_sources, list) else None
                    _use_lhs_prune = (
                        term.var_source is not None
                        and _lhs_psrc is not None
                        and len(_lhs_psrc) >= 2
                        and not _prune_down_disabled()
                    )
                    # Block-COO sibling arm — identical dispatch to the
                    # non-streaming site (_build_canonical_matrix): fires
                    # ONLY when the Problem declared dense_axes AND this
                    # non-Sum Var×Param chain matches the dense-suffix
                    # contract.  Default ON; POLAR_HIGH_DISABLE_BLOCK_COO=1
                    # is the off switch.  Bit-identical to the polars path;
                    # any shape it can't reproduce returns None and we fall
                    # through to prune-down / fallback unchanged.  The
                    # helper returns a collected (_rid, col_id, coef) frame
                    # whose ``_rid`` is family-local (it joined the local
                    # int-range ``row_index_lf``), exactly matching the
                    # ``rids_local = j["_rid"]`` consumed below; we wrap it
                    # ``.lazy()`` so it appends as ``("dim", plan)`` like
                    # every other streaming term and flows through
                    # ``_collect_one``.
                    _block_spec = None
                    if not _block_coo_disabled():
                        _block_spec = _block_coo_classify(term, axis_cols, on, self._dense_axes)
                    # See _build_canonical_matrix: a deferred map-effect
                    # Where cannot be carried by the block-COO seed —
                    # bake-before-block (route to prune / fallback) keeps
                    # the path byte-identical until Phase C-3.
                    if term.where_map_frames is not None:
                        _block_spec = None
                    _use_block_coo = _block_spec is not None
                    # Sum-block-COO sibling arm — identical dispatch to
                    # Site 1 (_build_canonical_matrix).  Fires on a
                    # ``Sum``-wrapped Var×Param chain (var_source cleared by
                    # Sum, SumBlockMeta recipe captured) when the Problem
                    # declared dense_axes AND the recipe matches the suffix
                    # contract.  Same off switch; mutually exclusive with the
                    # non-Sum arm (a Sum term has var_source=None ⇒
                    # _block_spec is already None).  The builder joins the
                    # family-local ``row_index_lf`` so its ``_rid`` is
                    # family-local — exactly matching ``rids_local =
                    # j["_rid"]`` consumed below.  Wrapped ``.lazy()`` so it
                    # appends as ``("dim", plan)`` like every other streaming
                    # term.  Anything the rebuild can't reduce
                    # bit-equivalently returns None / raises the fallback ⇒
                    # the term reads its reduced ``term.lazy`` verbatim.
                    _sum_block_spec = None
                    if not _use_block_coo and not _block_coo_disabled():
                        _sum_block_spec = _sum_block_coo_classify(
                            term, axis_cols, on, self._dense_axes
                        )
                    _use_sum_block_coo = _sum_block_spec is not None
                    if _use_block_coo:
                        _verify_dense_sorted(
                            term.var_source.frame,
                            _block_spec["non_dense_dims"],
                            _block_spec["dense_dims"],
                            getattr(term.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        plan = _build_block_coo_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            term.coef_scalar,
                            term.where_frames,
                            _block_spec,
                        )
                        if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                            _blk_wall = time.monotonic() - _t_blk0
                            _n_rows = int(plan.height)
                            _dense = _block_spec["dense_dims"]
                            _nb = _block_spec["dense_card"]
                            _avg = (_n_rows / _nb) if _nb else 0.0
                            sys.stderr.write(
                                f"[block_coo profile]\tphase=block_coo_term"
                                f"\tfamily={name}\tfamily_idx={_fam_idx}"
                                f"\tterm_idx={_term_idx}"
                                f"\tdense_dims={','.join(_dense)}"
                                f"\tn_blocks={_nb}"
                                f"\tavg_block_size={_avg:.2f}"
                                f"\twall_s={_blk_wall:.4f}\n"
                            )
                            sys.stderr.flush()
                        plan = plan.lazy()
                    elif _use_sum_block_coo:
                        # Verify the dense_axes sort contract on the
                        # RECIPE's Var (the seed block-COO slices) first.
                        _sm = term.sum_block_meta
                        _verify_dense_sorted(
                            _sm.var_source.frame,
                            _sum_block_spec["non_dense_dims"],
                            _sum_block_spec["dense_dims"],
                            getattr(_sm.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        try:
                            plan = _build_sum_block_coo_plan(
                                row_index_lf,
                                axis_cols,
                                _sm,
                                on,
                                _sum_block_spec,
                            )
                            _sum_block_fired = True
                        except _SumBlockCooFallback:
                            _sum_block_fired = False
                            plan = None
                        if _sum_block_fired:
                            if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                                _blk_wall = time.monotonic() - _t_blk0
                                _n_rows = int(plan.height)
                                _dense = _sum_block_spec["dense_dims"]
                                _nb = _sum_block_spec["dense_card"]
                                _avg = (_n_rows / _nb) if _nb else 0.0
                                sys.stderr.write(
                                    f"[block_coo profile]\tphase=block_coo_term"
                                    f"\tkind=sum\tphase_site=streaming"
                                    f"\tfamily={name}\tfamily_idx={_fam_idx}"
                                    f"\tterm_idx={_term_idx}"
                                    f"\tdense_dims={','.join(_dense)}"
                                    f"\tn_blocks={_nb}"
                                    f"\tavg_block_size={_avg:.2f}"
                                    f"\twall_s={_blk_wall:.4f}\n"
                                )
                                sys.stderr.flush()
                            plan = plan.lazy()
                        else:
                            # Reduced-``term.lazy`` fallback (identical to
                            # the final else arm): bake deferred filters,
                            # then the row_index semi-join + inner-join.
                            term_lazy_filtered, _ = _apply_deferred_wheres(
                                term.lazy, term.dims, term.where_frames, term.where_map_frames
                            )
                            rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                            keys_lazy = rl_a.select(on).unique()
                            tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                            plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                                "_rid", "col_id", "coef"
                            )
                    elif _use_lhs_prune:
                        plan = _build_lhs_pruned_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            coef_scalar=term.coef_scalar,
                            where_frames=term.where_frames,
                            where_map_frames=_rebuild_map_frames(term),
                        ).select("_rid", "col_id", "coef")
                        if _sp_on:
                            _sp_emit(
                                "family_term_pruned_down",
                                family=name,
                                family_idx=_fam_idx,
                                term_idx=_term_idx,
                                n_atomics=len(_lhs_psrc),
                            )
                    else:
                        # Bake any deferred Where filters before the
                        # semi-join — fallback path applies them since
                        # prune-down isn't firing here.  Pure-filter then
                        # map-effect (dim-extending).
                        term_lazy_filtered, _ = _apply_deferred_wheres(
                            term.lazy, term.dims, term.where_frames, term.where_map_frames
                        )
                        rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                        # Semi-join + streaming pattern, mirroring write_mps
                        # and _build_lp_arrays: prune the term plan against
                        # the row-index key set so polars can prune Param-
                        # product join chains rather than materialise a wide
                        # intermediate.  Same bug class on the LHS as RHS.
                        keys_lazy = rl_a.select(on).unique()
                        tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                        plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                            "_rid", "col_id", "coef"
                        )
                    term_plans.append(("dim", plan))
                else:
                    term_plans.append(("scalar", term.lazy.select("col_id", "coef")))

            fam_rows: list[np.ndarray] = []
            fam_cols: list[np.ndarray] = []
            fam_vals: list[np.ndarray] = []
            if term_plans:
                # Collect one term at a time with the streaming engine
                # to bound peak memory; per-term semi-join above is the
                # prerequisite that lets streaming actually prune.
                # Triple fallback for older polars / unsupported plans.
                def _collect_one(p: pl.LazyFrame) -> pl.DataFrame:
                    return collect_streaming_in_join_order(p)

                # Layer 2 side-vector multiplication (off ⇒ no-op).
                # fam_rows/cols use _local_ (0..row_count) row ids
                # within the family; row_factor is indexed by the
                # absolute constraint row id ``base_row + local``.
                _rf = self._layer2_row_factor
                _cf = self._layer2_col_factor
                collected = [_collect_one(p) for _, p in term_plans]
                for (kind, _), j in zip(term_plans, collected):
                    if kind == "dim":
                        if j.height == 0:
                            continue
                        rids_local = j["_rid"].to_numpy().astype(np.int64, copy=False)
                        cids = j["col_id"].to_numpy().astype(np.int64, copy=False)
                        vals = j["coef"].to_numpy().astype(np.float64, copy=False)
                        if _rf is not None:
                            vals = vals * _rf[base_row + rids_local]
                        if _cf is not None:
                            vals = vals * _cf[cids]
                        fam_rows.append(rids_local)
                        fam_cols.append(cids)
                        fam_vals.append(vals)
                    else:  # scalar — tile across the row_count rows
                        cids = j["col_id"].to_numpy().astype(np.int64, copy=False)
                        vals = j["coef"].to_numpy().astype(np.float64, copy=False)
                        if cids.size == 0:
                            continue
                        tiled_rows = np.repeat(np.arange(row_count, dtype=np.int64), cids.size)
                        tiled_cols = np.tile(cids, row_count)
                        tiled_vals = np.tile(vals, row_count)
                        if _rf is not None:
                            tiled_vals = tiled_vals * _rf[base_row + tiled_rows]
                        if _cf is not None:
                            tiled_vals = tiled_vals * _cf[tiled_cols]
                        fam_rows.append(tiled_rows)
                        fam_cols.append(tiled_cols)
                        fam_vals.append(tiled_vals)
                del collected

            if _sp_on:
                _sp_emit(
                    "fam_lhs_collected",
                    family=name,
                    family_idx=_fam_idx,
                    term_count=len(term_plans),
                    n_chunks=len(fam_rows),
                )

            if fam_rows:
                fr = np.concatenate(fam_rows)
                fc = np.concatenate(fam_cols)
                fv = np.concatenate(fam_vals)
                # Sum coefs for duplicate (row, col) pairs within the
                # family — same dedup the passModel path does globally.
                fr, fc, fv = _dedup_sum_coo(fr, fc, fv)
            else:
                fr = np.zeros(0, dtype=np.int64)
                fc = np.zeros(0, dtype=np.int64)
                fv = np.zeros(0, dtype=np.float64)

            if _sp_on:
                _sp_emit(
                    "fam_dedup_done",
                    family=name,
                    family_idx=_fam_idx,
                    nnz=int(fr.size),
                )

            # Convert COO → row-CSR.  HiGHS expects int32 for both
            # ``start`` and ``index`` arrays in addRows; nnz per family
            # is bounded by row_count * cols-per-row, so int32 is
            # always sufficient (and matches the int32 fast path the
            # non-streaming branch already uses globally for nnz <
            # 2**31).
            nnz = int(fr.size)
            if nnz:
                order = np.argsort(fr, kind="stable")
                sorted_r = fr[order]
                idx32 = fc[order].astype(np.int32)
                val64 = fv[order]
                # Small-coefficient cutoff on the LHS matrix coefficients.
                # Replaces |coef| < threshold with 0.0; keeps the entry
                # (structure/determinism preserved).  Scale-invariant:
                # ``sorted_r`` is the family-local row, so the absolute row
                # is ``base_row + sorted_r``; ``idx32`` is the absolute col.
                if _coef_zero_thr > 0.0:
                    _sm_uns = _layer2_matrix_unscale(
                        (base_row + sorted_r),
                        idx32,
                        self._layer2_row_factor,
                        self._layer2_col_factor,
                    )
                    val64 = _floor_small_coefs(val64, _coef_zero_thr, _sm_uns)
                starts = np.zeros(row_count + 1, dtype=np.int32)
                # bincount of row indices → counts per row, then cumsum
                counts = np.bincount(sorted_r.astype(np.int64), minlength=row_count)
                starts[1:] = np.cumsum(counts).astype(np.int32)
            else:
                idx32 = np.zeros(0, dtype=np.int32)
                val64 = np.zeros(0, dtype=np.float64)
                starts = np.zeros(row_count + 1, dtype=np.int32)

            if _sp_on:
                _sp_emit(
                    "fam_csr_built",
                    family=name,
                    family_idx=_fam_idx,
                    row_count=row_count,
                    nnz=nnz,
                )

            # addRows expects ``start`` of length num_new_row (no
            # trailing entry) — slice off the last cumulative count.
            h.addRows(
                int(row_count),
                row_lb,
                row_ub,
                int(nnz),
                starts[:row_count],
                idx32,
                val64,
            )

            if _sp_on:
                _sp_emit(
                    "fam_addRows_done",
                    family=name,
                    family_idx=_fam_idx,
                    row_count=row_count,
                    nnz=nnz,
                )

            # Update stream-time LP ranges from this family's arrays.
            # Process row_lb / row_ub separately (no concat copy).
            _r_matrix_lo, _r_matrix_hi = _running_finite_nonzero_min_max(
                val64,
                _r_matrix_lo,
                _r_matrix_hi,
            )
            if _guard is not None:
                _guard.fold_matrix(idx32, val64)
            _r_row_lo, _r_row_hi = _running_finite_nonzero_min_max(
                row_lb,
                _r_row_lo,
                _r_row_hi,
            )
            _r_row_lo, _r_row_hi = _running_finite_nonzero_min_max(
                row_ub,
                _r_row_lo,
                _r_row_hi,
            )

            # Track row range so dual lookup keeps working.  We don't
            # populate Problem-level metadata (Problem doesn't carry
            # _cstr_meta — that's a WarmProblem field), so this is
            # purely a local consistency check; the lazy plans on
            # _Term survive untouched.
            del term_plans, fam_rows, fam_cols, fam_vals, fr, fc, fv, idx32, val64, starts

        n_rows = next_row

        if _sp_on:
            _sp_emit("all_fams_done", n_rows=n_rows, n_fams=len(self._cstrs))

        # Materialise the four LP-range tuples (matrix / cost / col_bound /
        # row_bound) for :attr:`Solution.streamed_lp_ranges` — no per-key
        # ``_smallest`` / ``_largest`` lists, since they'd require name
        # lookup off CSC arrays we don't keep here.  ``None`` for an empty
        # category — detected by the still-zero ``_hi`` sentinel.
        def _pack(lo: float, hi: float) -> tuple[float, float] | None:
            if hi == 0.0:
                return None
            return (lo, hi)

        streamed_lp_ranges: dict[str, Any] = {
            "matrix": _pack(_r_matrix_lo, _r_matrix_hi),
            "cost": _pack(_r_cost_lo, _r_cost_hi),
            "col_bound": _pack(_r_cb_lo, _r_cb_hi),
            "row_bound": _pack(_r_row_lo, _r_row_hi),
        }
        if _guard is not None:
            streamed_lp_ranges.update(_guard.fields())
            del _guard

        # Row names — pass after all rows are added.  HiGHS row indices
        # are monotonic across addRows calls, so the global ``i`` here
        # matches the row index inside HiGHS.
        #
        # HiGHS' pybind11 binding requires ``str`` for passRowName; the
        # caller may pass ``None`` for rows without an explicit name
        # (e.g. internal slack constraints emitted by FlexTool's
        # ``_derived_block`` pipeline).  Fall back to a synthetic
        # ``row_<idx>`` name so diagnostics still work and the API
        # contract is satisfied.  The right long-term fix is for the
        # caller to assign a name to every row before solving.
        def _pass_row_names(h: highspy.Highs) -> None:
            for i, nm in enumerate(row_names):
                h.passRowName(i, nm if nm is not None else f"row_{i}")

        if names_mode == "always":
            _pass_row_names(h)
            if _sp_on:
                _sp_emit("row_names_passed", n_rows=n_rows)

        # Same logic as col_names above — HiGHS now owns the row name
        # storage; the Python list is ~1.1 GB of redundant strings at
        # N=3000 dense.
        if save_memory:
            row_names = []

        # Drop polar-high's polars/numpy LP source-of-truth before
        # handing off to HiGHS.  HiGHS already holds its own copy of
        # columns + rows; the lazy plans on ``_Term``, the rhs Param
        # frames on ``_CstrProto``, and the constraint family lists are
        # all redundant from here on.  Used to make peak RSS during
        # ``h.run()`` comparable to solvers that serialise to disk and
        # free their Python-side copy (e.g. linopy's ``io_api="lp"``).
        # See :meth:`_release_python_lp_inputs` for the contract.
        if save_memory:
            self._release_python_lp_inputs()
            if _sp_on:
                _sp_emit("release_python_lp_inputs_done")

            # HiGHS allocator round-trip via disk.  Even after every
            # polar-side reference is dropped, the C++ Highs instance
            # holds ~5 GB of slack on a N=3000 dense LP: the streaming
            # ``addRows`` path grows internal vectors incrementally, and
            # the resulting allocator high-water mark sits ~5 GB above
            # what ``readModel`` (which sizes everything once up front
            # from the MPS header) ends up using.  Writing the LP out,
            # tearing the original Highs down, asking glibc to release
            # heap arenas back to the OS, and reading the LP back into a
            # fresh Highs collapses that slack — at the cost of MPS file
            # I/O (~+90 s at N=3000 dense).  The trade is the whole
            # point of save_memory=True: lowest peak RSS, one shot.
            #
            # ``_mps_out_path`` / ``_build_only`` (private, used by
            # :meth:`build_only`): when ``_mps_out_path`` is set, write
            # to the caller's path instead of a temp file, and after the
            # drop+malloc_trim return ``None`` so the caller can drive
            # an external solver (e.g. a subprocess HiGHS).  The Problem
            # ends up in ``_released`` state — same contract as save_memory.
            if _build_only and _mps_out_path is None:
                raise ValueError(
                    "_build_only=True requires _mps_out_path to be set",
                )
            _caller_owns_mps = _mps_out_path is not None
            _build_only_options: dict[str, Any] = {}
            mps_path = (
                _mps_out_path
                if _mps_out_path is not None
                else tempfile.NamedTemporaryFile(suffix=".mps", delete=False, dir=tmp_dir).name
            )
            try:
                # Silence HiGHS' own "Writing the model to ..." /
                # "Reading the model from ..." chatter so benchmark
                # stdout stays clean.  We restore output_flag on the
                # fresh Highs from the caller's effective options dict
                # (re-applied below), so the user's preference wins.
                if _build_only and pre_run_check is not None:
                    # The caller runs the solve from the MPS file, which
                    # carries no options: hand back what the hook set.
                    _build_only_options = _call_pre_run_check(
                        pre_run_check, streamed_lp_ranges, h, track_changes=True
                    )
                try:
                    h.setOptionValue("output_flag", False)
                except Exception:
                    pass
                h.writeModel(mps_path)
                if _sp_on:
                    _sp_emit("savemem_writeModel_done", mps_path=mps_path)
                h.clearModel()
                del h
                if _sp_on:
                    _sp_emit("savemem_highs_cleared")
                # Best-effort allocator release: glibc's malloc holds
                # freed arenas on its free-list by default; trim hands
                # them back to the OS so RSS actually drops.  Linux-
                # only (libc.so.6); skip silently elsewhere.
                if sys.platform.startswith("linux"):
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

                # External-solve handoff: the caller takes it from here
                # (typically by spawning a subprocess HiGHS on
                # ``_mps_out_path``).  Skip the in-process
                # readModel + run + Solution-build steps below.  The
                # caller is expected to construct its own Solution from
                # the external solver's output arrays + ``self._vars``.
                if _build_only:
                    return _build_only_options

                h = highspy.Highs()
                # See the addCols-time block above — same rationale:
                # tear the global scheduler down before re-applying
                # ``threads`` / ``parallel`` on the fresh Highs.
                if opts and ("threads" in opts or "parallel" in opts):
                    try:
                        h.resetGlobalScheduler(False)
                    except Exception:
                        pass
                # Re-apply the same solver options that were set on the
                # original Highs — they live on the C++ instance, not
                # on the MPS file, so the fresh Highs would otherwise
                # run with defaults.  ``opts`` is the effective dict
                # (per-call ``options`` overrides ``self._solver_options``;
                # see addCols-time block above).
                if opts:
                    import warnings as _warnings

                    _ok = getattr(highspy.HighsStatus, "kOk", None)
                    for _k, _v in opts.items():
                        try:
                            _st = h.setOptionValue(_k, _v)
                        except Exception as _exc:
                            _warnings.warn(
                                f"HiGHS rejected option {_k}={_v!r} on "
                                f"save_memory round-trip: {_exc}",
                                stacklevel=2,
                            )
                            continue
                        if _ok is not None and _st != _ok:
                            _warnings.warn(
                                f"HiGHS rejected option {_k}={_v!r} on "
                                f"save_memory round-trip (status={_st!r})",
                                stacklevel=2,
                            )
                # Mute readModel chatter on the fresh Highs too — the
                # caller's output_flag preference (if any) is already
                # in ``opts`` and got re-applied above.
                if not (opts and "output_flag" in opts):
                    try:
                        h.setOptionValue("output_flag", False)
                    except Exception:
                        pass
                h.readModel(mps_path)
                if _sp_on:
                    _sp_emit("savemem_readModel_done", mps_path=mps_path)
                # Restore the user's requested output_flag for run().
                if not (opts and "output_flag" in opts):
                    try:
                        h.setOptionValue("output_flag", True)
                    except Exception:
                        pass
            finally:
                # The caller-supplied MPS path (build_only / external
                # solve) is the caller's responsibility — they need it
                # to drive the subprocess.  Only sweep the temp file
                # we allocated ourselves.
                if not _caller_owns_mps and os.path.exists(mps_path):
                    os.unlink(mps_path)

        if _sp_on:
            _sp_emit("before_highs_run", n_rows=n_rows, n_cols=n_cols)

        # ------------------------------------------------------------------
        # Warm-start basis injection (spec §4.1, streaming in-process arm).
        #
        # Runs ONLY when a carrier was recorded via ``set_named_basis`` and
        # this is the in-process path (``not save_memory``).  Under
        # ``save_memory`` the LP has been round-tripped through an MPS file
        # into a freshly-constructed ``h`` (see the block above), which
        # discards any basis set on the original handle and may sanitize
        # names — so warm-start there is deferred to Phase 2's subprocess
        # arm; we log the skip and proceed cold.
        #
        # A warm-start must NEVER break a solve: any fingerprint mismatch
        # (under ``exact``), rejected ``setBasis`` status, or exception
        # during basis construction falls back safely to a cold solve
        # (``h.run()`` is correct after a rejected/absent ``setBasis``).
        if self._warm_basis is not None and save_memory:
            _logger.info(
                "warm-basis set but save_memory streaming path is active; "
                "skipping in-process basis injection (Phase 2 subprocess arm) "
                "— solving cold"
            )
        elif self._warm_basis is not None:
            try:
                warm_row_names = [
                    nm if nm is not None else f"row_{i}" for i, nm in enumerate(row_names)
                ]
                target_fp = basis_fingerprint(col_names, warm_row_names)
                policy = self._warm_basis_policy or "exact"
                if policy == "exact" and target_fp != self._warm_basis.fingerprint:
                    _logger.info(
                        "warm-basis fingerprint mismatch (target=%s carrier=%s) "
                        "under policy 'exact' → solving cold",
                        target_fp,
                        self._warm_basis.fingerprint,
                    )
                else:
                    basis, stats = build_highs_basis(
                        self._warm_basis,
                        policy,
                        col_names=col_names,
                        row_names=warm_row_names,
                        col_lb=_warm_col_lb,
                        col_ub=_warm_col_ub,
                        HighsBasis=highspy.HighsBasis,
                        HighsBasisStatus=highspy.HighsBasisStatus,
                    )
                    basis.valid = True
                    status = h.setBasis(basis)
                    _ok = getattr(highspy.HighsStatus, "kOk", None)
                    _warn = getattr(highspy.HighsStatus, "kWarning", None)
                    if _ok is not None and status == _ok:
                        _logger.info(
                            "warm-basis injected (policy=%s alien=%s): cols "
                            "matched=%d defaulted=%d, rows matched=%d "
                            "defaulted=%d, sanitized=%d",
                            stats["policy"],
                            stats["alien"],
                            stats["n_cols_matched"],
                            stats["n_cols_defaulted"],
                            stats["n_rows_matched"],
                            stats["n_rows_defaulted"],
                            stats["n_sanitized"],
                        )
                        if _sp_on:
                            _sp_emit("warm_basis", injected=1, **stats)
                    elif _warn is not None and status == _warn:
                        # HiGHS accepted the basis but flagged it; the
                        # solve is still correct — note it and continue.
                        _logger.warning(
                            "warm-basis setBasis returned kWarning (policy=%s "
                            "stats=%s); proceeding with the injected basis",
                            policy,
                            stats,
                        )
                        if _sp_on:
                            _sp_emit("warm_basis", injected=1, warning=1, **stats)
                    else:
                        _logger.warning(
                            "warm-basis setBasis rejected (status=%r policy=%s "
                            "stats=%s) → solving cold",
                            status,
                            policy,
                            stats,
                        )
                        if _sp_on:
                            _sp_emit("warm_basis", injected=0, **stats)
            except Exception as exc:  # never let a warm-start break a solve
                _logger.warning(
                    "warm-basis injection failed (%s: %s) → solving cold",
                    type(exc).__name__,
                    exc,
                )
                if _sp_on:
                    _sp_emit("warm_basis", injected=0, error=type(exc).__name__)

        # ------------------------------------------------------------------
        # Partial primal-seed injection (Phase 3 Step 3a, streaming arm).
        #
        # Fires ONLY when a seed was recorded via ``seed_primal`` AND no warm
        # basis is pending AND this is the in-process path.  MUTUAL
        # EXCLUSION (critique A1): ``setSolution`` and ``setBasis`` clobber
        # each other on the same handle, so if a basis is set it wins and we
        # skip the seed (a basis dominates a partial seed for an LP).  Under
        # ``save_memory`` the LP is round-tripped through MPS into a fresh
        # handle and ``col_names`` is dropped — no in-process seed channel —
        # so we skip there too.
        #
        # A seed must NEVER break a solve: any resolution / conversion /
        # setSolution error falls back safely to a cold solve (``h.run()`` is
        # correct with no solution set).
        if self._primal_seed is not None and self._warm_basis is not None:
            _logger.info("primal seed skipped: a warm basis is set (basis wins)")
        elif self._primal_seed is not None and save_memory:
            _logger.info(
                "primal seed set but save_memory streaming path is active; "
                "skipping in-process seed injection — solving cold"
            )
        elif self._primal_seed is not None:
            try:
                # name → col_id map from THIS model's rendered column names
                # (same source the basis hook uses).  Names not in the model
                # are silently skipped (subset behaviour, missing="skip").
                name_to_col = {nm: i for i, nm in enumerate(col_names) if nm is not None}
                frame = self._primal_seed_frame
                _cf_seed = self._layer2_col_factor
                idx_list: list[int] = []
                val_list: list[float] = []
                n_clamped = 0
                n_dropped = 0
                for name, raw in self._primal_seed.items():
                    col_id = name_to_col.get(name)
                    if col_id is None:
                        continue  # name not in model → skip
                    x = float(raw)
                    # user → scaled conversion (identity when Layer 2 is off).
                    # Forward transform: x_scaled = x_user / _layer2_col_factor
                    # (the LHS/cost coefficient is multiplied by that factor,
                    # so the variable value divides by it to stay invariant).
                    if frame == "user" and _cf_seed is not None:
                        f = float(_cf_seed[col_id])
                        x = x / f
                    if not math.isfinite(x):
                        n_dropped += 1
                        continue  # non-finite → drop (cannot seed)
                    # Sanitise (critique A2): clamp to the target column's
                    # scaled [lb, ub] so a single out-of-bounds value cannot
                    # trigger setSolution's ATOMIC reject (which would drop
                    # the whole seed).  Skip clamping against infinite bounds.
                    lo = _seed_col_lb[col_id] if _seed_col_lb is not None else -np.inf
                    hi = _seed_col_ub[col_id] if _seed_col_ub is not None else np.inf
                    x_clamped = x
                    if math.isfinite(lo) and x_clamped < lo:
                        x_clamped = lo
                    if math.isfinite(hi) and x_clamped > hi:
                        x_clamped = hi
                    if x_clamped != x:
                        n_clamped += 1
                    idx_list.append(col_id)
                    val_list.append(x_clamped)
                if idx_list:
                    idx_arr = np.asarray(idx_list, dtype=np.int32)
                    val_arr = np.asarray(val_list, dtype=np.float64)
                    status = h.setSolution(int(idx_arr.size), idx_arr, val_arr)
                    _ok = getattr(highspy.HighsStatus, "kOk", None)
                    if _ok is not None and status == _ok:
                        _logger.info(
                            "primal seed injected: %d columns seeded "
                            "(%d clamped, %d dropped, frame=%s)",
                            idx_arr.size,
                            n_clamped,
                            n_dropped,
                            frame,
                        )
                        if _sp_on:
                            _sp_emit(
                                "primal_seed",
                                injected=1,
                                n_seeded=int(idx_arr.size),
                                n_clamped=n_clamped,
                                n_dropped=n_dropped,
                            )
                    else:
                        _logger.warning(
                            "primal seed setSolution returned status=%r (frame=%s) → solving cold",
                            status,
                            frame,
                        )
                        if _sp_on:
                            _sp_emit("primal_seed", injected=0, n_seeded=int(idx_arr.size))
                else:
                    _logger.info(
                        "primal seed had no in-model columns to set "
                        "(%d dropped, frame=%s) → solving cold",
                        n_dropped,
                        frame,
                    )
                    if _sp_on:
                        _sp_emit("primal_seed", injected=0, n_seeded=0)
            except Exception as exc:  # never let a primal seed break a solve
                _logger.warning(
                    "primal seed injection failed (%s: %s) → solving cold",
                    type(exc).__name__,
                    exc,
                )
                if _sp_on:
                    _sp_emit("primal_seed", injected=0, error=type(exc).__name__)

        # The hook runs before the names decision, so an option it sets
        # that writes a file with names (``highs_options_need_names``) gets
        # them.
        if pre_run_check is not None:
            _call_pre_run_check(pre_run_check, streamed_lp_ranges, h)

        names_passed = names_mode == "always"
        if names_mode == "auto" and highs_options_need_names(h):
            _pass_col_names(h)
            _pass_row_names(h)
            names_passed = True
            if _sp_on:
                _sp_emit("names_passed_for_options", n_cols=n_cols, n_rows=n_rows)

        h.run()

        if _sp_on:
            _sp_emit("after_highs_run")

        sol = h.getSolution()
        status_ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        # The objective constant was kept out of HiGHS (see the sense set-up).
        obj_offset = float(self._obj_offset)
        obj_val = h.getObjectiveValue() + obj_offset
        col_value = np.asarray(sol.col_value, dtype=np.float64)
        row_dual = np.asarray(sol.row_dual, dtype=np.float64) if sol.row_dual else np.zeros(n_rows)
        col_dual = np.asarray(sol.col_dual, dtype=np.float64) if sol.col_dual else np.zeros(n_cols)

        if _sp_on:
            _sp_emit(
                "solution_extracted",
                optimal=int(bool(status_ok)),
                n_rows=n_rows,
                n_cols=n_cols,
            )

        name_passer = None
        if keep_solver:
            sol_highs: highspy.Highs | None = h
            if not names_passed:

                def name_passer() -> None:
                    _pass_col_names(sol_highs)
                    _pass_row_names(sol_highs)

        else:
            sol_highs = None
            del h

        return Solution(
            optimal=status_ok,
            obj=obj_val,
            col_value=col_value,
            row_dual=row_dual,
            col_dual=col_dual,
            col_names=col_names,
            row_names=row_names,
            vars=dict(self._vars),
            highs=sol_highs,
            streamed_lp_ranges=streamed_lp_ranges,
            highs_names_passed=names_passed,
            highs_name_passer=name_passer,
            obj_offset=obj_offset,
            objective_scale=self._obj_scale,
            constraints=cstr_index,
        )


# ---------------------------------------------------------------------------
# Solution


def _primal_infeasibilities(
    lower: np.ndarray, value: np.ndarray, upper: np.ndarray, tolerance: float
) -> np.ndarray:
    """Per-entry primal infeasibility as HiGHS (1.15) measures it in
    ``getKktFailures`` (its ``infeasibility()`` helper): the bound residual
    ``lower - value`` or ``value - upper``, capped at ``tolerance`` when the
    entry is within the tolerance (the residual can exceed the tolerance by a
    rounding error there).  Zero for a feasible entry."""
    below = value < lower
    above = value > upper
    residual = np.where(above, value - upper, np.where(below, lower - value, 0.0))
    infeasible = (value < lower - tolerance) | (value > upper + tolerance)
    if tolerance > 0:
        return np.where(infeasible, residual, np.minimum(residual, tolerance))
    # A zero tolerance makes the residual the infeasibility itself.
    return np.where(infeasible, residual, 0.0)


def _dual_infeasibilities(
    lower: np.ndarray,
    value: np.ndarray,
    upper: np.ndarray,
    dual: np.ndarray,
    primal_tolerance: float,
) -> np.ndarray:
    """Per-entry dual infeasibility as HiGHS (1.15) measures it in
    ``getVariableKktFailures``; ``dual`` is already multiplied by the
    objective sense (+1 minimise, -1 maximise).

    A free entry: ``|dual|``.  An entry whose bound interval is longer than
    ``sqrt(primal_tolerance)``: below the interval's midpoint the dual must
    be ``>= 0``, at or above it ``<= 0``; the shortfall is the
    infeasibility.  A fixed entry, or one with a shorter interval: zero."""
    with np.errstate(invalid="ignore", over="ignore"):
        free = np.isneginf(lower) & np.isposinf(upper)
        length = upper - lower
        meaningful = (lower < upper) & ~free & (length * length > primal_tolerance)
        middle = (lower + upper) * 0.5
        sided = np.where(value < middle, np.maximum(-dual, 0.0), np.maximum(dual, 0.0))
    out = np.where(meaningful, sided, 0.0)
    return np.where(free, np.abs(dual), out)


def _count_and_max(infeasibility: np.ndarray, tolerance: float) -> tuple[int, float]:
    """HiGHS' ``num`` (entries above ``tolerance``) and ``max`` of an
    infeasibility vector (``max`` 0 for an empty vector)."""
    if infeasibility.size == 0:
        return 0, 0.0
    return int(np.count_nonzero(infeasibility > tolerance)), float(infeasibility.max())


def user_scaled_kkt_failures(
    *,
    col_lower: np.ndarray,
    col_upper: np.ndarray,
    col_value: np.ndarray,
    row_lower: np.ndarray,
    row_upper: np.ndarray,
    row_value: np.ndarray,
    col_continuous: np.ndarray,
    user_bound_scale: int,
    user_objective_scale: int,
    primal_feasibility_tolerance: float,
    dual_feasibility_tolerance: float,
    col_dual: np.ndarray | None = None,
    row_dual: np.ndarray | None = None,
    sense: int = 1,
) -> tuple[int, float, int | None, float | None]:
    """Primal and dual infeasibility counts and maxima of a solution in the
    user-scaled space HiGHS solved, from the unscaled model and solution it
    returns.

    HiGHS' ``user_bound_scale = N`` multiplies the bounds and values of the
    continuous columns and of every row by ``2**N`` (integer columns keep
    theirs), and ``user_objective_scale = M`` multiplies the duals by
    ``2**M``.  After the solve it divides them back and recomputes its info
    counters on the unscaled numbers, while its feasibility tolerance stays
    as it was.  Multiplying by a power of two is exact in floating point, so
    this rebuilds the user-scaled numbers exactly and applies HiGHS' own
    per-entry tests to them.

    ``sense`` is the objective sense (+1 minimise, -1 maximise).  The dual
    pair is ``None`` when no dual solution is given.  Returns
    ``(num_primal, max_primal, num_dual, max_dual)``.
    """
    bound_factor = 2.0 ** int(user_bound_scale)
    col_factor = np.where(np.asarray(col_continuous, dtype=bool), bound_factor, 1.0)
    cl = np.asarray(col_lower, dtype=np.float64) * col_factor
    cu = np.asarray(col_upper, dtype=np.float64) * col_factor
    cv = np.asarray(col_value, dtype=np.float64) * col_factor
    rl = np.asarray(row_lower, dtype=np.float64) * bound_factor
    ru = np.asarray(row_upper, dtype=np.float64) * bound_factor
    rv = np.asarray(row_value, dtype=np.float64) * bound_factor
    p_tol = float(primal_feasibility_tolerance)
    primal = np.concatenate(
        [_primal_infeasibilities(cl, cv, cu, p_tol), _primal_infeasibilities(rl, rv, ru, p_tol)]
    )
    num_p, max_p = _count_and_max(primal, p_tol)
    if col_dual is None or row_dual is None:
        return num_p, max_p, None, None
    dual_factor = 2.0 ** int(user_objective_scale) * float(sense)
    cd = np.asarray(col_dual, dtype=np.float64) * dual_factor
    rd = np.asarray(row_dual, dtype=np.float64) * dual_factor
    dual = np.concatenate(
        [_dual_infeasibilities(cl, cv, cu, cd, p_tol), _dual_infeasibilities(rl, rv, ru, rd, p_tol)]
    )
    num_d, max_d = _count_and_max(dual, float(dual_feasibility_tolerance))
    return num_p, max_p, num_d, max_d


def _highs_int_option(h, name: str, default: int = 0) -> int:
    """An integer HiGHS option off a live handle (``default`` when the
    HiGHS build does not know it)."""
    try:
        got = h.getOptionValue(name)
    except Exception:  # noqa: BLE001 — an older HiGHS without the option
        return default
    val = got[1] if isinstance(got, tuple) else got
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _highs_float_option(h, name: str, default: float) -> float:
    """A float HiGHS option off a live handle (``default`` when unknown)."""
    try:
        got = h.getOptionValue(name)
    except Exception:  # noqa: BLE001 — an older HiGHS without the option
        return default
    val = got[1] if isinstance(got, tuple) else got
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# HiGHS' ``kkt_tolerance`` default: a different value replaces the primal
# and dual feasibility tolerances in its KKT measures.
_HIGHS_DEFAULT_KKT_TOLERANCE = 1e-7


@dataclass(frozen=True)
class SolveDiagnostics:
    """Normalised snapshot of a solve's HiGHS status + info counters.

    Read once from a live ``highspy.Highs`` (a single ``getInfo()`` call
    plus ``getModelStatus()``), so the numbers are a consistent atomic
    view of one solve.  Consumers use this to decide whether a solve that
    HiGHS could NOT certify as ``kOptimal`` (e.g. an interior-point solve
    run without crossover, whose post-solve dual objective is slightly
    inconsistent) is nonetheless usable in practice — the primal solution
    is feasible and the primal--dual objective gap is small.

    This is a pure fact carrier: it holds no policy and no thresholds.
    The accept/reject decision (and any tolerance) lives with the caller.

    ``mip_gap`` is HiGHS ``info.mip_gap``: the relative gap
    ``|primal bound - dual bound| / |primal bound|`` of a MIP solve, as
    HiGHS's log prints it and its ``mip_rel_gap`` stop tests it (it
    includes the objective offset, and is unchanged by
    ``user_objective_scale``).  ``inf`` for an LP, for a MIP without a
    feasible solution (HiGHS's ``NaN`` there is normalised to ``inf``),
    and when not recorded (the default).

    The plain infeasibility counters are HiGHS' own, and HiGHS measures them
    on the solution it returns: after it has removed any user scaling
    (``user_bound_scale`` / ``user_objective_scale``).  Its feasibility
    tolerance is not rescaled, so with ``user_bound_scale = N < 0`` a primal
    residual within the tolerance in the space HiGHS solved reads ``2**-N``
    times larger after unscaling.  The ``user_scaled_*`` fields give the
    counters in the user-scaled space HiGHS solved — rebuilt exactly from
    the unscaled solution, see :func:`user_scaled_kkt_failures` — and equal
    the plain ones when no user scaling was applied.  They are not recorded
    (``None``) for a ``kOptimal`` solve with user scaling, which HiGHS
    certified in the space it solved.
    ``user_bound_scale`` / ``user_objective_scale`` are the exponents the
    handle held at snapshot time (0 = none).  The ``user_scaled_*`` fields
    are ``None`` when not recorded (the default); the dual pair is also
    ``None`` when the solve has no dual solution.  The relative primal
    infeasibility stays HiGHS' unscaled one.
    """

    model_status: highspy.HighsModelStatus
    model_status_name: str
    primal_feasible: bool
    dual_feasible: bool
    num_primal_infeasibilities: int
    num_dual_infeasibilities: int
    max_primal_infeasibility: float
    max_relative_primal_infeasibility: float
    max_dual_infeasibility: float
    primal_dual_objective_error: float
    objective_value: float
    mip_gap: float = math.inf
    user_bound_scale: int = 0
    user_objective_scale: int = 0
    user_scaled_num_primal_infeasibilities: int | None = None
    user_scaled_max_primal_infeasibility: float | None = None
    user_scaled_num_dual_infeasibilities: int | None = None
    user_scaled_max_dual_infeasibility: float | None = None


def _index_with_values(index: pl.DataFrame | None, name: str, values) -> pl.DataFrame:
    """``index`` plus a Float64 column ``name`` with a copy of ``values``; that
    column alone when ``index`` is ``None``.

    The copy matters: polars wraps a contiguous numpy array without copying,
    so the frame would change with the solution's array.
    """
    column = pl.Series(name, np.array(values, dtype=np.float64))
    if index is None:
        return column.to_frame()
    if name in index.columns:
        raise ValueError(f"the index has a column named {name!r}, the name of the value column")
    return index.with_columns(column)


class Solution:
    """Read-only view of the solved LP.  Look up variable values by
    name; values come back as a polars frame ``(*dims, value)``."""

    def __init__(
        self,
        *,
        optimal: bool,
        obj: float,
        col_value: np.ndarray,
        row_dual: np.ndarray,
        col_names: list[str],
        row_names: list[str],
        vars: dict[str, Var],
        col_dual: np.ndarray | None = None,
        highs: highspy.Highs | None = None,
        streamed_lp_ranges: dict | None = None,
        highs_names_passed: bool = True,
        highs_name_passer: Callable[[], None] | None = None,
        obj_offset: float = 0.0,
        objective_scale: float = 1.0,
        constraints: Sequence[tuple[str, pl.DataFrame | None]] | None = None,
    ):
        self.optimal = optimal
        self.obj = obj
        # The objective constant (``Problem.add_obj_constant``) that
        # polar-high kept out of HiGHS and added to ``obj``.  A raw
        # ``highs.getObjectiveValue()`` excludes it;
        # :meth:`solve_diagnostics` adds it to ``objective_value``.
        self.obj_offset = float(obj_offset)
        # ``Problem.set_objective_scale`` factor of the solved Problem.
        self.objective_scale = float(objective_scale)
        self.col_value = col_value
        self.row_dual = row_dual
        # Reduced-cost duals (per-column).  ``None`` keeps backwards
        # compatibility for callers that build :class:`Solution` directly
        # without a live HiGHS instance; the live solve paths populate it.
        self.col_dual = np.zeros(len(col_value), dtype=np.float64) if col_dual is None else col_dual
        # The stand-in zeros above, which :meth:`reduced_cost` does not give
        # out as reduced costs; ``None`` when real ones were passed.
        self._col_dual_stand_in = self.col_dual if col_dual is None else None
        self.col_names = col_names
        self.row_names = row_names
        self._vars = vars
        # Set by :meth:`release_frames`: the column ids of the integer
        # variables, which :meth:`solve_diagnostics` still needs.
        self._released_integer_ids: np.ndarray | None = None
        # Constraint family → (first row, ``over`` frame), from the
        # ``[(name, over)]`` of :meth:`Problem.cstr_index`; ``None`` when the
        # caller gave none.  Read by :meth:`dual`.
        self._cstr_rows: dict[str, tuple[int, pl.DataFrame | None]] | None = None
        if constraints is not None:
            self._cstr_rows = {}
            first_row = 0
            for name, over in constraints:
                self._cstr_rows[name] = (first_row, over)
                first_row += 1 if over is None else over.height
        # Live ``highspy.Highs`` instance the solution came from.  Output
        # adapters (e.g. flextool's ``process_outputs`` writers, which read
        # MPS variable / row names directly off the solver) consume this.
        # ``None`` for callers that synthesise a Solution outside a real
        # solve.
        self.highs = highs
        # Stream-time LP coefficient ranges captured during
        # :meth:`Problem._solve_streaming` — dict with keys ``matrix`` /
        # ``cost`` / ``col_bound`` / ``row_bound``, each
        # ``(abs_min, abs_max) | None``.  ``None`` when the solution was
        # synthesised outside a streaming solve.  A solve given a
        # ``pre_run_check`` adds its scaling-check keys
        # (``col_bound_meaningful``, ``row_bound_meaningful``,
        # ``bound_rhs_residue``, ``bound_rhs_beyond_infinite``,
        # ``residue_floor``, ``infinite_bound``, ``matrix_continuous``,
        # ``integer_matrix``, ``cost_continuous``, ``integer_cost``,
        # ``integer_bound``; see :meth:`Problem.solve`).
        self.streamed_lp_ranges = streamed_lp_ranges
        # Whether ``highs`` holds the LP names (``highs_names`` on the
        # solve).  ``False`` only when a solve kept them out of HiGHS; then
        # HiGHS reports no names (or its own ``c<i>`` / ``r<i>`` in files it
        # writes) and ``col_names`` / ``row_names`` above are the names.
        self.highs_names_passed = highs_names_passed
        self._highs_name_passer = highs_name_passer
        # ``(weakref to handle, SolveDiagnostics)`` of the first
        # :meth:`solve_diagnostics`.  A weak reference, so the cache never
        # keeps a HiGHS instance alive after ``highs`` is dropped.
        self._solve_diagnostics_cache: tuple[Any, SolveDiagnostics] | None = None

    @property
    def objective_in_user_units(self) -> float:
        """``obj`` in user units: ``obj`` divided by the
        Problem's :meth:`~Problem.set_objective_scale` factor."""
        return self.obj / self.objective_scale

    def pass_names_to_highs(self) -> None:
        """Pass the LP names to the kept HiGHS instance, if the solve left
        them out (``highs_names="auto"`` / ``"never"``).  Idempotent; a
        no-op when the names are already there or no instance is kept.
        Call before ``highs.writeModel`` / ``writeSolution`` / ``writeBasis``
        when those files should carry the LP names."""
        if self.highs_names_passed or self.highs is None or self._highs_name_passer is None:
            return
        self._highs_name_passer()
        self.highs_names_passed = True

    @property
    def max_primal_infeasibility(self) -> float:
        """Largest primal-constraint violation in the returned solution.

        A solver returns a vertex that sits within its feasibility tolerance
        of the active constraints, so a hand-rolled feasibility re-check on the
        solution (``f <= cap``, balance rows, …) must use a tolerance at least
        this large — a hard-coded magic constant either masks real violations
        or trips on the normal solver slack.  HiGHS enforces feasibility on the
        INTERNALLY-SCALED problem, so the unscaled slack reported here can
        exceed :attr:`primal_feasibility_tolerance`.

        ``0.0`` when no live solver is attached (a synthesised Solution)."""
        if self.highs is None:
            return 0.0
        return float(self.highs.getInfo().max_primal_infeasibility)

    @property
    def primal_feasibility_tolerance(self) -> float:
        """The solver's primal feasibility tolerance for this solve (the
        nominal, scaled-problem tolerance; see
        :attr:`max_primal_infeasibility` for the achieved unscaled slack).

        ``0.0`` when no live solver is attached (a synthesised Solution)."""
        if self.highs is None:
            return 0.0
        _status, val = self.highs.getOptionValue("primal_feasibility_tolerance")
        return float(val)

    def solve_diagnostics(self) -> SolveDiagnostics | None:
        """Snapshot the solve's HiGHS status + feasibility/optimality counters.

        Returns a :class:`SolveDiagnostics` read from the live solver, or
        ``None`` when no queryable HiGHS handle is attached — i.e. a
        synthesised :class:`Solution` (``highs is None``) OR a read-only
        shim that reconstructs a solution from a solver ``.sol`` file
        (the subprocess / commercial path) and does not implement
        ``getInfo`` / ``getModelStatus``.  ``None`` means "cannot
        diagnose", which callers must treat as un-verifiable — never as
        an implicit pass.

        Follows the ``highs is None → neutral`` guard of
        :attr:`max_primal_infeasibility`, but extends it to the shim case
        via ``hasattr`` so no ``AttributeError`` can leak from the
        subprocess path.

        The result is cached on the Solution (keyed on a weak reference to
        the handle, so the cache never keeps the handle alive), so a
        second call is free; it describes the solve this Solution came from.
        """
        h = self.highs
        if h is None or not hasattr(h, "getInfo") or not hasattr(h, "getModelStatus"):
            return None
        cached = getattr(self, "_solve_diagnostics_cache", None)
        if cached is not None and cached[0]() is h:
            return cached[1]
        diag = self._read_solve_diagnostics(h)
        try:
            ref = weakref.ref(h)
        except TypeError:
            # A handle type without weakref support: do not cache rather
            # than hold a strong reference to it.
            return diag
        self._solve_diagnostics_cache = (ref, diag)
        return diag

    def _read_solve_diagnostics(self, h) -> SolveDiagnostics:
        info = h.getInfo()
        status = h.getModelStatus()
        feasible = highspy.kSolutionStatusFeasible
        mip_gap = float(info.mip_gap)
        bound_scale = _highs_int_option(h, "user_bound_scale")
        objective_scale = _highs_int_option(h, "user_objective_scale")
        user_scaled = self._user_scaled_counters(h, info, status, bound_scale, objective_scale)
        return SolveDiagnostics(
            model_status=status,
            model_status_name=status.name,
            primal_feasible=info.primal_solution_status == feasible,
            dual_feasible=info.dual_solution_status == feasible,
            num_primal_infeasibilities=int(info.num_primal_infeasibilities),
            num_dual_infeasibilities=int(info.num_dual_infeasibilities),
            max_primal_infeasibility=float(info.max_primal_infeasibility),
            max_relative_primal_infeasibility=float(info.max_relative_primal_infeasibility),
            max_dual_infeasibility=float(info.max_dual_infeasibility),
            primal_dual_objective_error=float(info.primal_dual_objective_error),
            objective_value=float(info.objective_function_value) + self.obj_offset,
            mip_gap=math.inf if math.isnan(mip_gap) else mip_gap,
            user_bound_scale=bound_scale,
            user_objective_scale=objective_scale,
            user_scaled_num_primal_infeasibilities=user_scaled[0],
            user_scaled_max_primal_infeasibility=user_scaled[1],
            user_scaled_num_dual_infeasibilities=user_scaled[2],
            user_scaled_max_dual_infeasibility=user_scaled[3],
        )

    def _user_scaled_counters(
        self, h, info, status, bound_scale: int, objective_scale: int
    ) -> tuple[int | None, float | None, int | None, float | None]:
        """The ``user_scaled_*`` counters of :meth:`solve_diagnostics`.

        HiGHS' own counters when no user scaling was applied (they are in
        the space it solved) or when there is no primal solution to measure
        (they then say "not known").  ``None`` for a ``kOptimal`` solve with
        user scaling: HiGHS certified it in the space it solved, and
        rebuilding the counters copies the whole solution (not done on every
        solve).  Otherwise rebuilt from the handle's unscaled model and
        solution with :func:`user_scaled_kkt_failures`, reading the
        integrality off the model only when a variable is integer
        (polar-high declares integrality per variable family)."""
        own_dual = (int(info.num_dual_infeasibilities), float(info.max_dual_infeasibility))
        if info.dual_solution_status == highspy.kSolutionStatusNone:
            own_dual = (None, None)
        own = (
            int(info.num_primal_infeasibilities),
            float(info.max_primal_infeasibility),
            *own_dual,
        )
        if bound_scale == 0 and objective_scale == 0:
            return own
        if status == highspy.HighsModelStatus.kOptimal:
            return None, None, None, None
        hs = h.getSolution()
        if not hs.value_valid:
            return own
        n_cols = int(h.getNumCol())
        n_rows = int(h.getNumRow())
        _st, _n, _cost, col_lower, col_upper, _nnz = h.getCols(
            n_cols, np.arange(n_cols, dtype=np.int32)
        )
        _st, _n, row_lower, row_upper, _nnz = h.getRows(n_rows, np.arange(n_rows, dtype=np.int32))
        # Integrality from the variable families' column ids (no copy of
        # HiGHS' LP); columns no family owns (e.g. appended recourse
        # columns) are continuous.
        continuous = np.ones(n_cols, dtype=bool)
        ids = self._integer_col_ids()
        continuous[ids[ids < n_cols]] = False
        tol_p = _highs_float_option(h, "primal_feasibility_tolerance", 1e-7)
        tol_d = _highs_float_option(h, "dual_feasibility_tolerance", 1e-7)
        kkt_tol = _highs_float_option(h, "kkt_tolerance", _HIGHS_DEFAULT_KKT_TOLERANCE)
        if kkt_tol != _HIGHS_DEFAULT_KKT_TOLERANCE:
            tol_p = tol_d = kkt_tol
        _st, obj_sense = h.getObjectiveSense()
        sense = -1 if obj_sense == highspy.ObjSense.kMaximize else 1
        dual_valid = bool(hs.dual_valid)
        return user_scaled_kkt_failures(
            col_lower=np.asarray(col_lower, dtype=np.float64),
            col_upper=np.asarray(col_upper, dtype=np.float64),
            col_value=np.asarray(hs.col_value, dtype=np.float64),
            row_lower=np.asarray(row_lower, dtype=np.float64),
            row_upper=np.asarray(row_upper, dtype=np.float64),
            row_value=np.asarray(hs.row_value, dtype=np.float64),
            col_continuous=continuous,
            user_bound_scale=bound_scale,
            user_objective_scale=objective_scale,
            primal_feasibility_tolerance=tol_p,
            dual_feasibility_tolerance=tol_d,
            col_dual=np.asarray(hs.col_dual, dtype=np.float64) if dual_valid else None,
            row_dual=np.asarray(hs.row_dual, dtype=np.float64) if dual_valid else None,
            sense=sense,
        )

    def _integer_col_ids(self) -> np.ndarray:
        """Column ids of the integer variables."""
        if self._released_integer_ids is not None:
            return self._released_integer_ids
        ids = [
            v.frame["col_id"].to_numpy()
            for v in self._vars.values()
            if getattr(v, "integer", False)
        ]
        return np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)

    def release_frames(self) -> None:
        """Drop the index frames this Solution holds, to free memory when it
        is kept only for its numbers: the frames of the variables and the
        ``over`` frames of the constraints.

        Afterwards :meth:`value`, :meth:`value_wide`, :meth:`reduced_cost`
        and :meth:`dual` raise :class:`RuntimeError`.  Everything else stays:
        ``obj``, ``col_value``, ``col_dual``, ``row_dual``, the names,
        ``highs``, :meth:`constraint_dual`, :meth:`solve_diagnostics`.
        Only this Solution's references go: the Problem or
        :class:`WarmProblem` it came from, and other Solutions of it, are
        unaffected (and keep the frames alive while they exist).  Calling it
        again does nothing.
        """
        self._released_integer_ids = self._integer_col_ids()
        # New objects, not ``clear()``: the caller may hold the same dict.
        self._vars = {}
        self._cstr_rows = None

    def _require_frames(self, method: str) -> None:
        if self._released_integer_ids is not None:
            raise RuntimeError(
                f"Solution.{method}: the index frames of this Solution were dropped by "
                "release_frames(); read the frames you need before that call"
            )

    def value(self, var_name: str) -> pl.DataFrame:
        """Long-form per-variable solution: ``(*dims, value)``."""
        self._require_frames("value")
        v = self._vars[var_name]
        ids = v.frame["col_id"].to_numpy()
        vals = self.col_value[ids]
        if not v.dims:
            # As in ``add_var``: polars >= 2.0 refuses to add a column of
            # length 1 to the 0x0 frame of an empty ``select()``.
            return pl.DataFrame({"value": vals})
        return v.frame.select(*v.dims).with_columns(value=pl.Series(vals))

    def value_wide(
        self, var_name: str, time_dims: tuple[str, ...] = ("d", "t"), solve_name: str | None = None
    ) -> pl.DataFrame:
        """Wide-form, flextool-compatible: time dims become rows, the
        remaining dims are encoded as a tuple-stringified column header.

        For a 2-d variable like ``vq_state_up(n, d, t)``:
          long  :  rows = (n, d, t, value)
          wide  :  rows = (d, t)  +  one column per ``n`` (header = "west").

        For a 5-d variable like ``v_flow(p, source, sink, d, t)``:
          wide  :  rows = (d, t)  +  one column per (p, source, sink),
                   header = ``"('coal_plant', 'coal_market', 'west')"``
                   to match flextool's MultiIndex parquet round-trip.

        If ``solve_name`` is given, prepend a constant ``solve`` column
        for fuller flextool-output compatibility.
        """
        self._require_frames("value_wide")
        v = self._vars[var_name]
        long = self.value(var_name)
        for td in time_dims:
            if td not in v.dims:
                # variable doesn't carry this time dim; nothing to pivot on
                # → return long form
                return long
        other_dims = [d for d in v.dims if d not in time_dims]
        if not other_dims:
            return long.select(*time_dims, "value")

        if len(other_dims) == 1:
            key_expr = pl.col(other_dims[0]).cast(pl.String)
        else:
            inner = pl.concat_str(
                [pl.format("'{}'", pl.col(d).cast(pl.String)) for d in other_dims],
                separator=", ",
            )
            key_expr = pl.format("({})", inner)
        long = long.with_columns(_key=key_expr)
        wide = long.pivot(values="value", on="_key", index=list(time_dims))
        if solve_name is not None:
            wide = wide.with_columns(solve=pl.lit(solve_name)).select(
                "solve",
                *time_dims,
                *[c for c in wide.columns if c not in time_dims],
            )
        return wide

    def dual(self, name: str) -> pl.DataFrame:
        """Duals of constraint family ``name``: ``(*over_columns, dual)``.

        The index columns are those of the family's ``over`` frame (names,
        order, dtypes and row order); a family without ``over`` gives the
        one-row frame ``(dual,)`` and a family without rows an empty frame.

        The values are the current :attr:`row_dual` (HiGHS' shadow prices
        ∂obj/∂rhs, with any scaling still in it), copied.  HiGHS gives zeros
        for a model with integer variables.  Rows appended with
        :meth:`WarmProblem.add_cut_row` belong to no family; read them as
        ``row_dual[row_id]``.

        Raises :class:`KeyError` for an unknown family,
        :class:`RuntimeError` when the solution has no duals or was built
        without ``constraints=`` (see :meth:`Problem.cstr_index`), and
        :class:`ValueError` when ``over`` has a column named ``dual`` or
        :attr:`row_dual` is too short for the family's rows.
        """
        self._require_frames("dual")
        if self._cstr_rows is None:
            raise RuntimeError(
                "Solution.dual: this Solution was built without constraints=; "
                "pass Problem.cstr_index(), taken before the Problem is released"
            )
        if name not in self._cstr_rows:
            raise KeyError(f"constraint {name!r} not found in solution")
        first_row, over = self._cstr_rows[name]
        n_rows = 1 if over is None else over.height
        if n_rows and (self.row_dual is None or len(self.row_dual) == 0):
            raise RuntimeError("Solution.dual: the solution has no duals (row_dual is empty)")
        if n_rows and first_row + n_rows > len(self.row_dual):
            raise ValueError(
                f"Solution.dual: constraint {name!r} has rows {first_row}..{first_row + n_rows - 1} "
                f"but row_dual has {len(self.row_dual)} values"
            )
        values = self.row_dual[first_row : first_row + n_rows] if n_rows else []
        return _index_with_values(over, "dual", values)

    def reduced_cost(self, var_name: str) -> pl.DataFrame:
        """Reduced costs of a variable: ``(*dims, reduced_cost)``, in the row
        order of :meth:`value`; a scalar variable gives ``(reduced_cost,)``.

        The values are the current :attr:`col_dual` (any scaling still in
        it), copied.  HiGHS gives zeros for a model with integer variables.

        Raises :class:`KeyError` for an unknown variable,
        :class:`RuntimeError` when the solution has no reduced costs, and
        :class:`ValueError` when a dim is named ``reduced_cost`` or
        :attr:`col_dual` is too short for the variable's columns.
        """
        self._require_frames("reduced_cost")
        v = self._vars[var_name]
        ids = v.frame["col_id"].to_numpy()
        col_dual = self.col_dual
        stand_in = self._col_dual_stand_in
        no_values = col_dual is None or len(col_dual) == 0
        if ids.size and (no_values or (stand_in is not None and col_dual is stand_in)):
            raise RuntimeError("Solution.reduced_cost: the solution has no reduced costs")
        if ids.size and int(ids.max()) >= len(col_dual):
            raise ValueError(
                f"Solution.reduced_cost: variable {var_name!r} has column {int(ids.max())} "
                f"but col_dual has {len(col_dual)} values"
            )
        index = v.frame.select(v.dims) if v.dims else None
        return _index_with_values(index, "reduced_cost", col_dual[ids] if ids.size else [])

    def constraint_dual(self, name: str) -> pl.DataFrame:
        """Per-row dual values for a named constraint, found by row name.

        Returns ``(key, dual)`` if the constraint had ``over=`` rows, where
        ``key`` is the comma-joined index values as one string, else a
        single-row scalar frame ``(dual,)``.  :meth:`dual` gives the index
        as columns and does not scan the row names.
        """
        # Walk row_names: each entry is "name[<key>]" or just "name" for
        # scalar.  Match leading prefix.
        prefix = f"{name}["
        idx = [i for i, rn in enumerate(self.row_names) if rn == name or rn.startswith(prefix)]
        if not idx:
            raise KeyError(f"constraint {name!r} not found in solution")
        duals = self.row_dual[idx]
        if len(idx) == 1 and self.row_names[idx[0]] == name:
            return pl.DataFrame({"dual": duals})
        # parse "name[key1,key2,…]" tags back into dim columns
        # (we don't carry over the original dim names here — caller passes
        # them in if needed; otherwise emit a single ``key`` string column)
        keys = [self.row_names[i][len(prefix) : -1] for i in idx]
        return pl.DataFrame({"key": keys, "dual": duals})

    def get_named_basis(self) -> NamedBasis:
        """Extract the optimal basis as a name-keyed carrier (spec §4.1, §4.5).

        Zips the live HiGHS basis (``getBasis().col_status`` /
        ``row_status``) against this solution's rendered ``col_names`` /
        ``row_names``, storing each status as its *integer* enum value so
        the carrier is portable across processes.

        Synthetic ``row_<i>`` names are EXCLUDED from ``row_status`` — they
        are positional, not stable across models (§4.5) — and from the
        fingerprint, consistent with what the set-side computes.

        Requires the solve to have retained the live HiGHS handle
        (``keep_solver=True``, or a :class:`WarmProblem` solve); raises
        :class:`RuntimeError` otherwise.  Raises :class:`ValueError` if a
        column name — or a non-synthetic row name — repeats (a duplicate
        would silently overwrite its status in the dict).
        """
        if self.highs is None:
            raise RuntimeError(
                "get_named_basis requires the live HiGHS handle; run the solve with "
                "keep_solver=True (or via WarmProblem) so the solver is retained for "
                "basis extraction"
            )

        seen_cols: set[str] = set()
        for name in self.col_names:
            if name in seen_cols:
                raise ValueError(f"duplicate column name in solution: {name!r}")
            seen_cols.add(name)

        basis = self.highs.getBasis()
        col_status = {name: int(status) for name, status in zip(self.col_names, basis.col_status)}

        row_status: dict[str, int] = {}
        seen_rows: set[str] = set()
        for name, status in zip(self.row_names, basis.row_status):
            if is_synthetic_row(name):
                continue
            if name in seen_rows:
                raise ValueError(f"duplicate row name in solution: {name!r}")
            seen_rows.add(name)
            row_status[name] = int(status)

        fingerprint = basis_fingerprint(self.col_names, self.row_names)
        return NamedBasis(col_status=col_status, row_status=row_status, fingerprint=fingerprint)


# ---------------------------------------------------------------------------
# WarmProblem — Option 4 hot LP updates
#
# Wraps a :class:`Problem` after it has been fully populated (vars,
# constraints, objective).  The first ``solve()`` builds the LP and runs
# HiGHS; subsequent ``solve()`` calls reuse the live ``Highs`` instance,
# letting the caller mutate just the parts that change between rolls
# (RHS values via :meth:`update_rhs`, objective costs via
# :meth:`update_obj_coef`) and re-run.
#
# This implements Option 4 from the design audit: warm LP updates that
# leverage highspy's ``changeRowsBounds`` / ``changeColsCost`` /
# ``changeCoeff`` APIs, which the GMPL pipeline in flextool can't.
#
# Scope guarantees:
#   * ``WarmProblem`` is a SIBLING of :class:`Problem`, not a subclass.
#   * Single-solve callers using ``Problem.solve()`` see ZERO behavioural
#     change — :class:`Problem` is not modified by this code path.
#   * The semantic-key indexes (``(var, *dims) → col_id`` and
#     ``(cstr, *over_dims) → row_id``) are derived from the underlying
#     :class:`Problem` after build, so callers can refer to LP cells by
#     their dim tuples without tracking col_ids manually.
#
# Restrictions in this Phase-2 minimum implementation:
#   * Update primitives:
#       - :meth:`update_rhs(cstr_name, new_param)` — replace the RHS
#         Param of a constraint family.  RHS values come from a join of
#         the new Param onto the original ``over`` frame.
#       - :meth:`update_obj_coef(var_name, new_param)` — replace the
#         objective coefficients of every column belonging to ``var_name``,
#         using values from a Param that broadcasts against the var's
#         dims.  Only useful when the objective contribution is exactly
#         ``new_param * var`` (the common "cost vector" pattern).
#   * The LP MATRIX (rows × cols × A) is invariant across re-solves;
#     to change a coefficient inside A use :meth:`update_coef` (one cell
#     at a time).  Adding / removing rows or cols is out of scope here —
#     a future extension can add them on top of the same plumbing.


# Relative tolerance for the :meth:`WarmProblem.compact_cuts` verify-restore
# belt.  Dropping cuts that are strictly slack at the incumbent optimum is
# LB-neutral by complementary slackness, so the re-solved objective must match
# the pre-compaction objective to within this (generous) relative band; a
# larger drift means a supposedly-slack cut was actually supporting (a
# degenerate numerical edge) and the deletion is rolled back.
_COMPACT_VERIFY_TOL: float = 1e-6


def _pass_warm_names(h: highspy.Highs, col_names: list, row_names: list) -> None:
    """Pass a :class:`WarmProblem` build's names to HiGHS."""
    for i, n in enumerate(col_names):
        # Canonical matrix uses "" for unused col slots; skip those.
        if n:
            h.passColName(i, n)
    for i, n in enumerate(row_names):
        # HiGHS' pybind11 binding requires ``str``; the canonical
        # matrix may carry ``None`` (or ``""``) for unnamed rows.
        # Fall back to a synthetic ``row_<idx>`` so the API contract
        # is satisfied and diagnostics remain useful.
        h.passRowName(i, n if n else f"row_{i}")


def _warm_pre_run_ranges(p: Problem, m: Any, opts: Mapping[str, Any] | None) -> dict[str, Any]:
    """The ``pre_run_check`` ranges of a :class:`WarmProblem` build, from its
    canonical matrix ``m`` (side vectors baked in): the four
    ``streamed_lp_ranges`` pairs and the scaling-check keys, with the same
    meaning as on the streaming path (one value per row: the finite bound,
    both for a ranged row).  O(rows + cols + nnz) vectorised."""

    def _pair(arrs) -> tuple[float, float] | None:
        lo, hi = math.inf, 0.0
        for a in arrs:
            lo, hi = _running_finite_nonzero_min_max(a, lo, hi)
        return None if hi == 0.0 else (lo, hi)

    ranges: dict[str, Any] = {
        "matrix": _pair([m.val]),
        "cost": _pair([m.col_obj]),
        "col_bound": _pair([m.col_lb, m.col_ub]),
        "row_bound": _pair([m.row_lb, m.row_ub]),
    }
    guard = _StreamGuardPools(opts, m.col_int)
    guard.fold_columns(m.col_lb, m.col_ub, p._layer2_col_factor)
    guard.fold_costs(m.col_obj)
    guard.fold_matrix_csc(m.col_ptr, m.val)
    rf = p._layer2_row_factor
    inv_rf = None if rf is None else 1.0 / np.abs(rf)
    lb_side = np.isfinite(m.row_lb)
    ub_side = np.isfinite(m.row_ub) & ~(lb_side & (m.row_ub == m.row_lb))
    for side, vals in ((lb_side, m.row_lb), (ub_side, m.row_ub)):
        post = vals[side]
        model = post if inv_rf is None else post * inv_rf[side]
        guard.fold_rows(post, model)
    ranges.update(guard.fields())
    return ranges


_UNKNOWN_LABELS = (
    "a cell of its term does not tell which value of the Param it has (a Sum took away one of the Param's "
    "dims, or a Lag took the value from a step that the row does not tell)"
)


class WarmProblem:
    """Warm-update wrapper around a :class:`Problem`.

    Build a :class:`Problem` as usual (``add_var``, ``add_cstr``,
    ``set_objective``).  Wrap with :class:`WarmProblem`, then alternate
    ``update_*`` calls and ``solve()`` calls — the LP is built ONCE and
    only the changed coefficients / RHS values are pushed to HiGHS
    between solves.

    Typical usage (re-solving the same LP with new data)::

        wp = WarmProblem(p)
        sol_0 = wp.solve()
        for r in range(1, n_cases):
            # user-space values on the build labels (or positional arrays)
            wp.update_rhs("balance", demand_param_for_case[r])
            wp.update_obj_coef("v_flow", cost_param_for_case[r])
            sol_r = wp.solve()

    The ``update_*`` calls are O(rows_or_cols_in_family); the ``solve()``
    benefits from HiGHS's hot-start (basis is preserved across calls).

    Value frames.  :meth:`update_rhs`, :meth:`update_obj_coef` and
    :meth:`update_obj_coef_array` take values in **user space** by default
    (``frame="user"``): the Layer-2 side vectors set on the Problem are
    applied, exactly as at build, so the update means the same as
    rebuilding with the new values.  ``frame="scaled"`` writes values
    as given.  :meth:`update_param` recomputes cells from factors cached
    in the scaled space, so it takes user-space Param values too.  The
    column-bound and cut APIs (:meth:`fix_cols`, :meth:`fix_col_ids`,
    :meth:`set_col_bounds`, :meth:`add_cut_row`) write in the **scaled**
    frame: the caller applies any Layer-2 transform itself.

    The live LP keeps the labels of the Problem it was built from (the
    ``Var`` frames and the HiGHS column / row names).  The ``update_*``
    calls change values, never labels: a :class:`Param` is matched to rows
    and columns by those build labels.

    ``highs_names`` chooses when the column / row names go to HiGHS:
    ``"always"`` (default; right after the build), ``"auto"`` (before a
    ``run()`` at which an option in :data:`HIGHS_NAME_OPTIONS` is on) or
    ``"never"``.  HiGHS solves the same LP without them; leaving them out
    saves its copy of every name.  ``Solution.col_names`` / ``row_names``
    are the same in every mode, and :meth:`pass_names_to_highs` passes the
    names on demand (e.g. before ``Solution.highs.writeModel``).
    """

    def __init__(self, problem: Problem, *, highs_names: str = "always"):
        if not isinstance(problem, Problem):
            raise TypeError("WarmProblem requires a polar_high.Problem instance")
        self._p = problem
        self._highs_names = _check_highs_names(highs_names)
        # Whether the live HiGHS instance holds the names (set at build).
        self._highs_names_passed = False
        # Lazy state — populated on first solve()
        self._h: highspy.Highs | None = None
        # The objective constant of the build, kept out of HiGHS and added
        # to every Solution's ``obj`` (set at the first build).
        self._obj_offset: float = 0.0
        self._n_cols: int = 0
        self._n_rows: int = 0
        self._col_names: list[str] | None = None
        self._row_names: list[str] | None = None
        # base_row / row_count / over / axis_cols per cstr name
        self._cstr_meta: dict[str, dict] = {}
        # ``Problem.cstr_index()`` of the build, for :meth:`Solution.dual`
        self._cstr_index: list[tuple[str, pl.DataFrame | None]] = []
        # cstr_name → ndarray of original RHS values (so update_rhs can
        # rebroadcast onto the original axis correctly)
        # var_name → ndarray of col_ids in declaration order
        self._var_cols: dict[str, np.ndarray] = {}
        # caches populated lazily on first update_obj_coef
        self._var_cols_i32: dict[str, np.ndarray] = {}
        # Param-tracked auto-update bookkeeping.
        # ``_mutable_params`` is the set of Param names declared mutable
        # via :meth:`declare_mutable` BEFORE the first solve().  Tracking
        # is opt-in — empty set means no overhead.
        self._mutable_params: set[str] = set()
        # ``_param_cells`` maps a tracked Param's name to a structured
        # numpy record per (row, col, dim_tuple, factor) cell that the
        # Param contributed to.  See :meth:`update_param`.
        # name -> dict with keys:
        #   "rows":     int64 ndarray   (row indices in the LP)
        #   "cols":     int64 ndarray   (col indices in the LP)
        #   "dim_keys": pl.DataFrame    (one row per cell, columns = the
        #                                Param's dim names; gives the
        #                                lookup key into the new Param's
        #                                value column)
        #   "factor":   float64 ndarray (residual = old_coef / old_p_val
        #                                — multiplies the new param value
        #                                to recover the new cell coef)
        #   "direction": int8 ndarray   (+1 numerator, -1 denominator —
        #                                determines whether the update
        #                                multiplies or divides by the
        #                                ratio)
        self._param_cells: dict[str, dict] = {}
        # Declared Params that some matrix cell depends on in a way that
        # :meth:`update_param` cannot follow, with the reason it gives.
        self._untracked_params: dict[str, str] = {}
        # Output-flag preference set via :meth:`set_output_flag` BEFORE the
        # first solve().  ``None`` means "leave HiGHS at its default"; once
        # the handle is built the flag is applied immediately and this
        # remembers the last requested value.
        self._output_flag: bool | None = None
        # -- retained cut rows (cutting-plane compaction) ------------------
        # Every row appended via :meth:`add_cut_row` is retained here so
        # :meth:`compact_cuts` can re-classify it against a solution and
        # (if strictly slack) delete it, bounding the master LP.  Keyed by
        # the LIVE HiGHS row id (remapped by :meth:`_delete_cut_rows` after a
        # HiGHS row compaction).  Value = (col_ids, coefs, lower) — the exact
        # arguments the cut was created with, so a dropped cut can be
        # re-added verbatim by the verify-restore belt.
        self._cut_rows: dict[int, tuple[list[int], list[float], float]] = {}
        # LP row id of the FIRST appended cut row.  Build-time rows occupy
        # ``[0, _first_cut_row)`` and are NEVER tracked here or deleted — they
        # back ``constraint_dual`` / named-row reads.  ``None`` until the first
        # cut is appended.
        self._first_cut_row: int | None = None
        # Col ids of recourse variables appended via :meth:`add_recourse_col`
        # (the Benders ``η`` columns).  A retained cut ``η_r − Σ slope·f >= rhs``
        # names its recourse variable as the single member of
        # ``col_ids ∩ _recourse_cols``; :meth:`compact_cuts` groups cuts by that
        # member for the dominance policy.
        self._recourse_cols: set[int] = set()
        # -- warm-start basis injection (Phase 4 Step 4a) ------------------
        # A carrier recorded via :meth:`set_named_basis` to inject once, on
        # the fresh ``_initial_build`` before the first solve — the
        # in-process default-path equivalent of the streaming basis hook.
        # ``None`` (never set) ⇒ the inject block is skipped entirely and
        # this WarmProblem is behaviorally identical to today (the
        # byte-identical-when-unused guarantee the Benders master relies on;
        # Benders never calls :meth:`set_named_basis`).
        self._warm_basis: NamedBasis | None = None
        self._warm_basis_policy: str | None = None
        # Set in ``_initial_build`` to the fingerprint of the fresh build's
        # name-set (the orchestrator keys the post-solve capture on it).
        # Stays ``None`` when no carrier was recorded — on the capture-only
        # path the orchestrator computes the key itself via
        # :meth:`Problem.basis_name_fingerprint`.
        self._last_basis_fingerprint: str | None = None

    @property
    def problem(self) -> Problem:
        """The underlying :class:`Problem`.

        Useful for diagnostics that need to inspect the un-built LP.
        For coefficient ranges, prefer
        :attr:`Solution.streamed_lp_ranges` on a returned
        :class:`Solution` (populated during the streaming solve at zero
        extra cost).
        """
        return self._p

    def set_named_basis(self, nb: NamedBasis, *, policy: str = "exact") -> None:
        """Record a warm-start basis to inject on the fresh build (spec §4.1).

        RECORDS INTENT only — stores the carrier on ``self._warm_basis`` and
        the policy on ``self._warm_basis_policy``; it does NOT build or
        inject anything here.  The actual ``h.setBasis`` fires exactly once,
        in :meth:`_initial_build`, immediately before the first solve's
        ``h.run()``.  This is the in-process default-path equivalent of the
        streaming basis hook in :meth:`Problem._solve_streaming`.

        ``policy="exact"`` transfers 1:1 by name and requires the carrier's
        fingerprint to match this model's; a mismatch under ``"exact"`` is
        detected in ``_initial_build`` and safely falls back to a cold solve.
        ``policy="alien"`` maps shared names and lets HiGHS repair the rest.

        The inject fires only on the fresh build — ``_initial_build`` runs
        once per WarmProblem lifetime (``solve`` calls it only while
        ``self._h is None``), so a subsequent height-match reuse re-run never
        re-injects.
        """
        if policy not in ("exact", "alien"):
            raise ValueError(f"policy must be 'exact' or 'alien', got {policy!r}")
        self._warm_basis = nb
        self._warm_basis_policy = policy

    # -- public update API -----------------------------------------------

    def update_rhs(
        self,
        cstr_name: str,
        new_param: Param | float | int | np.ndarray,
        *,
        frame: Literal["user", "scaled"] = "user",
    ) -> None:
        """Replace the RHS of constraint family ``cstr_name`` with values
        drawn from ``new_param``.

        ``new_param`` may be a :class:`Param` whose dims match a subset
        of the constraint's ``over=`` axis (broadcasting to the rest; the
        values are matched by the ``over`` labels), a scalar (broadcast to
        all rows), or a numpy array (positional — length must equal the
        family's row count, in the order of the original ``over`` frame).

        ``frame="user"`` (default; backward compatible when no Layer-2 side
        vectors are set, a deliberate change under Layer 2, where earlier
        releases wrote the values unscaled): the values are in user space, as
        the RHS terms passed to :meth:`Problem.add_cstr`; the Layer-2 row
        factor of each row is applied, exactly as at build.
        ``frame="scaled"``: the values are already in the solver's scaled
        space and are written as given.

        The ``replace`` is total: the new vector is the whole RHS of each
        row, so any constant the build put into the row (from other RHS
        terms or constant LHS terms) must be included by the caller.

        The small-value floor (``Problem.coef_zero_threshold``) is judged
        on the user-space magnitude in both frames, as at build.  ``±inf``
        one-sided sentinels are preserved.  With no side vectors set both
        frames push the same arrays as earlier releases.
        """
        if frame not in ("user", "scaled"):
            raise ValueError(f"frame must be 'user' or 'scaled', got {frame!r}")
        self._require_built()
        meta = self._cstr_meta.get(cstr_name)
        if meta is None:
            raise KeyError(
                f"WarmProblem: no constraint family named "
                f"{cstr_name!r}; known: "
                f"{sorted(self._cstr_meta)}"
            )
        base_row: int = meta["base_row"]
        row_count: int = meta["row_count"]
        sense: str = meta["sense"]

        # Cache the row_idx int32 array — same every call.
        row_idx = meta.get("_row_idx_i32")
        if row_idx is None:
            row_idx = np.arange(base_row, base_row + row_count, dtype=np.int32)
            meta["_row_idx_i32"] = row_idx

        # Resolve new RHS vector (length == row_count, aligned to over).
        new_rhs = self._resolve_rhs_vec(new_param, meta, cstr_name)
        # Layer-2 row factor of this family's rows (``None`` when Layer 2 is
        # off).  The build multiplies every RHS by it, so a user-frame value
        # gets the same multiply; ±inf stays ±inf (positive factors).
        _rf = self._p._layer2_row_factor
        rf_slice = None if _rf is None or not row_count else _rf[base_row : base_row + row_count]
        if frame == "user" and rf_slice is not None:
            new_rhs = new_rhs * rf_slice

        # Build lower / upper bound vectors per sense.
        inf = highspy.kHighsInf
        if sense == "<=":
            lb = meta.get("_neg_inf_lb")
            if lb is None:
                lb = np.full(row_count, -inf, dtype=np.float64)
                meta["_neg_inf_lb"] = lb
            ub = new_rhs.astype(np.float64, copy=False)
        elif sense == ">=":
            lb = new_rhs.astype(np.float64, copy=False)
            ub = meta.get("_pos_inf_ub")
            if ub is None:
                ub = np.full(row_count, inf, dtype=np.float64)
                meta["_pos_inf_ub"] = ub
        else:
            lb = new_rhs.astype(np.float64, copy=False)
            ub = lb

        # Mirror the initial-build small-coefficient cutoff on the warm
        # RHS path: any updated row bound that newly lands in
        # ``(0, threshold)`` is floored to 0.0, exactly as ``row_lb`` /
        # ``row_ub`` are floored at build time.  ``±inf`` sentinels (the
        # cached one-sided bounds) are preserved verbatim.  No-op when
        # the threshold is 0.0 (default), so warm updates stay
        # byte-identical with the cutoff off.
        # The bound in HiGHS is scaled, so the user-space magnitude is
        # ``|bound| / rf`` in both frames (scale-invariant floor, as at build).
        _coef_zero_thr = float(getattr(self._p, "coef_zero_threshold", 0.0) or 0.0)
        if _coef_zero_thr > 0.0:
            _rb_uns = None if rf_slice is None else 1.0 / rf_slice
            lb = _floor_small_coefs(lb, _coef_zero_thr, _rb_uns)
            ub = _floor_small_coefs(ub, _coef_zero_thr, _rb_uns)
        self._h.changeRowsBounds(int(row_count), row_idx, lb, ub)

    def update_obj_coef(
        self,
        var_name: str,
        new_param: Param | float | int,
        *,
        frame: Literal["user", "scaled"] = "user",
    ) -> None:
        """Replace the objective coefficient on every column of ``var_name``.

        Assumes the objective contribution from ``var_name`` is exactly
        ``coef[*dims] * var[*dims]`` for some ``coef`` Param; this method
        OVERWRITES that coefficient via ``h.changeColsCost``.  If the
        objective also has contributions from this variable through more
        complex algebra (e.g. ``var * unitsize * slope``), the update is
        still valid as long as ``new_param`` carries the full product —
        the caller is responsible for collapsing multi-Param products
        ahead of the call.

        This DOES NOT touch the cost coefficients of other variables.

        ``frame="user"`` (default; backward compatible when no Layer-2 side
        vectors are set, a deliberate change under Layer 2, where earlier
        releases wrote the values unscaled): the coefficients are in user
        space, as the objective terms passed to :meth:`Problem.set_objective`; the
        Layer-2 column side vector is applied, exactly as at build.
        ``frame="scaled"``: the coefficients are already in the solver's
        scaled space and are written as given.  With no side vectors set
        both frames push the same values as earlier releases.  Values of a
        :class:`Param` are matched to the columns by the variable's dim
        labels; columns without a match get ``0.0``.
        """
        if frame not in ("user", "scaled"):
            raise ValueError(f"frame must be 'user' or 'scaled', got {frame!r}")
        self._require_built()
        v = self._p._vars.get(var_name)
        if v is None:
            raise KeyError(
                f"WarmProblem: no variable named {var_name!r}; known: {sorted(self._p._vars)}"
            )

        col_frame = v.frame  # has cols *v.dims, col_id

        # Cache the int32 col_id array — same every call.
        cache = self._var_cols_i32
        cids = cache.get(var_name)
        if cids is None:
            cids = col_frame["col_id"].to_numpy().astype(np.int32)
            cache[var_name] = cids

        if isinstance(new_param, (int, float)):
            cost = np.full(cids.size, float(new_param), dtype=np.float64)
        elif isinstance(new_param, Param):
            missing = [d for d in new_param.dims if d not in v.dims]
            if missing:
                raise ValueError(
                    f"update_obj_coef({var_name!r}): new_param has dims "
                    f"{missing} not in var dims {v.dims}"
                )
            on = list(new_param.dims)
            if not on:
                cost = np.full(cids.size, float(new_param.frame["value"][0]), dtype=np.float64)
            else:
                # Hot path: detect when the Param frame's dim columns are
                # row-identical to the var frame's dim columns (in the
                # var's order), so we can grab values directly.
                pf = new_param.frame
                # Compared on every call: the labels of this Param say nothing
                # about those of the next one.
                inplace = set(on) == set(v.dims) and _same_labels(pf, col_frame, on)
                if inplace:
                    cost = pf["value"].to_numpy().astype(np.float64, copy=False)
                else:
                    cf_a, pf_a = _align_enum_join_keys(col_frame, pf, on)
                    j = cf_a.join(pf_a, on=on, how="left", maintain_order="left").with_columns(
                        value=pl.col("value").fill_null(0.0)
                    )
                    cost = j["value"].to_numpy().astype(np.float64, copy=False)
        else:
            raise TypeError(
                f"update_obj_coef: new_param must be Param or "
                f"scalar, got {type(new_param).__name__}"
            )
        cost = self._obj_to_scaled(cids, cost, frame)
        self._h.changeColsCost(int(cids.size), cids, cost)

    def _obj_to_scaled(self, cids: np.ndarray, cost: np.ndarray, frame: str) -> np.ndarray:
        """Apply the Layer-2 column side vector to user-frame objective
        coefficients (the build multiplies each cost by
        ``_layer2_col_factor[col_id]``; identity for ``frame="scaled"`` or
        when Layer 2 is off), then the objective cutoff resolved at build
        (``Problem.obj_coef_zero_threshold`` / ``obj_coef_zero_rel_threshold``;
        its relative reference is the build's objective, not refreshed by the
        update)."""
        _cf = self._p._layer2_col_factor
        if frame == "user" and _cf is not None and cids.size:
            cost = cost * _cf[cids]
        # The objective cutoff resolved at build (``Problem._floor_objective``)
        # applies to updated costs too, judged on the user-space magnitude in
        # both frames.  ``0.0`` (default) ⇒ unchanged.
        floor = float(getattr(self._p, "_obj_zero_floor", 0.0) or 0.0)
        if floor > 0.0 and cids.size:
            uns = None if _cf is None else 1.0 / np.abs(_cf[cids])
            cost = _floor_small_coefs(np.asarray(cost, dtype=np.float64), floor, uns)
        return cost

    def update_obj_coef_array(
        self,
        var_name: str,
        dim_tuples: list[tuple],
        values: np.ndarray,
        *,
        frame: Literal["user", "scaled"] = "user",
    ) -> None:
        """Array-form of :meth:`update_obj_coef`.

        ``dim_tuples`` is a list of dim-value tuples (one per cell) for
        variable ``var_name``; each tuple must have one entry per dim
        in the var's declared signature.  ``values`` is a same-length
        numpy array of new objective coefficients.

        The columns are resolved positionally: ``values[k]`` becomes the
        new objective coefficient on the column whose dim-tuple is
        ``dim_tuples[k]``.  Vectorised — a single ``changeColsCost``
        call regardless of cell count.

        ``frame`` as in :meth:`update_obj_coef`: ``"user"`` (default)
        applies the Layer-2 column side vector, ``"scaled"`` writes the
        values as given.
        """
        if frame not in ("user", "scaled"):
            raise ValueError(f"frame must be 'user' or 'scaled', got {frame!r}")
        self._require_built()
        v = self._p._vars.get(var_name)
        if v is None:
            raise KeyError(
                f"WarmProblem: no variable named {var_name!r}; known: {sorted(self._p._vars)}"
            )
        cols = self._resolve_dim_tuples(var_name, dim_tuples)
        vals = np.asarray(values, dtype=np.float64)
        if vals.size != cols.size:
            raise ValueError(
                f"update_obj_coef_array({var_name!r}): values length "
                f"{vals.size} != dim_tuples length {cols.size}"
            )
        cols_i32 = cols.astype(np.int32, copy=False)
        vals = self._obj_to_scaled(cols, vals, frame)
        self._h.changeColsCost(int(cols_i32.size), cols_i32, vals)

    def fix_cols(self, var_name: str, dim_tuples: list[tuple], values: np.ndarray) -> None:
        """Fix the listed columns of ``var_name`` to the given values.

        For each ``(dim_tuple, value)`` pair, sets both the column's
        lower and upper bound to ``value`` (so the LP has no choice
        but to set the column at that level).  Used by the Lagrangian
        primal-recovery step ("fix-and-resolve").  Vectorised — single
        ``changeColsBounds`` call.

        Scaled frame: ``values`` are written verbatim as column bounds of
        the live (possibly Layer-2 scaled) model; any caller-side scaling
        must be applied beforehand.  Unlike :meth:`update_obj_coef`, there
        is no ``frame="user"`` conversion.
        """
        self._require_built()
        v = self._p._vars.get(var_name)
        if v is None:
            raise KeyError(
                f"WarmProblem: no variable named {var_name!r}; known: {sorted(self._p._vars)}"
            )
        cols = self._resolve_dim_tuples(var_name, dim_tuples)
        vals = np.asarray(values, dtype=np.float64)
        if vals.size != cols.size:
            raise ValueError(
                f"fix_cols({var_name!r}): values length {vals.size} != "
                f"dim_tuples length {cols.size}"
            )
        cols_i32 = cols.astype(np.int32, copy=False)
        self._h.changeColsBounds(int(cols_i32.size), cols_i32, vals, vals)

    def fix_col_ids(self, col_ids: np.ndarray, values: np.ndarray) -> None:
        """Fix columns BY RAW COL ID: set lower = upper = value for each
        ``(col_id, value)`` pair.

        The col-id-level counterpart of :meth:`fix_cols` — the same
        vectorised ``changeColsBounds(lo=hi=value)`` write, but skipping
        the per-call dim-tuple → col-id join for callers that already
        hold the raw ids (resolve once via :meth:`col_id_of_var`, or use
        ids returned by :meth:`add_recourse_col`).  Typical consumer: a
        cutting-plane driver temporarily pinning coupling columns.
        Bounds are written verbatim into the live model — any caller-side
        scaling must be applied to ``values`` beforehand (scaled frame;
        there is no ``frame="user"`` conversion here).
        """
        self._require_built()
        cids = np.asarray(col_ids, dtype=np.int64)
        vals = np.asarray(values, dtype=np.float64)
        if vals.size != cids.size:
            raise ValueError(
                f"fix_col_ids: values length {vals.size} != col_ids length {cids.size}"
            )
        cols_i32 = cids.astype(np.int32, copy=False)
        self._h.changeColsBounds(int(cols_i32.size), cols_i32, vals, vals)

    def get_col_bounds(self, col_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Read the current ``(lower, upper)`` bounds of the given raw col
        ids from the live model.

        Returns two float64 arrays aligned POSITIONALLY with ``col_ids``
        (any order, repeats allowed — HiGHS' ``getCols`` itself requires
        an ordered duplicate-free index set, so the query goes through
        the unique sorted set and gathers back to caller order).
        Save/restore companion of :meth:`set_col_bounds` for temporary
        pins made with :meth:`fix_col_ids`::

            lo, hi = wp.get_col_bounds(ids)     # save
            wp.fix_col_ids(ids, values)         # temporary pin
            ... wp.solve() ...
            wp.set_col_bounds(ids, lo, hi)      # restore
        """
        self._require_built()
        cids = np.asarray(col_ids, dtype=np.int64)
        if cids.size == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        uniq, inverse = np.unique(cids, return_inverse=True)
        status, _num, _cost, lower, upper, _nnz = self._h.getCols(
            int(uniq.size), uniq.astype(np.int32, copy=False)
        )
        ok_status = getattr(highspy.HighsStatus, "kOk", None)
        if ok_status is not None and status != ok_status:
            raise ValueError(
                f"get_col_bounds: HiGHS getCols failed (status={status!r}); "
                f"col ids out of range [0, {self._n_cols})?"
            )
        lo = np.asarray(lower, dtype=np.float64)[inverse]
        hi = np.asarray(upper, dtype=np.float64)[inverse]
        return lo, hi

    def set_col_bounds(self, col_ids: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
        """Write ``(lower, upper)`` bounds onto the given raw col ids.

        Restore companion of :meth:`get_col_bounds` (see there for the
        save/pin/restore pattern).  Vectorised — single
        ``changeColsBounds`` call; ``±inf`` entries round-trip unchanged
        (HiGHS' bound sentinel IS the IEEE infinity).

        Scaled frame: the bounds are written verbatim into the live model
        (as read back by :meth:`get_col_bounds`); there is no
        ``frame="user"`` conversion here.
        """
        self._require_built()
        cids = np.asarray(col_ids, dtype=np.int64)
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        if lo.size != cids.size or hi.size != cids.size:
            raise ValueError(
                f"set_col_bounds: lower/upper lengths ({lo.size}, {hi.size}) "
                f"!= col_ids length {cids.size}"
            )
        cols_i32 = cids.astype(np.int32, copy=False)
        self._h.changeColsBounds(int(cols_i32.size), cols_i32, lo, hi)

    def _resolve_dim_tuples(self, var_name: str, dim_tuples: list[tuple]) -> np.ndarray:
        """Translate a list of dim-tuples into an int64 array of col_ids
        in the same order.  Shared by ``update_obj_coef_array`` and
        ``fix_cols``.
        """
        v = self._p._vars[var_name]
        if len(dim_tuples) == 0:
            return np.zeros(0, dtype=np.int64)
        n_dims = len(v.dims)
        # Validate tuple shape eagerly
        for k, dt in enumerate(dim_tuples):
            if not isinstance(dt, tuple):
                raise TypeError(
                    f"{var_name!r}: dim_tuples[{k}] must be a tuple, got {type(dt).__name__}"
                )
            if len(dt) != n_dims:
                raise ValueError(
                    f"{var_name!r}: dim_tuples[{k}] has {len(dt)} "
                    f"elements but variable has dims {v.dims}"
                )
        cols_data = {d: [] for d in v.dims}
        for dt in dim_tuples:
            for d, val in zip(v.dims, dt):
                cols_data[d].append(val)
        lookup = pl.DataFrame(cols_data).with_row_index("__rid")
        on_v = list(v.dims)
        lookup_a, vframe_a = _align_enum_join_keys(lookup, v.frame, on_v)
        joined = lookup_a.join(vframe_a, on=on_v, how="left").sort("__rid")
        if joined["col_id"].null_count() > 0:
            missing_idx = (
                joined.with_row_index("__r2").filter(pl.col("col_id").is_null()).head(1)["__r2"][0]
            )
            raise KeyError(
                f"{var_name!r}: dim_tuple {dim_tuples[missing_idx]!r} "
                f"does not resolve to a column (var dims={v.dims})"
            )
        return joined["col_id"].to_numpy().astype(np.int64)

    def update_coef(self, row: int, col: int, value: float) -> None:
        """Update a single (row, col) coefficient in the constraint
        matrix.  Use :meth:`row_id_of_cstr` / :meth:`col_id_of_var` to
        resolve indices semantically."""
        self._require_built()
        self._h.changeCoeff(int(row), int(col), float(value))

    # -- incremental row/col append (cutting-plane primitive) -----------

    def add_cut_row(self, col_ids: list[int], coefs: list[float], lower: float) -> int:
        """Append a ``>=`` constraint row to the live (already-built) LP and
        return the new row's id.

        Appends ``Σ coefs[k] · x[col_ids[k]] >= lower`` to the live HiGHS
        model via ``addRow``.  This is a POST-build mutation of the warm
        ``_h`` handle (the same class of live edit as :meth:`update_coef`;
        unlike :meth:`update_rhs`, which defaults to the user frame, the
        row is written in the scaled frame); it deliberately bypasses the build-time
        ``Problem.add_cstr`` DSL lock, which only guards the fixed-size
        Layer-2 autoscale side vectors and is irrelevant once the model is
        built.  The caller is responsible for keeping the master autoscale
        OFF (or for pre-scaling ``coefs``) so the appended row lives on the
        built columns' scale — there is no auto-scaling for appended rows.

        ``col_ids`` may mix existing column ids (resolve via
        :meth:`col_id_of_var`) and ids of columns previously appended with
        :meth:`add_recourse_col`.  A subsequent :meth:`solve` warm
        re-optimises the grown model; the appended row's dual is then
        readable on the returned :class:`Solution` by ``row_dual[row_id]``
        (read BY ROW ID, not via :meth:`Solution.constraint_dual`, which
        only knows named build-time rows).

        Bumps the cached ``_n_rows`` (the zero-fill fallback size in
        :meth:`solve`) and appends a generated name to ``_row_names`` (kept
        index-aligned so name-indexed reads stay correct).  Returns the
        ``row_id`` HiGHS assigned (== the pre-append ``getNumRow()``).
        """
        self._require_built()
        if len(col_ids) != len(coefs):
            raise ValueError(
                f"add_cut_row: col_ids and coefs length mismatch ({len(col_ids)} != {len(coefs)})"
            )
        idx = np.asarray(col_ids, dtype=np.int32)
        val = np.asarray(coefs, dtype=np.float64)
        inf = highspy.kHighsInf
        row_id = int(self._h.getNumRow())
        # addRow(lower, upper, num_nz, indices_i32, values_f64)
        self._h.addRow(float(lower), inf, int(idx.size), idx, val)
        # Bump cached row metadata that an append does NOT auto-update:
        #  * _n_rows sizes the solve() zero-fill fallback (mis-sized after
        #    append would silently return a wrong-length dual array on the
        #    empty-dual LP edge case).
        #  * _row_names is passed verbatim into Solution and walked by
        #    constraint_dual; keep it index-aligned so a name-indexed read
        #    of a build-time row is not shifted.
        self._n_rows += 1
        name = f"benders_cut_{row_id}"
        if self._row_names is not None:
            self._row_names.append(name)
        # Mirror the cached name into the live HiGHS model so MPS/name
        # readers (Solution.highs consumers) see the appended row too; when
        # the names are kept out of HiGHS, ``pass_names_to_highs`` adds it.
        if self._highs_names_passed:
            self._h.passRowName(row_id, name)
        # Retain the cut so :meth:`compact_cuts` can classify + drop it later.
        # The first appended cut fixes the build-time / cut row boundary.
        if self._first_cut_row is None:
            self._first_cut_row = row_id
        self._cut_rows[row_id] = (list(col_ids), list(coefs), float(lower))
        return row_id

    def add_recourse_col(
        self, name: str, cost: float, lower: float = -np.inf, upper: float = np.inf
    ) -> int:
        """Append a single free/bounded column (e.g. a Benders recourse
        ``η``) to the live LP and return its col id.

        Symmetric with :meth:`add_cut_row`: a POST-build ``addCol`` on the
        warm ``_h`` handle, bumping the cached ``_n_cols`` (zero-fill
        fallback size) and ``_col_names``.  ``±np.inf`` bounds are mapped to
        the HiGHS ``kHighsInf`` sentinel.  The returned id can be referenced
        from a later :meth:`add_cut_row`; its value is read on the
        :class:`Solution` by ``col_value[col_id]`` (appended columns are not
        in any ``Problem._vars`` frame, so :meth:`Solution.value` cannot see
        them — read by id).
        """
        self._require_built()
        inf = highspy.kHighsInf
        lo = -inf if lower == -np.inf else float(lower)
        hi = inf if upper == np.inf else float(upper)
        col_id = int(self._h.getNumCol())
        # addCol(cost, lower, upper, num_nz, indices_i32, values_f64)
        self._h.addCol(
            float(cost), lo, hi, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        )
        self._n_cols += 1
        if self._col_names is not None:
            self._col_names.append(name)
        if self._highs_names_passed:
            self._h.passColName(col_id, name)
        # Register as a recourse column so :meth:`compact_cuts` (dominance
        # policy) can group retained cuts by the recourse variable they bound.
        self._recourse_cols.add(col_id)
        return col_id

    # -- cut compaction (bound the growing master LP) -------------------

    def compact_cuts(
        self,
        solution: Solution,
        *,
        policy: str = "slack",
        trial_col_values=None,
        tol_rel: float = 1e-7,
        verify: bool = True,
    ) -> dict:
        """Prune retained cut rows to bound the active master LP.

        A cutting-plane master (the Benders master) grows one ``>=`` cut row
        per iteration via :meth:`add_cut_row`; left unpruned its warm
        re-solve time grows super-linearly.  Two selection policies are
        available, both LB-safe (they only drop cuts that do not support the
        certified lower bound) and both belted by the same verify-restore
        rollback:

        ``policy="slack"`` (default):
            Drop the cut rows that are strictly slack (positive primal slack,
            hence zero dual by complementary slackness) at ``solution``,
            keeping the binding ones.  Classification is purely by PRIMAL
            slack of the stored cut against ``solution.col_value``: for a cut
            ``Σ coefs·x >= lower`` the slack is ``Σ coefs·x - lower >= 0``; a
            cut with ``slack <= tol`` is BINDING (kept), one with
            ``slack > tol`` is strictly slack (dropped).  ``tol`` is a per-cut
            relative tolerance scaled by the magnitude of ``lower`` and the
            terms.

        ``policy="dominance"`` (de Matos–Philpott–Finardi / Guigues
        Limited-Memory Level-1):
            At a DEGENERATE optimum almost every cut can be primal-binding
            (slack ≈ 0), so slack-deletion prunes nothing even though many
            cuts are redundant TIES at their recourse group's max value.
            Dominance selection instead groups the retained cuts by the
            recourse variable they bound (the single member of
            ``col_ids ∩ _recourse_cols``, registered by
            :meth:`add_recourse_col`) and, over a WINDOW of recent master
            trial points ``trial_col_values`` (a list of ``col_value`` arrays,
            most-recent last; defaults to ``[solution.col_value]``), keeps for
            each group at each trial point the OLDEST cut that achieves the
            group's max value there (within a relative tolerance).  Every cut
            not a keeper at any trial point is DROPPED — it is dominated (or a
            redundant tie) at every trial point, so the outer approximation of
            the recourse function at those points, and the LB it certifies,
            is unchanged.  A cut whose ``col_ids`` contains no recourse column
            forms its own singleton group and is always kept (generic
            non-Benders use degrades safely to "keep all").

        When ``verify`` (default), after deleting rows the master is re-solved
        and its objective compared to the incumbent ``solution.obj``.  A drift
        larger than :data:`_COMPACT_VERIFY_TOL` (relative) means a dropped cut
        was in fact supporting the optimum (a degenerate numerical edge) — the
        deletion is ROLLED BACK by re-appending every dropped cut verbatim and
        re-solving, and the returned dict reports ``restored=True`` with
        ``dropped=0``.  On a well-behaved master the belt never fires.

        Returns ``{"kept": int, "dropped": int, "restored": bool}`` — cut
        counts AFTER the operation (``kept`` == number of retained cut rows
        that remain, ``dropped`` == number removed; on a restore ``kept`` is
        the pre-compaction count and ``dropped`` is 0).
        """
        self._require_built()
        if policy == "slack":
            drop_ids = self._classify_slack_drops(solution, tol_rel)
        elif policy == "dominance":
            drop_ids = self._classify_dominance_drops(solution, trial_col_values, tol_rel)
        else:
            raise ValueError(
                f"compact_cuts: unknown policy {policy!r} (expected 'slack' or 'dominance')"
            )
        return self._apply_cut_drops(drop_ids, float(solution.obj), verify)

    def _classify_slack_drops(self, solution: Solution, tol_rel: float) -> list[int]:
        """Return the cut row ids strictly slack at ``solution`` (slack policy)."""
        x = solution.col_value
        drop_ids: list[int] = []
        for row_id, (col_ids, coefs, lower) in self._cut_rows.items():
            ax = 0.0
            abs_terms = 0.0
            for i, c in zip(col_ids, coefs):
                term = c * float(x[i])
                ax += term
                abs_terms += abs(term)
            slack = ax - lower
            tol = tol_rel * max(1.0, abs(lower), abs_terms)
            if slack > tol:
                drop_ids.append(row_id)  # strictly slack — drop candidate
        return drop_ids

    def _classify_dominance_drops(
        self, solution: Solution, trial_col_values, tol_rel: float
    ) -> list[int]:
        """Return the dominated cut row ids (dominance policy).

        Groups the retained cuts by their recourse column ``η_r`` and, over the
        window of trial points, keeps per group the oldest cut that imposes the
        TIGHTEST lower bound on ``η_r`` at each trial point (the active /
        dominant cut there); every other cut is dropped.

        A Benders optimality cut ``η_r − Σ slope·f >= rhs`` is stored as
        ``(col_ids, coefs, lower)`` with the recourse column carrying coef
        ``+1`` and the ``f`` columns carrying ``−slope``; it constrains
        ``η_r >= rhs + Σ slope·f``.  At a trial point ``x_t`` the lower bound
        the cut imposes on ``η_r`` is therefore ::

            d = rhs + Σ slope·f
              = lower − Σ_{i ∈ non-recourse cols} coef_i · x_t[i]

        (the recourse column's own ``+1·η_t`` term is EXCLUDED — it is common to
        every cut in the group, so it cancels in the comparison and, more
        importantly, must not be mixed in: including it would rank cuts by their
        SLACK at ``x_t`` and keep the most-slack cut instead of the binding
        one).  The dominant cut at ``x_t`` is the one with the greatest ``d``;
        keeping it preserves ``η_r``'s active lower bound there, so the master
        optimum — and the certified LB — is unchanged.  See :meth:`compact_cuts`.
        """
        # Assemble the trial-point window; always include the incumbent as the
        # latest point (most-recent last).
        if trial_col_values is None:
            trials = [solution.col_value]
        else:
            trials = list(trial_col_values)
            latest = solution.col_value
            if not trials or trials[-1] is not latest:
                trials.append(latest)
        if not trials:
            trials = [solution.col_value]

        # Group retained cuts by their recourse column.  A cut with no recourse
        # column is its own singleton group (keyed by a unique sentinel) so it
        # is always kept (generic non-Benders use degrades safely to keep-all).
        groups: dict[object, list[int]] = {}
        for row_id, (col_ids, _coefs, _lower) in self._cut_rows.items():
            recourse = [c for c in col_ids if c in self._recourse_cols]
            if len(recourse) == 1:
                key: object = recourse[0]
            else:
                # 0 (generic non-Benders) or >1 (ill-formed cut) → singleton.
                key = ("__singleton__", row_id)
            groups.setdefault(key, []).append(row_id)

        keep_ids: set[int] = set()
        for group_key, group_rows in groups.items():
            # Sort by row id so "oldest" (smallest id) is deterministic.
            group_rows.sort()
            recourse_col = group_key if not isinstance(group_key, tuple) else None
            for x in trials:
                best_d = -math.inf
                best_abs = 0.0
                dvals: dict[int, float] = {}
                for row_id in group_rows:
                    col_ids, coefs, lower = self._cut_rows[row_id]
                    # d = lower − Σ_{non-recourse cols} coef·x_t (the lower bound
                    # this cut imposes on η_r at x_t); the recourse column's own
                    # term is excluded so cuts are ranked by tightness, not slack.
                    d = float(lower)
                    a = abs(float(lower))
                    for i, c in zip(col_ids, coefs):
                        if i == recourse_col:
                            continue
                        term = c * float(x[i])
                        d -= term
                        a += abs(term)
                    dvals[row_id] = d
                    if d > best_d:
                        best_d = d
                    if a > best_abs:
                        best_abs = a
                tol = tol_rel * max(1.0, abs(best_d), best_abs)
                # Oldest cut (smallest row id, group_rows is sorted) imposing the
                # tightest bound within tol is the keeper at this trial point.
                for row_id in group_rows:
                    if dvals[row_id] >= best_d - tol:
                        keep_ids.add(row_id)
                        break

        return [r for r in self._cut_rows if r not in keep_ids]

    def _apply_cut_drops(self, drop_ids: list[int], obj0: float, verify: bool) -> dict:
        """Delete ``drop_ids`` with the shared verify-restore belt.

        Common tail for both selection policies: snapshot the dropped defs,
        delete the rows, re-solve, and roll back (re-append every dropped cut
        verbatim) if the objective drifts past :data:`_COMPACT_VERIFY_TOL`.
        """
        n_total = len(self._cut_rows)
        if not drop_ids:
            # Nothing to drop → no-op (leave the LP untouched).
            return {"kept": n_total, "dropped": 0, "restored": False}

        # Snapshot the dropped cut defs BEFORE mutating, so the verify-restore
        # belt can re-add them verbatim if the deletion moved the optimum.
        dropped_defs = [self._cut_rows[r] for r in drop_ids]
        dropped_count = len(drop_ids)
        kept_before = n_total - dropped_count

        self._delete_cut_rows(drop_ids)

        if verify:
            sol2 = self.solve()
            drift = abs(float(sol2.obj) - obj0) / max(1.0, abs(obj0))
            if drift > _COMPACT_VERIFY_TOL:
                # Degenerate edge: a dropped cut was actually supporting the
                # optimum.  Roll back — re-append every dropped cut verbatim
                # and re-solve to restore the certified LP.
                for col_ids, coefs, lower in dropped_defs:
                    self.add_cut_row(col_ids, coefs, lower)
                self.solve()
                return {
                    "kept": kept_before + dropped_count,
                    "dropped": 0,
                    "restored": True,
                }

        return {"kept": kept_before, "dropped": dropped_count, "restored": False}

    def _delete_cut_rows(self, row_ids) -> None:
        """Delete the given cut rows from the live LP and repair bookkeeping.

        Deletes ONLY appended cut rows (ids ``>= _first_cut_row``).  HiGHS
        compacts the remaining rows down after a ``deleteRows``, so every
        surviving row id above a deleted one shifts down by the count of
        deleted ids below it; this method remaps ``_cut_rows`` keys and
        rebuilds ``_row_names`` accordingly, and decrements ``_n_rows``.
        Build-time rows (``[0, _first_cut_row)``) are guaranteed untouched
        because every deleted id is ``>= _first_cut_row``, so their positions
        — and hence ``constraint_dual`` / named-row reads — are preserved.
        """
        ids = sorted({int(r) for r in row_ids})
        if not ids:
            return
        # Guard: never delete a build-time row (would corrupt named-row /
        # constraint_dual reads and the fixed-size autoscale side vectors).
        assert self._first_cut_row is not None and ids[0] >= self._first_cut_row, (
            f"_delete_cut_rows: refusing to delete build-time row(s); "
            f"ids={ids}, first_cut_row={self._first_cut_row}"
        )
        # Guard: row deletion invalidates the absolute row-index arrays that
        # back tracked mutable Params.  The Benders master has none; this only
        # fires on misuse of the primitive on a param-tracked WarmProblem.
        if self._mutable_params or self._param_cells:
            raise RuntimeError(
                "_delete_cut_rows: cannot delete rows on a WarmProblem with "
                "tracked mutable Params (_mutable_params / _param_cells "
                "non-empty) — the stored absolute row indices would be "
                "corrupted by the HiGHS row compaction."
            )
        self._require_built()
        # deleteRows(num, indices_i32) — verified against the highspy binding.
        self._h.deleteRows(len(ids), np.asarray(ids, dtype=np.int32))
        self._n_rows -= len(ids)

        drop_set = set(ids)
        # Rebuild _row_names index-aligned to the surviving rows (drop the
        # deleted positions, preserve order).
        if self._row_names is not None:
            self._row_names = [nm for i, nm in enumerate(self._row_names) if i not in drop_set]

        # Remap _cut_rows: HiGHS compacts, so a surviving row at old id ``r``
        # moves to ``r - (#deleted ids < r)``.  Build-time ids (< first_cut)
        # are unaffected since every deleted id is >= first_cut.
        def _shift(r: int) -> int:
            return r - sum(1 for d in ids if d < r)

        self._cut_rows = {
            _shift(r): defn for r, defn in self._cut_rows.items() if r not in drop_set
        }
        # The first-cut boundary is a build-time position and is <= every
        # surviving cut id after the shift; it does not move (deletions are
        # all >= it, and _shift on it would subtract 0).  Leave it as-is; if
        # no cuts remain it still correctly marks where cuts begin.

    # -- Param-tracked auto-update --------------------------------------

    def declare_mutable(self, *param_names: str) -> None:
        """Declare a set of :class:`Param` names whose values should be
        tracked into LP cells, so :meth:`update_param` can later push
        new values into the live HiGHS instance via ``changeCoeff``.

        MUST be called BEFORE the first :meth:`solve`.  Tracking is
        opt-in: Params not declared here pay no bookkeeping cost.

        Pass the same names that the Params carry on their ``.name``
        field — typically the FlexData attribute name (``"p_inflow"``,
        ``"p_penalty_up"`` etc.).

        Raises ``ValueError`` for the name of a Param used as an
        ``add_var`` ``lower`` / ``upper`` bound: bound Params are
        resolved at ``add_var`` and not tracked (a later update would
        leave the bounds stale) — use :meth:`set_col_bounds` instead.
        """
        if self._h is not None:
            raise RuntimeError(
                "declare_mutable must be called before solve(); the LP "
                "has already been built and tracking is fixed."
            )
        for n in param_names:
            if not isinstance(n, str):
                raise TypeError(
                    f"declare_mutable: param names must be strings, got {type(n).__name__}"
                )
            self._reject_bound_param("declare_mutable", n)
            self._mutable_params.add(n)

    def _reject_bound_param(self, caller: str, param_name: str) -> None:
        """Raise when ``param_name`` was used as an ``add_var`` bound.

        Bound Params are resolved to per-column numbers at
        :meth:`Problem.add_var` time and are not tracked into the LP, so
        updating one through the Param auto-update path would silently
        leave the column bounds stale.
        """
        users = [v.name for v in self._p._vars.values() if param_name in v.bound_param_names]
        if users:
            raise ValueError(
                f"{caller}({param_name!r}): Param {param_name!r} is used as a "
                f"variable bound (add_var lower/upper of {users}); bound Params "
                f"are resolved at add_var and not tracked; use set_col_bounds "
                f"to change column bounds on a built problem"
            )

    def set_output_flag(self, enabled: bool) -> None:
        """Enable or disable HiGHS' native solve log for this problem.

        ``enabled=False`` mutes the per-solve HiGHS output (the
        ``output_flag`` HiGHS option) for THIS WarmProblem across all of
        its cold / warm / retry solves — callers that drive many parallel
        sub-solves (Benders regions, Lagrangian subproblems) use this to
        keep stdout clean and emit their own concise progress log instead.

        May be called either before the first :meth:`solve` (the flag is
        applied when the HiGHS handle is built) or after it (applied to the
        live handle immediately).  The preference persists on the handle,
        so a single call suffices for the whole lifetime.
        """
        self._output_flag = bool(enabled)
        if self._h is not None:
            self._h.setOptionValue("output_flag", bool(enabled))

    def update_param(self, param_name: str, new_param: Param | float | int) -> None:
        """Replace the values of a tracked Param.  Every LP cell whose
        coefficient was originally a function of ``param_name`` is
        re-computed from the new Param's values and pushed via
        ``h.changeCoeff``.

        ``new_param`` must be either a scalar (broadcast to all tracked
        cells) or a :class:`Param` whose dim signature matches the
        signature recorded for that Param at build time.

        Raises if ``param_name`` was not in :meth:`declare_mutable`'s
        list (silent corruption is worse than a hard error), or if it
        names a Param used as an ``add_var`` bound (bound Params are
        resolved at ``add_var`` and not tracked; use
        :meth:`set_col_bounds`).

        Scope, which the caller must respect:

        * It updates **tracked matrix cells only**.  Contributions of the
          Param to the objective, to row bounds (RHS) or to column bounds
          are NOT updated, nor are cells reached through an anonymous
          composite Param that carries no link to ``param_name``.  The
          caller must ensure that the Param reaches the LP only through
          the matrix.  When no cell of the matrix depends on it, nothing
          happens.
        * Values are matched to the cells **by the Param's dim labels**
          (a join on the labels recorded at build); cells whose labels are
          missing from ``new_param`` get ``0.0``.  A Param whose labels
          shifted (e.g. a rolled time axis) is therefore misplaced, not
          re-aligned by position.  Inside a :func:`Lag` a cell gets the
          value of the step it came from.
        * Where a cell does not tell its label, because a :func:`Sum` took
          away one of the Param's dims or a Lag looks at several steps,
          this raises, and the LP stays as it is.  One case is known
          still: when all old values were equal, a number (not a Param)
          can replace them.
        * Values are in user space; the cached factors carry the Layer-2
          side vectors, and the small-value floor is judged on the
          user-space magnitude, as at build.
        """
        self._require_built()
        self._reject_bound_param("update_param", param_name)
        if param_name not in self._mutable_params:
            raise ValueError(
                f"update_param({param_name!r}): not declared mutable; "
                f"call declare_mutable({param_name!r}) before the first "
                f"solve(). Declared: {sorted(self._mutable_params)}"
            )
        if param_name in self._untracked_params:
            raise ValueError(
                f"update_param({param_name!r}): {self._untracked_params[param_name]}.  Rebuild the Problem "
                "with the new values instead."
            )
        cells = self._param_cells.get(param_name)
        if cells is None or cells["rows"].size == 0:
            # No cell of the matrix depends on the Param.
            return

        rows = cells["rows"]
        cols = cells["cols"]
        n = rows.size
        # ``changeCoeff`` sets a whole cell, so a cell reached by two tracked
        # coefficients (a Var whose rows share a column, or the Param in two
        # terms of one row) would keep only the last one written.
        n_cells = np.unique(
            np.stack([np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)]), axis=1
        )
        if n_cells.shape[1] != n:
            raise ValueError(
                f"update_param({param_name!r}): {n - n_cells.shape[1]} LP cell(s) are reached by more "
                "than one tracked coefficient (a Var whose rows share a column, or the Param in two "
                "terms of one row); a per-cell update cannot express their sum.  Rebuild the Problem "
                "with the new values instead."
            )

        # Resolve new value for every tracked cell.
        if isinstance(new_param, (int, float)):
            new_vals = np.full(n, float(new_param), dtype=np.float64)
        elif isinstance(new_param, Param):
            if cells["labels_unknown"]:
                raise ValueError(
                    f"update_param({param_name!r}): {_UNKNOWN_LABELS}.  All its old values were equal, so a "
                    "single number can replace them.  Rebuild the Problem with the new values instead."
                )
            sig = cells["dim_signature"]
            if tuple(new_param.dims) != sig:
                raise ValueError(
                    f"update_param({param_name!r}): new_param dims "
                    f"{new_param.dims} differ from the originally tracked "
                    f"signature {sig}"
                )
            if not sig:
                new_vals = np.full(n, float(new_param.frame["value"][0]), dtype=np.float64)
            else:
                # Position-aligned lookup via a left-join on the cached
                # per-cell dim_keys frame.  We add a stable row index
                # so we can re-sort the join output back into cell
                # order.
                dim_keys: pl.DataFrame = cells["dim_keys"]
                _sig_on = list(sig)
                _dk_lhs = dim_keys.with_row_index("__rid")
                _dk_lhs, _np_rhs = _align_enum_join_keys(_dk_lhs, new_param.frame, _sig_on)
                lookup = _dk_lhs.join(_np_rhs, on=_sig_on, how="left").sort("__rid")
                new_vals = lookup["value"].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
        else:
            raise TypeError(
                f"update_param({param_name!r}): new_param must be Param "
                f"or scalar, got {type(new_param).__name__}"
            )

        # Apply direction-aware update.  For numerator entries
        # (direction == +1) the new coefficient is factor × new_value.
        # For denominator entries (direction == -1) it is
        # factor / new_value.  ``factor`` was recorded at build time as
        # old_coef / old_value (numerator) or old_coef × old_value
        # (denominator), so this product / quotient recovers the
        # correct cell value with no further bookkeeping.
        directions = cells["direction"]  # int8 ndarray, +1 or -1
        factor = cells["factor"]
        # Numerator path (most common).
        new_coefs = factor * new_vals
        if (directions != 1).any():
            denom_mask = directions == -1
            # avoid division by zero — treat as 0 update
            safe_vals = np.where(denom_mask & (new_vals == 0.0), 1.0, new_vals)
            denom_coefs = factor / safe_vals
            denom_coefs = np.where(denom_mask & (new_vals == 0.0), 0.0, denom_coefs)
            new_coefs = np.where(denom_mask, denom_coefs, new_coefs)

        # Mirror the initial-build small-coefficient cutoff on the warm
        # in-place path: any updated matrix coefficient that newly lands
        # in ``(0, threshold)`` is floored to exactly 0.0 before it
        # reaches HiGHS, exactly as ``sorted_v`` / ``val64`` are floored
        # at build time.  No-op when the threshold is 0.0 (default), so
        # warm updates stay byte-identical with the cutoff off.
        # ``factor`` was cached from the scaled (Layer-2 baked) coefficient,
        # so ``new_coefs`` is scaled: judge the floor on the user-space
        # magnitude ``|coef| / (rf[row]·cf[col])``, as at build.
        _coef_zero_thr = float(getattr(self._p, "coef_zero_threshold", 0.0) or 0.0)
        if _coef_zero_thr > 0.0:
            _m_uns = _layer2_matrix_unscale(
                rows, cols, self._p._layer2_row_factor, self._p._layer2_col_factor
            )
            new_coefs = _floor_small_coefs(new_coefs, _coef_zero_thr, _m_uns)

        h = self._h
        rows_list = rows.tolist()
        cols_list = cols.tolist()
        coefs_list = new_coefs.tolist()
        for r, c, v in zip(rows_list, cols_list, coefs_list):
            h.changeCoeff(r, c, v)

    # -- semantic-key lookups --------------------------------------------

    def col_id_of_var(self, var_name: str, dims: tuple | dict | None = None) -> int | np.ndarray:
        """Return the col_id(s) for a variable.

        ``dims=None`` returns every col_id in the variable's family
        (numpy array, ordered by the var's declaration order).
        ``dims`` as a tuple of dim values returns the single col_id for
        that one cell (a python int).  ``dims`` as a dict
        ``{dim_name: value}`` is a partial filter — returns a numpy
        array of the matching col_ids.
        """
        v = self._p._vars[var_name]
        f = v.frame
        if dims is None:
            return f["col_id"].to_numpy()
        if isinstance(dims, tuple):
            if len(dims) != len(v.dims):
                raise ValueError(
                    f"col_id_of_var({var_name!r}): expected "
                    f"{len(v.dims)} dim values for {v.dims}, "
                    f"got {len(dims)}"
                )
            mask = pl.lit(True)
            for d, val in zip(v.dims, dims):
                mask = mask & (pl.col(d) == val)
            sel = f.filter(mask)
            if sel.height != 1:
                raise KeyError(f"col_id_of_var({var_name!r}, {dims!r}): matched {sel.height} rows")
            return int(sel["col_id"][0])
        if isinstance(dims, dict):
            mask = pl.lit(True)
            for d, val in dims.items():
                if d not in v.dims:
                    raise ValueError(f"col_id_of_var({var_name!r}): {d!r} not in dims {v.dims}")
                mask = mask & (pl.col(d) == val)
            return f.filter(mask)["col_id"].to_numpy()
        raise TypeError(f"dims must be None, tuple or dict, got {type(dims).__name__}")

    def row_id_of_cstr(self, cstr_name: str, axis: tuple | dict | None = None) -> int | np.ndarray:
        """Return the row_id(s) for a constraint family.  Mirrors
        :meth:`col_id_of_var`."""
        self._require_built()
        meta = self._cstr_meta[cstr_name]
        base = meta["base_row"]
        over = meta["over"]
        if over is None:
            return int(base)
        if axis is None:
            return np.arange(base, base + over.height, dtype=np.int64)
        if isinstance(axis, tuple):
            cols = list(over.columns)
            if len(axis) != len(cols):
                raise ValueError(
                    f"row_id_of_cstr({cstr_name!r}): expected "
                    f"{len(cols)} axis values, got {len(axis)}"
                )
            mask = pl.lit(True)
            for d, val in zip(cols, axis):
                mask = mask & (pl.col(d) == val)
            with_rid = over.with_columns(_rid=pl.int_range(0, over.height, dtype=pl.Int64))
            sel = with_rid.filter(mask)
            if sel.height != 1:
                raise KeyError(
                    f"row_id_of_cstr({cstr_name!r}, {axis!r}): matched {sel.height} rows"
                )
            return int(base + sel["_rid"][0])
        if isinstance(axis, dict):
            mask = pl.lit(True)
            for d, val in axis.items():
                if d not in over.columns:
                    raise ValueError(
                        f"row_id_of_cstr({cstr_name!r}): {d!r} not in over {over.columns}"
                    )
                mask = mask & (pl.col(d) == val)
            with_rid = over.with_columns(_rid=pl.int_range(0, over.height, dtype=pl.Int64))
            return base + with_rid.filter(mask)["_rid"].to_numpy().astype(np.int64)
        raise TypeError(f"axis must be None, tuple or dict, got {type(axis).__name__}")

    # -- solve -----------------------------------------------------------

    def solve(
        self,
        *,
        options: dict | None = None,
        retry_on_unknown: bool = False,
        pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None] | None = None,
    ) -> Solution:
        """Solve the LP.  First call builds the LP from scratch (same
        pipeline as :meth:`Problem.solve`); subsequent calls just run
        HiGHS again on the (possibly updated) live model.

        ``options`` is honoured on the FIRST solve only — subsequent
        solves use the same HiGHS instance.  To change options on a
        rebuilt LP, drop the WarmProblem and create a new one.

        ``pre_run_check`` (see :meth:`Problem.solve`) is called on the FIRST
        solve only, after the build and before the names decision and
        ``run()``, with the same ranges keys, built from the canonical
        matrix this build holds.  A re-solve of the built instance does not
        call it: its ranges are not re-derived after updates.

        ``retry_on_unknown`` (default ``False`` → byte-identical to the
        legacy path for every existing caller) enables a warm-restart
        retry: the solver runs WARM first (retaining the basis so dual
        simplex hot-starts after rows appended via :meth:`add_cut_row`);
        only if the warm run does NOT return a certified ``kOptimal`` —
        i.e. a stale-basis transient (kUnknown / kSolveError) or a
        spurious kUnbounded / kInfeasible / primal-infeasible miss — do we
        drop the basis with ``clearSolver()`` and re-run ONCE (the proven
        cold fallback) to re-certify the true status; if that cold run is
        still ``kUnknown``, it passes the instance's own LP back to HiGHS and
        runs once more.  Used by the Benders
        master, which appends a cut each iteration; on a well-scaled
        master the warm path stays ``kOptimal`` and the fallback never
        fires.
        """
        if self._h is None:
            self._initial_build(options=options, pre_run_check=pre_run_check)
        else:
            # A re-solve of an instance with an explicit ``threads`` count: HiGHS' task scheduler is
            # process-global, and another Highs may have re-initialised it with a different count since this
            # instance last ran (e.g. ``prewarm_global_scheduler(1)`` before a parallel pass over other
            # instances).  ``run()`` then rejects the option ("global scheduler has already been initialized
            # to use N threads").  Re-initialise it for this instance first, as the first build does.  Only
            # call this while no other Highs instance is running.
            self._repin_scheduler()
        # subsequent: just rerun
        h = self._h
        # Idempotent: installs once on the first solve, no-ops on reuse.
        route_highs_log_to_stdout(h)
        self._pass_names_if_options_need_them()
        h.run()
        if retry_on_unknown and h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            # The warm re-solve did NOT return a certified optimum.  Appending
            # a >= cut row off a retained basis can leave HiGHS in a transient
            # non-optimal state — kUnknown / kSolveError (status not determined),
            # but also a spurious kUnbounded / kInfeasible / primal-infeasible
            # kOptimal-miss off the stale basis.  Drop the basis with
            # ``clearSolver()`` and re-presolve ONCE from cold (the proven
            # fallback): this re-certifies the true status.  Callers that expect
            # optimality (the Benders master) thus pay the cold cost only when
            # the warm path failed to certify, never on the hot common case.
            h.clearSolver()
            h.run()
            if h.getModelStatus() == highspy.HighsModelStatus.kUnknown:
                # The cold run did not determine the status either.  clearSolver() keeps solver state that a badly
                # scaled LP can carry into the cold run (a few rows left just outside the tolerance after the
                # clean-up solve); passing the instance's own LP back replaces that state.  The LP, its names and
                # the options are unchanged, so column and row ids stay valid.
                h.passModel(h.getLp())
                h.run()
        return self._build_solution(h)

    def pass_names_to_highs(self) -> None:
        """Pass the column / row names to the live HiGHS instance now.

        Idempotent (a no-op once the names are there, which is always the
        case under ``highs_names="always"``).  Call it before reading names
        back from HiGHS or writing a HiGHS file that should carry them
        (``writeModel``, ``writeSolution``, ``writeBasis``) when the
        WarmProblem was built with ``"auto"`` or ``"never"``.  Rows and
        columns appended later (:meth:`add_cut_row`,
        :meth:`add_recourse_col`) then pass their names as they are added."""
        self._require_built()
        if self._highs_names_passed:
            return
        _pass_warm_names(self._h, self._col_names, self._row_names)
        self._highs_names_passed = True

    def _solution_name_passer(self) -> Callable[[], None] | None:
        """``Solution.pass_names_to_highs`` hook.  Holds the WarmProblem only
        weakly, so a kept Solution does not keep the build alive."""
        if self._highs_names_passed:
            return None
        wp_ref = weakref.ref(self)
        h, col_names, row_names = self._h, self._col_names, self._row_names

        def passer() -> None:
            wp = wp_ref()
            if wp is not None and wp._h is h:
                wp.pass_names_to_highs()
            else:
                _pass_warm_names(h, col_names, row_names)

        return passer

    def _pass_names_if_options_need_them(self) -> None:
        if self._highs_names != "auto" or self._highs_names_passed:
            return
        if highs_options_need_names(self._h):
            self.pass_names_to_highs()

    def _live_highs_option(self, name: str, default):
        """The live HiGHS handle's value of option ``name`` (``default``
        when it cannot be read)."""
        try:
            got = self._h.getOptionValue(name)
        except Exception:  # noqa: BLE001 — an unknown option reads as default
            return default
        if isinstance(got, tuple):
            status, val = got
            ok_status = getattr(highspy.HighsStatus, "kOk", None)
            if ok_status is not None and status != ok_status:
                return default
            return val
        return got

    def _repin_scheduler(self) -> None:
        """``resetGlobalScheduler`` before a re-solve when this instance sets ``threads`` (> 0): the next
        ``run()`` initialises the process-global scheduler with this instance's count."""
        try:
            got = self._h.getOptionValue("threads")
            threads = got[1] if isinstance(got, tuple) else got
            if int(threads) > 0:
                self._h.resetGlobalScheduler(False)
        except Exception:  # noqa: BLE001 — best-effort, as the build-time reset
            pass

    def _build_solution(self, h) -> Solution:
        """Read the live HiGHS handle into a :class:`Solution` (shared by
        the warm path and the cold-fallback retry in :meth:`solve`)."""
        sol = h.getSolution()
        status_ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        col_value = np.asarray(sol.col_value, dtype=np.float64)
        row_dual = (
            np.asarray(sol.row_dual, dtype=np.float64) if sol.row_dual else np.zeros(self._n_rows)
        )
        col_dual = (
            np.asarray(sol.col_dual, dtype=np.float64) if sol.col_dual else np.zeros(self._n_cols)
        )
        return Solution(
            optimal=status_ok,
            obj=h.getObjectiveValue() + self._obj_offset,
            col_value=col_value,
            row_dual=row_dual,
            col_dual=col_dual,
            col_names=self._col_names,
            row_names=self._row_names,
            vars=dict(self._p._vars),
            highs=h,
            highs_names_passed=self._highs_names_passed,
            highs_name_passer=self._solution_name_passer(),
            obj_offset=self._obj_offset,
            objective_scale=self._p._obj_scale,
            constraints=self._cstr_index,
        )

    def solve_with_fallback(self, fallback_options: dict) -> tuple[Solution, str]:
        """Solve; on a non-optimal primary, retry ONCE under
        ``fallback_options`` and restore the prior option values.

        Runs :meth:`solve` first.  If it certifies ``kOptimal`` the
        solution is returned as ``(solution, "primary")`` and the options
        are never touched.  Otherwise each ``fallback_options`` entry is
        applied to the live HiGHS handle via ``setOptionValue``
        (``solve(options=...)`` is honoured on the FIRST solve only — a
        live-handle write is the only way to change options on a built
        model), the retained solver state is dropped with
        ``clearSolver()`` (so options like ``solver`` / ``presolve`` take
        effect from cold, and no stale basis biases the retry), the model
        is re-run once, and the prior option values are RESTORED — a
        later plain :meth:`solve` sees the original configuration.
        Returns ``(solution, "fallback")`` with the retry's solution,
        optimal or not: the caller decides what a still-failing fallback
        means.

        Objective-valued fallback options are read in user units (as at
        the build), with the ``user_objective_scale``
        the retry runs under: the fallback's own value, else the live
        handle's.

        Raises ``ValueError`` on an unknown option name or a rejected
        option value; any options already changed are restored first.
        """
        sol = self.solve()
        if sol.optimal:
            return sol, "primary"
        h = self._h
        ok_status = getattr(highspy.HighsStatus, "kOk", None)
        # Objective-valued fallback options in HiGHS' units, with the
        # ``user_objective_scale`` the retry runs under: the fallback's own
        # value, else the live handle's.
        fallback_options = _highs_objective_options(
            self._p,
            fallback_options,
            {"user_objective_scale": self._live_highs_option("user_objective_scale", 0)}
            | dict(fallback_options or {}),
        )
        prior: dict = {}
        try:
            for key, val in fallback_options.items():
                status, prev = h.getOptionValue(key)
                if ok_status is not None and status != ok_status:
                    raise ValueError(f"solve_with_fallback: unknown HiGHS option {key!r}")
                prior[key] = prev
                status = h.setOptionValue(key, val)
                if ok_status is not None and status != ok_status:
                    raise ValueError(
                        f"solve_with_fallback: HiGHS rejected option {key}={val!r} "
                        f"(status={status!r})"
                    )
            h.clearSolver()
            self._pass_names_if_options_need_them()
            h.run()
            return self._build_solution(h), "fallback"
        finally:
            # Restore-only-what-was-recorded: a key that failed the
            # getOptionValue existence check above was never changed and
            # never recorded, so this cannot write junk back.
            for key, prev in prior.items():
                h.setOptionValue(key, prev)

    # -- internals -------------------------------------------------------

    def _require_built(self) -> None:
        if self._h is None:
            raise RuntimeError("WarmProblem: must call solve() once before update_*().")

    @staticmethod
    def _resolve_rhs_vec(new_param, meta: dict, cstr_name: str) -> np.ndarray:
        """Compute a length-row_count RHS vector aligned to the constraint's
        original ``over`` axis order.

        ``meta`` is the WarmProblem._cstr_meta entry; we read ``over`` and
        ``row_count``.
        """
        over: pl.DataFrame | None = meta["over"]
        row_count: int = meta["row_count"]

        if isinstance(new_param, (int, float)):
            return np.full(row_count, float(new_param), dtype=np.float64)
        if isinstance(new_param, np.ndarray):
            if new_param.size != row_count:
                raise ValueError(
                    f"update_rhs({cstr_name!r}): array length "
                    f"{new_param.size} != row count {row_count}"
                )
            return new_param.astype(np.float64, copy=False)
        if isinstance(new_param, Param):
            if over is None:
                return np.full(row_count, float(new_param.frame["value"][0]), dtype=np.float64)
            missing = [d for d in new_param.dims if d not in over.columns]
            if missing:
                raise ValueError(
                    f"update_rhs({cstr_name!r}): new_param has "
                    f"dims {missing} not in over "
                    f"{over.columns}"
                )
            if not new_param.dims:
                return np.full(row_count, float(new_param.frame["value"][0]), dtype=np.float64)
            # Hot path: most rolling-horizon callers pass a Param whose
            # frame is already in ``over``-row order with the same dim
            # values.  Detect that and skip the join entirely.
            on = list(new_param.dims)
            param_frame = new_param.frame
            # Compared on every call: the labels of this Param say nothing
            # about those of the next one.
            if set(on) == set(over.columns) and _same_labels(param_frame, over, on):
                return param_frame["value"].to_numpy().astype(np.float64, copy=False)
            # Fallback — join on dims; left-join preserves over-frame
            # order so the resulting "value" column is row-aligned.
            over_a, pf_a = _align_enum_join_keys(over, param_frame, on)
            j = over_a.join(pf_a, on=on, how="left", maintain_order="left")
            return j["value"].fill_null(0.0).to_numpy().astype(np.float64, copy=False)
        raise TypeError(
            f"update_rhs({cstr_name!r}): unsupported new_param type {type(new_param).__name__}"
        )

    def _initial_build(
        self,
        *,
        options: dict | None,
        pre_run_check: Callable[[dict, highspy.Highs], Mapping[str, Any] | None] | None = None,
    ) -> None:
        """Run the same pipeline as :meth:`Problem.solve` up to
        ``passModel``.  Stores ``self._h`` and the row/col metadata maps
        for later updates.

        Stage B3: the bulk LP build (LHS CSC, RHS, obj, bounds) is now
        delegated to :meth:`Problem.canonicalise` — the same canonical
        matrix consumed by ``write_mps`` and ``_build_lp_arrays``.  The
        Layer-2 side vectors are already baked into ``m.val`` /
        ``m.col_obj`` / ``m.row_lb`` / ``m.row_ub`` per orchestrator
        decision D8, so this method does NOT re-multiply.

        A SEPARATE second pass over ``_cstrs`` rebuilds the tracked-
        source ``_param_cells`` map.  Only terms with a non-empty
        ``param_sources`` are touched; the per-term collect cost is
        bounded by the (typically tiny) declared-mutable set.  The
        factor cached per cell is the SCALED coef so that
        ``update_param`` 's ``factor * new_value^pdir`` formula
        reproduces the post-Layer-2 matrix entry — matching the
        semantics the pre-B3 code maintained inline.
        """
        p = self._p
        _sp_emit, _sp_on = _make_solve_profile_emitter()
        if _sp_on:
            _sp_emit(
                "initial_build_enter",
                n_vars=len(p._vars),
                n_cstrs=len(p._cstrs),
                n_obj_terms=len(p._obj_terms),
                n_mutable_params=len(self._mutable_params),
            )

        # ---- Step 1: bulk LP arrays from the canonical matrix. -----
        # NOTE: internal POLAR_HIGH_WRITE_MPS_PROFILE-gated checkpoints
        # inside ``_build_canonical_matrix`` fire when that env var is
        # also set; we mark the boundary here so the [solve profile]
        # stream brackets the canonicalise cliff cleanly.
        if _sp_on:
            _sp_emit("canonicalise_enter")
        m = p.canonicalise()
        n_cols = m.n_cols
        n_rows = m.n_rows
        if _sp_on:
            _sp_emit(
                "canonicalise_returned",
                n_rows=n_rows,
                n_cols=n_cols,
                nnz=int(m.val.size),
            )

        inf = highspy.kHighsInf
        col_lb_h = np.where(m.col_lb == -np.inf, -inf, m.col_lb).astype(np.float64, copy=False)
        col_ub_h = np.where(m.col_ub == np.inf, inf, m.col_ub).astype(np.float64, copy=False)
        row_lb_h = np.where(m.row_lb == -np.inf, -inf, m.row_lb).astype(np.float64, copy=False)
        row_ub_h = np.where(m.row_ub == np.inf, inf, m.row_ub).astype(np.float64, copy=False)
        if _sp_on:
            _sp_emit("bounds_translated", n_cols=n_cols, n_rows=n_rows)

        # Populate _var_cols (still needed by update_obj_coef / fix_cols /
        # _resolve_dim_tuples).  Cheap: one int64 array per declared var.
        for v in p._vars.values():
            ids = v.frame["col_id"].to_numpy()
            self._var_cols[v.name] = ids.astype(np.int64)
        if _sp_on:
            _sp_emit("var_cols_populated", n_vars=len(p._vars))

        # Use the canonical matrix's col_names verbatim.  Unused slots
        # are empty strings (vs the pre-B3 ``None``); ``passColName`` is
        # skipped for those — same observable effect as the old loop.
        col_names: list[str] = list(m.col_names)
        row_names: list[str] = list(m.row_names)
        if _sp_on:
            _sp_emit(
                "names_snapshotted",
                n_col_names=len(col_names),
                n_row_names=len(row_names),
            )

        # ---- Step 2: per-cstr metadata + tracked-source second pass.
        # The bulk path doesn't need any of this; both loops only fire
        # for warm-update bookkeeping.
        #
        # ``_cstr_meta`` carries the user-declared family shape needed
        # by ``update_rhs`` (and friends).  ``_param_cells`` maps the
        # declared-mutable Params to their LP cells.  Both reuse the
        # same family-walk arithmetic as ``_build_canonical_matrix`` —
        # we only redo the small per-tracked-term collect, NOT the full
        # LHS sweep.
        _rf = p._layer2_row_factor
        _cf = p._layer2_col_factor
        track_acc: dict[str, list[dict]] = {}
        self._cstr_index = p.cstr_index()

        def track_common_value(source, direction, rows, cols, coefs) -> None:
            """Track cells whose labels of the Param are not known.  With one value under all labels each
            coefficient is that value times (or 1 / value times) a known factor, enough for a scalar update."""
            frame = source.frame
            values = [] if frame is None else frame["value"].unique().to_list()
            old = float(values[0]) if len(values) == 1 and values[0] is not None else 0.0
            if old == 0.0 or not np.isfinite(old):
                self._untracked_params[source.name] = _UNKNOWN_LABELS
                return
            track_acc.setdefault(source.name, []).append(
                dict(
                    rows=rows.copy(),
                    cols=cols.copy(),
                    dim_keys=None,
                    factor=coefs / old if direction == 1 else coefs * old,
                    direction=np.full(coefs.size, direction, dtype=np.int8),
                    dim_signature=tuple(getattr(source, "param_dims", source.dims)),
                )
            )

        next_row = 0
        if _sp_on:
            _sp_emit(
                "cstr_meta_loop_start",
                n_cstrs=len(p._cstrs),
                n_mutable_params=len(self._mutable_params),
                has_row_factor=int(_rf is not None),
                has_col_factor=int(_cf is not None),
            )
        # Per-family tracked-work counters (only emitted for families
        # that actually ran the second-pass collect — avoids stderr
        # flooding when tracked work is sparse).  Counts at the
        # checkpoint capture the family's cumulative tracked rows so
        # the ramp is attributable.
        _fam_tracked_total = 0
        _fam_tracked_families = 0
        for _fam_idx, (cname, proto, over) in enumerate(p._cstrs):
            expr, sense = proto.expr, proto.sense

            if over is None:
                row_count = 1
                row_index = pl.DataFrame({"_rid": [0]})
                axis_cols: list[str] = []
            else:
                row_count = int(over.height)
                axis_cols = list(over.columns)
                row_index = over.with_columns(_rid=pl.int_range(0, over.height, dtype=pl.Int64))

            base_row = next_row
            next_row += row_count

            # Stash family metadata (mirrors the pre-B3 cstr_meta dict).
            self._cstr_meta[cname] = {
                "base_row": int(base_row),
                "row_count": int(row_count),
                "sense": sense,
                "over": over,  # may be None for scalar cstr
                "axis_cols": tuple(axis_cols),
            }

            # If no tracked Params are declared OR none of this family's
            # terms reference a mutable one, skip the second-pass collect
            # entirely (zero overhead vs stock Problem.solve).
            if not self._mutable_params:
                continue

            # Per-family tracked-row counter — incremented inside the
            # term loop so the post-family checkpoint can attribute
            # rows added by this family to the track_acc accumulator.
            _fam_tracked_rows = 0
            row_index_lf = row_index.lazy()
            for term in expr.terms:
                if not term.param_sources:
                    continue
                tracked_sources: list[tuple[Param, int]] = [
                    (pobj, pdir)
                    for pobj, pdir in term.param_sources
                    if pobj.name in self._mutable_params
                ]
                if not tracked_sources:
                    continue

                if term.dims:
                    missing = [d for d in term.dims if d not in axis_cols]
                    if missing:
                        # The canonical matrix build already raised on
                        # this; if we got here something is wildly out of
                        # sync.  Reraise with the same error shape.
                        raise ValueError(
                            f"constraint {cname!r}: term has open dims "
                            f"{term.dims}, but constraint axes are "
                            f"{axis_cols}; aggregate {missing} via Sum() "
                            f"before adding."
                        )
                    on = [d for d in term.dims if d in axis_cols]
                    # Prefer LHS prune-down when this term carries both a
                    # Var reference and a multi-atomic Param chain — same
                    # criteria as _build_canonical_matrix / _solve_streaming.
                    # Sum-collapsed terms (var_source=None) fall back to
                    # the original merged-lazy semi-join path verbatim so
                    # the warm-path output matches the canonical build.
                    _lhs_psrc = term.param_sources if isinstance(term.param_sources, list) else None
                    _use_lhs_prune = (
                        term.var_source is not None
                        and _lhs_psrc is not None
                        and len(_lhs_psrc) >= 2
                        and not _prune_down_disabled()
                    )
                    # Block-COO sibling arm — identical dispatch to Sites 1
                    # (_build_canonical_matrix) and 2 (_solve_streaming),
                    # adapted to the warm path.  Fires ONLY when the source
                    # Problem declared dense_axes AND this non-Sum Var×Param
                    # chain matches the dense-suffix contract; default ON
                    # (POLAR_HIGH_DISABLE_BLOCK_COO=1 is the off switch);
                    # bit-identical to the polars path; any shape it can't
                    # reproduce returns None and we fall through to the
                    # UNCHANGED prune-down / semi-join warm arms.
                    #
                    # The warm path needs the per-term dims on the emitted
                    # frame (the prune/fallback arms select ``*term.dims``)
                    # because the downstream param-TRACKING re-joins each
                    # tracked Param on its dims for incremental update_param.
                    # We therefore call the helper with
                    # ``keep_dims=tuple(term.dims)`` so the returned frame
                    # carries ``_rid, col_id, coef, *term.dims`` — the exact
                    # shape ``j = _collect_streaming(plan)`` consumes.  The
                    # helper returns a collected frame whose ``_rid`` is
                    # family-local (it joined the local int-range
                    # ``row_index_lf``), matching the ``abs_rows = base_row +
                    # rids`` bake below; we ``.lazy()`` it so it flows through
                    # ``_collect_streaming`` like the other warm arms.
                    _block_spec = None
                    if not _block_coo_disabled():
                        _block_spec = _block_coo_classify(term, axis_cols, on, p._dense_axes)
                    # See _build_canonical_matrix: a deferred map-effect
                    # Where cannot be carried by the block-COO seed —
                    # bake-before-block (route to prune / fallback) keeps
                    # the warm path byte-identical until Phase C-3.
                    if term.where_map_frames is not None:
                        _block_spec = None
                    # Sum-block-COO sibling arm for the warm path (Site 3).
                    # The warm tracker re-joins each tracked Param on its
                    # dims against the emitted (_rid, col_id, coef,
                    # *term.dims) frame to recover the per-cell old value and
                    # cache factor = coef / old_value (numerator) so
                    # ``update_param`` can recompute factor * new_value.  That
                    # model is exact ONLY when each emitted cell's coef is a
                    # SINGLE product linear in the tracked Param's value AND
                    # every tracked Param's dims are recoverable from the
                    # emitted ``*term.dims`` (= keep) columns.  So we admit
                    # the Sum-block arm here ONLY for the RELABEL shape
                    # (reduce_dims ⊆ var.dims ⇒ every reduce group is
                    # single-element ⇒ coef is one product, bit-identical to
                    # the reduced path) AND only when every tracked Param's
                    # dims ⊆ keep AND keep carries no map-introduced extra
                    # (keep ⊆ var.dims), so the tracker's re-join keys and the
                    # cached factor reproduce the cell exactly.  The combining
                    # shape (coef is a SUM over a reduced dim) and any
                    # tracked Param keyed on a reduced/map dim would make
                    # factor * new_value wrong, so they fall through to the
                    # UNCHANGED reduced ``term.lazy`` warm path (its tracking
                    # is the guaranteed-correct fallback).  Same off switch as
                    # the non-Sum arm.
                    _sum_block_spec = None
                    if _block_spec is None and not _block_coo_disabled():
                        _sum_block_spec = _sum_block_coo_classify(
                            term, axis_cols, on, p._dense_axes
                        )
                        if _sum_block_spec is not None:
                            _keep_set = set(_sum_block_spec["keep"])
                            _var_dims_set = set(_sum_block_spec["var_dims"])
                            _relabel = _sum_is_relabel(
                                term.sum_block_meta.var_source, _sum_block_spec["reduce_dims"]
                            )
                            _keep_in_var = _keep_set.issubset(_var_dims_set)
                            _tracked_ok = all(
                                set(pobj.dims).issubset(_keep_set)
                                for pobj, _pdir in tracked_sources
                            )
                            if not (_relabel and _keep_in_var and _tracked_ok):
                                # Warm-tracker-unsafe ⇒ decline; the reduced
                                # ``term.lazy`` warm path tracks it correctly.
                                _sum_block_spec = None
                    if _block_spec is not None:
                        _verify_dense_sorted(
                            term.var_source.frame,
                            _block_spec["non_dense_dims"],
                            _block_spec["dense_dims"],
                            getattr(term.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        _blk_df = _build_block_coo_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            term.coef_scalar,
                            term.where_frames,
                            _block_spec,
                            keep_dims=tuple(term.dims),
                        )
                        if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                            _blk_wall = time.monotonic() - _t_blk0
                            _n_rows = int(_blk_df.height)
                            _dense = _block_spec["dense_dims"]
                            _nb = _block_spec["dense_card"]
                            _avg = (_n_rows / _nb) if _nb else 0.0
                            sys.stderr.write(
                                f"[block_coo profile]\tphase=block_coo_term"
                                f"\tphase_site=warm"
                                f"\tfamily={cname}\tfamily_idx={_fam_idx}"
                                f"\tterm_idx=0"
                                f"\tdense_dims={','.join(_dense)}"
                                f"\tn_blocks={_nb}"
                                f"\tavg_block_size={_avg:.2f}"
                                f"\twall_s={_blk_wall:.4f}\n"
                            )
                            sys.stderr.flush()
                        plan = _blk_df.lazy()
                    elif _sum_block_spec is not None:
                        # Relabel-shape Sum-block term, tracker-safe (gated
                        # above).  Build with keep_dims=tuple(term.dims) so
                        # the emitted frame carries (_rid, col_id, coef,
                        # *term.dims) — the exact shape the warm tracker's
                        # re-join + ``abs_rows = base_row + rids`` path below
                        # consumes.  A fallback sentinel ⇒ reduced
                        # ``term.lazy`` warm path verbatim.
                        _sm = term.sum_block_meta
                        _verify_dense_sorted(
                            _sm.var_source.frame,
                            _sum_block_spec["non_dense_dims"],
                            _sum_block_spec["dense_dims"],
                            getattr(_sm.var_source, "name", None),
                        )
                        _t_blk0 = time.monotonic()
                        try:
                            _blk_df = _build_sum_block_coo_plan(
                                row_index_lf,
                                axis_cols,
                                _sm,
                                on,
                                _sum_block_spec,
                                keep_dims=tuple(term.dims),
                            )
                            _sum_block_fired = True
                        except _SumBlockCooFallback:
                            _sum_block_fired = False
                        if _sum_block_fired:
                            if os.environ.get("POLAR_HIGH_BLOCK_COO_PROFILE") == "1":
                                _blk_wall = time.monotonic() - _t_blk0
                                _n_rows = int(_blk_df.height)
                                _dense = _sum_block_spec["dense_dims"]
                                _nb = _sum_block_spec["dense_card"]
                                _avg = (_n_rows / _nb) if _nb else 0.0
                                sys.stderr.write(
                                    f"[block_coo profile]\tphase=block_coo_term"
                                    f"\tkind=sum\tphase_site=warm"
                                    f"\tfamily={cname}\tfamily_idx={_fam_idx}"
                                    f"\tterm_idx=0"
                                    f"\tdense_dims={','.join(_dense)}"
                                    f"\tn_blocks={_nb}"
                                    f"\tavg_block_size={_avg:.2f}"
                                    f"\twall_s={_blk_wall:.4f}\n"
                                )
                                sys.stderr.flush()
                            plan = _blk_df.lazy()
                        else:
                            # Reduced-``term.lazy`` fallback — identical to
                            # the final else arm (bake deferred filters, then
                            # the row_index semi-join + inner-join carrying
                            # ``*term.dims`` for the tracker re-join).
                            term_lazy_filtered, _ = _apply_deferred_wheres(
                                term.lazy, term.dims, term.where_frames, term.where_map_frames
                            )
                            rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                            keys_lazy = rl_a.select(on).unique()
                            tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                            plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                                "_rid", "col_id", "coef", *term.dims
                            )
                    elif _use_lhs_prune:
                        plan = _build_lhs_pruned_plan(
                            row_index_lf,
                            axis_cols,
                            term.var_source,
                            _lhs_psrc,
                            on,
                            coef_scalar=term.coef_scalar,
                            where_frames=term.where_frames,
                            where_map_frames=_rebuild_map_frames(term),
                        ).select("_rid", "col_id", "coef", *term.dims)
                        if _sp_on:
                            _sp_emit(
                                "family_term_pruned_down",
                                family=cname,
                                family_idx=_fam_idx,
                                term_idx=0,
                                n_atomics=len(_lhs_psrc),
                            )
                    else:
                        # Bake any deferred Where filters before the
                        # semi-join — fallback path applies them since
                        # prune-down isn't firing here.  Pure-filter then
                        # map-effect (dim-extending), so ``*term.dims``
                        # (which now includes any extras) is satisfied.
                        term_lazy_filtered, _ = _apply_deferred_wheres(
                            term.lazy, term.dims, term.where_frames, term.where_map_frames
                        )
                        rl_a, tl_a = _align_enum_join_keys(row_index_lf, term_lazy_filtered, on)
                        keys_lazy = rl_a.select(on).unique()
                        tl_pruned = tl_a.join(keys_lazy, on=on, how="semi")
                        plan = rl_a.join(tl_pruned, on=on, how="inner").select(
                            "_rid", "col_id", "coef", *term.dims
                        )
                    j = _collect_streaming(plan)
                    if j.height == 0:
                        continue
                    rids = j["_rid"].to_numpy().astype(np.int64, copy=False)
                    cids = j["col_id"].to_numpy().astype(np.int64, copy=False)
                    coefs = j["coef"].to_numpy().astype(np.float64, copy=False)
                    abs_rows = base_row + rids
                    _fam_tracked_rows += int(coefs.size)
                    # The Param-tracker cache stores the SCALED coef so
                    # subsequent mutate-and-resolve cycles produce values
                    # consistent with what ``_build_canonical_matrix``
                    # BAKED into ``m.val`` (Layer 2 side vectors).  Apply
                    # the same row/column factors here at second-pass
                    # collect time so the per-term factor matches the
                    # canonical assembly.
                    if _rf is not None:
                        coefs = coefs * _rf[abs_rows]
                    if _cf is not None:
                        coefs = coefs * _cf[cids]
                    term_dims = tuple(term.dims)
                    for pobj, pdir in tracked_sources:
                        pname = pobj.name
                        if isinstance(pobj, _SummedSource):
                            track_common_value(pobj, pdir, abs_rows, cids, coefs)
                            continue
                        pdims = pobj.dims
                        missing_d = [d for d in pdims if d not in term_dims]
                        if missing_d:
                            track_common_value(pobj, pdir, abs_rows, cids, coefs)
                            continue
                        if pdims:
                            if isinstance(pobj, _LaggedSource):
                                keys_df = pobj.keys_of(j)
                                if keys_df is None:
                                    track_common_value(pobj, pdir, abs_rows, cids, coefs)
                                    continue
                            else:
                                keys_df = j.select(*pdims)
                            _kd_lhs = keys_df.with_row_index("__ridx")
                            _pdims_on = list(pdims)
                            _kd_lhs, _pf_rhs = _align_enum_join_keys(_kd_lhs, pobj.frame, _pdims_on)
                            joined = _kd_lhs.join(_pf_rhs, on=_pdims_on, how="left").sort("__ridx")
                            old_vals = (
                                joined["value"]
                                .fill_null(0.0)
                                .to_numpy()
                                .astype(np.float64, copy=False)
                            )
                            if pdir == 1:
                                safe = np.where(old_vals == 0.0, 1.0, old_vals)
                                factor = np.where(old_vals == 0.0, 0.0, coefs / safe)
                            else:
                                factor = coefs * old_vals
                            track_acc.setdefault(pname, []).append(
                                dict(
                                    rows=abs_rows.copy(),
                                    cols=cids.copy(),
                                    dim_keys=keys_df,
                                    factor=factor,
                                    direction=np.full(coefs.size, pdir, dtype=np.int8),
                                    dim_signature=tuple(pdims),
                                    key_types=dict(pobj.frame.select(*pdims).schema),
                                )
                            )
                        else:
                            old_v = float(pobj.frame["value"][0])
                            if pdir == 1:
                                if old_v == 0.0:
                                    factor = np.zeros_like(coefs)
                                else:
                                    factor = coefs / old_v
                            else:
                                factor = coefs * old_v
                            track_acc.setdefault(pname, []).append(
                                dict(
                                    rows=abs_rows.copy(),
                                    cols=cids.copy(),
                                    dim_keys=None,
                                    factor=factor,
                                    direction=np.full(coefs.size, pdir, dtype=np.int8),
                                    dim_signature=(),
                                )
                            )
                else:
                    # A term without dims stands in every row of the family.
                    j = _collect_streaming(term.lazy.select("col_id", "coef"))
                    if j.height == 0:
                        continue
                    cids = np.tile(j["col_id"].to_numpy().astype(np.int64), row_count)
                    coefs = np.tile(j["coef"].to_numpy().astype(np.float64), row_count)
                    abs_rows = base_row + np.repeat(np.arange(row_count, dtype=np.int64), j.height)
                    _fam_tracked_rows += int(coefs.size)
                    if _rf is not None:
                        coefs = coefs * _rf[abs_rows]
                    if _cf is not None:
                        coefs = coefs * _cf[cids]
                    for pobj, pdir in tracked_sources:
                        track_common_value(pobj, pdir, abs_rows, cids, coefs)

            # Per-family checkpoint — only fires for families that
            # actually accumulated tracked rows.  Keeps stderr volume
            # bounded on large LPs where most families have no tracked
            # terms, while still surfacing the per-family cost when the
            # ramp is concentrated.
            if _sp_on and _fam_tracked_rows:
                _fam_tracked_total += _fam_tracked_rows
                _fam_tracked_families += 1
                _sp_emit(
                    "cstr_family_tracked",
                    fam_idx=_fam_idx,
                    family=cname,
                    row_count=row_count,
                    tracked_rows=_fam_tracked_rows,
                    cum_tracked_rows=_fam_tracked_total,
                )

        if _sp_on:
            _sp_emit(
                "cstr_meta_loop_done",
                n_cstrs=len(p._cstrs),
                tracked_families=_fam_tracked_families,
                tracked_rows_total=_fam_tracked_total,
                track_acc_params=len(track_acc),
            )

        # Consolidate per-Param tracking accumulators.
        for pname, chunks in track_acc.items():
            if not chunks:
                continue
            sig = chunks[0]["dim_signature"]
            same_sig = all(c["dim_signature"] == sig for c in chunks)
            if not same_sig:
                self._untracked_params[pname] = "several Params have this name, with other dims"
                continue
            rows = np.concatenate([c["rows"] for c in chunks])
            cols = np.concatenate([c["cols"] for c in chunks])
            factor = np.concatenate([c["factor"] for c in chunks])
            direction = np.concatenate([c["direction"] for c in chunks])
            labels_unknown = bool(sig) and any(c["dim_keys"] is None for c in chunks)
            if sig and not labels_unknown:
                keys = [c["dim_keys"] for c in chunks]
                if any(k.schema != keys[0].schema for k in keys):
                    # String in one term, Enum in another: take the Param's own types.
                    keys = [k.cast(chunks[0]["key_types"], strict=False) for k in keys]
                dim_keys = pl.concat(keys)
            else:
                dim_keys = None
            self._param_cells[pname] = dict(
                rows=rows,
                cols=cols,
                factor=factor,
                direction=direction,
                dim_signature=sig,
                dim_keys=dim_keys,
                labels_unknown=labels_unknown,
            )

        if _sp_on:
            _sp_emit(
                "track_acc_consolidated",
                n_param_cells=len(self._param_cells),
            )

        # ---- Step 3: assemble HighsLp + passModel. ------------------
        # CSC arrays come straight from the canonical matrix; their
        # dtypes (int32 or int64 based on nnz) were chosen there.
        lp = highspy.HighsLp()
        lp.num_col_ = int(n_cols)
        lp.num_row_ = int(n_rows)
        lp.col_cost_ = m.col_obj.astype(np.float64, copy=False)
        lp.col_lower_ = col_lb_h
        lp.col_upper_ = col_ub_h
        lp.row_lower_ = row_lb_h
        lp.row_upper_ = row_ub_h
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = int(n_cols)
        lp.a_matrix_.num_row_ = int(n_rows)
        lp.a_matrix_.start_ = m.col_ptr
        lp.a_matrix_.index_ = m.row_idx
        lp.a_matrix_.value_ = m.val
        lp.sense_ = (
            highspy.ObjSense.kMaximize if p._obj_sense == "max" else highspy.ObjSense.kMinimize
        )
        # The objective constant is kept out of HiGHS (as in
        # ``Problem._solve_streaming``) and added to the reported objective.
        self._obj_offset = float(p._obj_offset)
        if m.col_int.any():
            kCont = highspy.HighsVarType.kContinuous
            kInt = highspy.HighsVarType.kInteger
            integ_arr = np.where(m.col_int, kInt, kCont)
            lp.integrality_ = integ_arr.tolist()
            del integ_arr
        # ``lp`` holds its own copies of the sentinel-translated bounds; the
        # numpy temporaries are not read again, so free them before
        # passModel copies the LP a second time.
        del col_lb_h, col_ub_h, row_lb_h, row_ub_h
        if _sp_on:
            _sp_emit(
                "lp_assembled",
                n_cols=int(n_cols),
                n_rows=int(n_rows),
                nnz=int(m.val.size),
                has_integers=int(bool(m.col_int.any())),
            )

        h = highspy.Highs()
        if _sp_on:
            _sp_emit("highs_constructed")
        # Objective-valued options mapped to HiGHS' units, in a new dict
        # (never written back: a later fallback translates its own options).
        opts = _highs_objective_options(p, options if options is not None else p._solver_options)
        # See the streaming-solve block — tear the global scheduler
        # down before re-applying ``threads`` / ``parallel`` on the
        # warm-built Highs.
        if opts and ("threads" in opts or "parallel" in opts):
            try:
                h.resetGlobalScheduler(False)
            except Exception:
                pass
        if opts:
            import warnings

            ok_status = getattr(highspy.HighsStatus, "kOk", None)
            for key, val in opts.items():
                try:
                    status = h.setOptionValue(key, val)
                except Exception as exc:
                    warnings.warn(f"HiGHS rejected option {key}={val!r}: {exc}", stacklevel=2)
                    continue
                if ok_status is not None and status != ok_status:
                    warnings.warn(
                        f"HiGHS rejected option {key}={val!r} (status={status!r})", stacklevel=2
                    )
        if _sp_on:
            _sp_emit(
                "highs_options_applied",
                n_opts=(len(opts) if opts else 0),
            )
        # Apply a set_output_flag() preference BEFORE routing the log / the
        # first log call: HiGHS emits the version banner on its first log call
        # (which ``route_highs_log_to_stdout`` can trigger pre-run), so a False
        # preference set here suppresses the banner too — not just the solve
        # log.  The build's own options dict was already applied above; this
        # persistent caller preference overrides it.
        if self._output_flag is not None:
            h.setOptionValue("output_flag", self._output_flag)
        # Route HiGHS' log through Python ``sys.stdout`` before passModel —
        # the version banner can be emitted on the first log call (pre-run),
        # so register early to capture it under Jupyter / Spine-Toolbox on
        # Windows.  Idempotent: the per-solve ``run()`` call site re-checks.
        route_highs_log_to_stdout(h)
        if _sp_on:
            _sp_emit("highs_passmodel_pre", n_cols=int(n_cols), n_rows=int(n_rows))
        h.passModel(lp)
        # HiGHS now holds its own copy of the whole LP (matrix included);
        # free the intermediate before the names and the solve.
        del lp
        pre_run_ranges = None if pre_run_check is None else _warm_pre_run_ranges(p, m, opts)
        if _sp_on:
            _sp_emit("highs_passmodel_post")

        self._h = h
        self._n_cols = int(n_cols)
        self._n_rows = int(n_rows)
        self._col_names = col_names
        self._row_names = row_names
        if self._highs_names == "always":
            self.pass_names_to_highs()
            if _sp_on:
                _sp_emit(
                    "highs_names_passed", n_col_names=len(col_names), n_row_names=len(row_names)
                )

        # ------------------------------------------------------------------
        # Warm-start basis injection (spec §4.1, in-process default-path arm).
        #
        # Fires ONLY when a carrier was recorded via ``set_named_basis`` and
        # ONLY here — on the fresh build, once per WarmProblem lifetime,
        # before the first ``h.run()`` (which lives in ``solve``).  When no
        # carrier was set (``self._warm_basis is None``, the Benders case) the
        # whole block is skipped after one ``is not None`` check and nothing
        # is computed or stashed, so the build is byte-identical to today.
        #
        # A warm-start must NEVER break a solve: a fingerprint mismatch (under
        # ``exact``), a rejected ``setBasis`` status, or any exception during
        # basis construction falls back safely to a cold solve (``h.run()`` is
        # correct after a rejected / absent ``setBasis``).  Mirrors the
        # streaming hook in :meth:`Problem._solve_streaming`.
        if self._warm_basis is not None:
            # Names as :meth:`pass_names_to_highs` renders them (an empty/None
            # row name becomes the synthetic ``row_<i>``) whether or not they
            # are in HiGHS, so the fingerprint and the basis-build see the
            # same name-set in every ``highs_names`` mode.
            warm_row_names = [n if n else f"row_{i}" for i, n in enumerate(row_names)]
            try:
                target_fp = basis_fingerprint(col_names, warm_row_names)
                self._last_basis_fingerprint = target_fp
                policy = self._warm_basis_policy or "exact"
                if policy == "exact" and target_fp != self._warm_basis.fingerprint:
                    _logger.info(
                        "warm-basis fingerprint mismatch (target=%s carrier=%s) "
                        "under policy 'exact' → solving cold",
                        target_fp,
                        self._warm_basis.fingerprint,
                    )
                else:
                    # REAL ±inf column bounds (m.col_lb / m.col_ub) — NOT the
                    # sentinel-translated col_lb_h / col_ub_h — so the
                    # bound-finiteness sanitation in build_highs_basis reads
                    # correctly.
                    basis, stats = build_highs_basis(
                        self._warm_basis,
                        policy,
                        col_names=col_names,
                        row_names=warm_row_names,
                        col_lb=m.col_lb,
                        col_ub=m.col_ub,
                        HighsBasis=highspy.HighsBasis,
                        HighsBasisStatus=highspy.HighsBasisStatus,
                    )
                    basis.valid = True
                    status = h.setBasis(basis)
                    _ok = getattr(highspy.HighsStatus, "kOk", None)
                    _warn = getattr(highspy.HighsStatus, "kWarning", None)
                    if _ok is not None and status == _ok:
                        _logger.info(
                            "warm-basis injected (policy=%s alien=%s): cols "
                            "matched=%d defaulted=%d, rows matched=%d "
                            "defaulted=%d, sanitized=%d",
                            stats["policy"],
                            stats["alien"],
                            stats["n_cols_matched"],
                            stats["n_cols_defaulted"],
                            stats["n_rows_matched"],
                            stats["n_rows_defaulted"],
                            stats["n_sanitized"],
                        )
                    elif _warn is not None and status == _warn:
                        # HiGHS accepted the basis but flagged it; the solve
                        # is still correct — note it and continue.
                        _logger.warning(
                            "warm-basis setBasis returned kWarning (policy=%s "
                            "stats=%s); proceeding with the injected basis",
                            policy,
                            stats,
                        )
                    else:
                        _logger.warning(
                            "warm-basis setBasis rejected (status=%r policy=%s "
                            "stats=%s) → solving cold",
                            status,
                            policy,
                            stats,
                        )
            except Exception as exc:  # never let a warm-start break a solve
                _logger.warning(
                    "warm-basis injection failed (%s: %s) → solving cold",
                    type(exc).__name__,
                    exc,
                )

        # (output_flag preference is applied earlier — before the log routing —
        # so it suppresses the version banner, not just the solve log.)

        # After the options and the basis, so the hook sees the handle as
        # it will run, and before :meth:`solve`'s names decision.  An
        # exception from it propagates out of :meth:`solve` before ``run()``
        # and un-does the build (``_h`` back to ``None``; the ``SumBlockMeta``
        # recipe below is not yet released), so a retry rebuilds and runs
        # the hook again instead of solving the unchecked instance.
        if pre_run_check is not None:
            try:
                _call_pre_run_check(pre_run_check, pre_run_ranges, h)
            except BaseException:
                self._h = None
                self._n_cols = 0
                self._n_rows = 0
                self._col_names = None
                self._row_names = None
                raise
            del pre_run_ranges

        # Release the per-term ``SumBlockMeta`` recipe now the build has
        # consumed it.  A ``Sum``-reduced term survivor-filters its own
        # ``param_sources`` (dropping the summed-out factors), but the
        # captured recipe snapshots the FULL pre-Sum chain — pinning the
        # summed-out dense ``(d,t)`` Params (and their eager source frames)
        # for this WarmProblem's whole lifetime.  This build is the
        # recipe's LAST reader (the matrix-assembly block-COO Sum path
        # above + every autoscale readout that ran before it); the warm
        # update machinery (``update_param`` / the tracked-source second
        # pass) keys off ``term.param_sources`` and ``self._param_cells``,
        # NOT the recipe, so dropping it cannot perturb a warm update.
        # WarmProblem never calls ``_release_python_lp_inputs`` (the
        # save_memory cold path), so without this the recipe ratchets dense
        # Params up across rolls until OOM.
        # A ``_SummedSource`` holds a summed-out Param in the same way.
        terms = [*p._obj_terms, *(t for _n, proto, _o in p._cstrs for t in proto.expr.terms)]
        for t in terms:
            t.sum_block_meta = None
            for source, _direction in t.param_sources or ():
                if isinstance(source, _SummedSource):
                    source.release()

        if _sp_on:
            _sp_emit("initial_build_exit", n_cols=int(n_cols), n_rows=int(n_rows))
