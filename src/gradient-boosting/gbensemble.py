#!/usr/bin/env python3
"""Ensemble serving layer — core (ADR-0002 scoring-layer row).

Pure-stdlib module (no numpy / pandas / catboost): the ensemble serving
layer combines N frozen gradient-boosting members (same recipe, different
seeds) into a weighted average of their predictions. The weights are fitted
on the VALIDATION window only — the same validation definition as the frozen
protocol (`score.py` ``SPLITS``) — and the member count N is selected on
validation only (anti-peeking guardrail): the test
window is evaluated exactly once, for the single chosen configuration.

Weight fitting is the lab's `fit_blend` rule (``lab_post.py``, the
peeking-inflated lab ensemble `final2`), ported 1:1 to pure Python:
non-negative weights summing to 1 that minimise MAE, found by deterministic
coordinate search (pairwise eps moves, largest first, improvement tolerance
1e-9, at most ``steps`` sweeps). No RNG — a re-run reproduces the weights
bit-identically.

The layer is a *derived scoring-layer row* in the ADR-0002 sense: member
rows (their ``model.cbm`` / ``predictions.csv`` / ``run.json``) stay
untouched; the ensemble row references them as inputs. Provenance (members
with seeds, per-N validation MAE, chosen N, weights, weight-fit method)
lands in the ensemble row's ``run.json`` (provenance pattern) — see
``ensemble.py`` for the CLI that produces it.
"""

from __future__ import annotations

# coordinate-search knobs (identical to lab_post.fit_blend)
WEIGHT_FIT_STEPS = 200
WEIGHT_FIT_EPS = (0.05, 0.01)
WEIGHT_FIT_TOL = 1e-9


def mae(preds, y):
    """Mean absolute error of one prediction column against ``y``."""
    n = len(y)
    if n == 0 or len(preds) != n:
        raise ValueError("preds and y must be non-empty and of equal length")
    return sum(abs(p - t) for p, t in zip(preds, y)) / n


def combine(member_preds, weights):
    """Weighted average of the members' prediction columns.

    ``member_preds`` is a list of equal-length prediction columns (one per
    member); ``weights`` sums to 1. Returns the combined column as a new
    list — inputs are never mutated.
    """
    if not member_preds or len(member_preds) != len(weights):
        raise ValueError("one weight per member required")
    n = len(member_preds[0])
    if any(len(p) != n for p in member_preds):
        raise ValueError("member prediction columns must have equal length")
    total = sum(weights)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1 (got {total!r})")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    out = [0.0] * n
    for w, col in zip(weights, member_preds):
        if w == 0.0:
            continue
        for i, p in enumerate(col):
            out[i] += w * p
    return out


def fit_weights(member_preds, y, steps=WEIGHT_FIT_STEPS,
                eps_sizes=WEIGHT_FIT_EPS, tol=WEIGHT_FIT_TOL):
    """Non-negative weights summing to 1 minimising MAE (coordinate search).

    Deterministic port of the lab's ``fit_blend`` (``lab_post.py``): start
    from equal weights, repeatedly try shifting ``eps`` mass from member j
    to member i for every ordered pair, keep the first improving move,
    sweep until a full sweep finds no improvement (or ``steps`` sweeps).
    ``eps`` values are tried largest-first within each pair, as in the lab.

    Returns ``(weights, val_mae)``. For a single member the result is the
    exact identity (weight 1.0 — the N=1 ensemble IS the member).
    """
    k = len(member_preds)
    if k == 0:
        raise ValueError("at least one member required")
    n = len(y)
    if any(len(p) != n for p in member_preds):
        raise ValueError("member prediction columns must match y's length")
    if k == 1:
        return [1.0], mae(member_preds[0], y)

    w = [1.0 / k] * k
    cur = combine(member_preds, w)
    best = mae(cur, y)
    for _ in range(steps):
        improved = False
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                for eps in eps_sizes:
                    if w[j] < eps:
                        continue
                    d = [pi - pj for pi, pj in
                         zip(member_preds[i], member_preds[j])]
                    cand = [c + eps * dd for c, dd in zip(cur, d)]
                    m = mae(cand, y)
                    if m < best - tol:
                        w, cur, best, improved = (
                            _moved(w, i, j, eps), cand, m, True
                        )
        if not improved:
            break
    return w, best


def _moved(w, i, j, eps):
    """Copy of ``w`` with ``eps`` mass moved from j to i (renormalized guard)."""
    w2 = list(w)
    w2[i] += eps
    w2[j] -= eps
    return normalize_weights(w2)


def normalize_weights(weights, tol=1e-9):
    """Clip tiny negatives to 0 and renormalise to sum 1 (safety guard).

    The coordinate search keeps weights on the simplex by construction;
    this guard only removes float drift (e.g. after ``w[i] += eps``).
    Raises on a genuinely negative weight (a search bug, never silent).
    """
    out = [0.0 if abs(w) < tol else w for w in weights]
    total = sum(out)
    if total <= 0:
        raise ValueError("weights collapsed to zero mass")
    if any(w < -tol for w in out):
        raise ValueError(f"negative weight below tolerance: {weights!r}")
    return [w / total for w in out]


def select_best_n(val_mae_by_n):
    """Argmin validation MAE over the swept member counts (ties -> smaller N).

    ``val_mae_by_n`` maps N -> validation MAE. The anti-peeking guardrail: the ensemble size is chosen on VALIDATION only;
    the caller must evaluate the test window exactly once, for this N.
    """
    if not val_mae_by_n:
        raise ValueError("no swept member counts")
    return min(sorted(val_mae_by_n), key=lambda n: (val_mae_by_n[n], n))
