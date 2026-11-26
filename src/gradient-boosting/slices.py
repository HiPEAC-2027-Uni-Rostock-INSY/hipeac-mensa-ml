#!/usr/bin/env python3
"""Shared protocol slice masks over a predictions.csv frame.

Single source of truth for the row slices used by the derived layer
(``seeds.py``, ``compare.py``) and later model-improvement plans, lifted from
the iteration artifact scripts ``iter4/slice_analysis.py`` (protocol slices,
semester phase + holiday distance) and reconciled with the iter5 copy (which
only restructured the bootstrap helper; its calibration-targeted slices —
volume buckets, over/underpredicted components — are iter5-specific and stay
there). ``compare.py``'s seen/unseen row split now comes from here too, so
every consumer uses identical masks.

Slice definitions (all masks are row-aligned with the frame):

- ``seen``              — ``seen_in_training`` truthy
- ``unseen_first``     — unseen AND ``has_history == 0`` (no cutoff history)
- ``unseen_later``     — unseen AND ``has_history == 1``
- ``exam``/``lecture``/``break`` — ``semester_phase`` from the canonical
  semesterstatus artifact (collapsed codes, ``gbcalendar``)
- ``project_week``     — the 2026-05-25..29 Projektwoche test window
- ``holiday_pm1d`` / ``holiday_pm3d`` — within ±1 / ±3 days of a holiday
  (unsigned ``min(days_since_prev, days_to_next)``, both capped at 14 by
  ``gbcalendar`` — the cap never binds at ±3)

The calendar slices need ``data/canonical/semesterstatus.json`` (loaded once
per call, pass ``calendar=`` to reuse a loaded one); the seen/unseen masks
are pure functions of the row columns.
"""

import numpy as np
import pandas as pd

# the one Projektwoche inside the test window (iter4 slice_analysis mask;
# kept as exact dates because PHASE_PRIORITY maps the week to "special" only
# where it does not overlap a break)
PROJECT_WEEK_DATES = tuple(f"2026-05-{d:02d}" for d in range(25, 30))

# canonical slice order (consumers iterate this for stable output columns)
SLICE_ORDER = (
    "seen", "unseen_first", "unseen_later",
    "exam", "lecture", "break", "project_week",
    "holiday_pm1d", "holiday_pm3d",
)


def seen_unseen_masks(df: pd.DataFrame) -> dict:
    """Protocol seen/unseen row split as boolean masks (no calendar needed).

    ``unseen`` rows are ``unseen_first`` + ``unseen_later``; ``overall`` is
    every row and is not repeated here.
    """
    seen = df["seen_in_training"].to_numpy(dtype=bool)
    has_hist = df["has_history"].to_numpy()
    unseen = ~seen
    return {
        "seen": seen,
        "unseen_first": unseen & (has_hist == 0),
        "unseen_later": unseen & (has_hist == 1),
    }


def calendar_masks(df: pd.DataFrame, calendar=None) -> dict:
    """Semester-phase and holiday-distance slices (needs semesterstatus).

    Phase and unsigned holiday distance are computed once per unique target
    date (pure calendar features, ``gbcalendar.compute_calendar_features``)
    and mapped back to rows.
    """
    if calendar is None:  # deferred import: only calendar slices need it
        from gbcalendar import load_semesterstatus
        calendar = load_semesterstatus()
    from gbcalendar import compute_calendar_features

    udates = pd.Series(pd.unique(df["date"]))
    cal = compute_calendar_features(udates, calendar)
    phase_by_date = dict(zip(udates.tolist(), cal["semester_phase"].tolist()))
    hmin_by_date = dict(zip(
        udates.tolist(),
        np.minimum(
            cal["days_since_prev_holiday"], cal["days_to_next_holiday"]
        ).tolist(),
    ))

    dates = df["date"].to_numpy()
    phases = np.array([phase_by_date[d] for d in dates], dtype=object)
    hmin = np.array([hmin_by_date[d] for d in dates], dtype=np.int64)
    return {
        "exam": phases == "exam",
        "lecture": phases == "lecture",
        "break": phases == "break",
        "project_week": np.isin(dates, PROJECT_WEEK_DATES),
        "holiday_pm1d": hmin <= 1,
        "holiday_pm3d": hmin <= 3,
    }


def slice_masks(df: pd.DataFrame, calendar=None) -> dict:
    """All protocol slices in :data:`SLICE_ORDER` order (row-aligned masks)."""
    masks = dict(seen_unseen_masks(df))
    masks.update(calendar_masks(df, calendar=calendar))
    missing = [name for name in SLICE_ORDER if name not in masks]
    if missing:
        raise SystemExit(f"internal: slice masks missing {missing}")
    return {name: masks[name] for name in SLICE_ORDER}
