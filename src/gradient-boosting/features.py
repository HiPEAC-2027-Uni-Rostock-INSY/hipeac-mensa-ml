"""Append-only feature-set registry for the gradient-boosting ladder.

One entry per ladder iteration, per
the iteration-framework refactor (decision 1). The registry is
append-only: once an iteration has trained, its definition (``columns`` /
``categorical`` / ``build``) and the config of its recorded run are frozen, so
every older iteration stays runnable as ``process.py --iteration N`` /
``train.py --iteration N`` at any time. A later change appended the ``config`` pins of
the already-executed canonical iters 1–4 — provenance the CLI default carried
implicitly — so a bare re-run cannot silently switch to the promoted v2
default; no feature or config value changed.

Entry keys:

- ``description`` — human-readable summary of what the iteration adds
  (used by ``compare.py`` in ``ladder.csv``);
- ``columns`` — model input columns handed to the CatBoost pool;
- ``categorical`` — subset of ``columns`` treated as categorical;
- ``build`` — mensa DataFrame -> feature-table DataFrame (one row per
  prediction unit, ``date``/``cutoff`` columns included).
- ``artifacts`` — optional ``{name: repo-relative path}`` map of input
  artifacts whose sha256 ``train.py`` records in ``run.json`` under
  ``input_artifacts`` (provenance opt-in per iteration; absent for entries
  that join no canonical artifact);
- ``artifact_provenance`` — optional ``{name: [top-level JSON keys]}`` map:
  for each declared artifact, ``train.py`` copies those top-level keys from
  the artifact's JSON into ``run.json.input_artifacts`` as
  ``<name>_provenance`` (e.g. the embeddings artifact's ``model``
  id/revision + ``library_versions``);
- ``pca_basis`` — optional ``{"source": <artifact name>}`` marker: for a
  fit whose columns include the ``pca_*`` set, ``train.py`` records the
  deterministic PCA-basis provenance (fixed fit cutoff/algorithm + a
  fingerprint) under ``run.json.input_artifacts.pca_basis_provenance``;
- ``config`` — optional ladder-config pin: the config name this entry's
  canonical row trains under when ``train.py --config`` is omitted (an
  explicit flag always wins). Canonical iters 1–4 pin ``v1`` — the package
  their frozen artifacts were fit under, kept reproducible after the registry default
  moved to ``v2``; the v2-ladder row ``"4-v2"`` pins
  ``v2`` (ADR 0001: every v2-ladder row trains v2);
- ``variants`` / ``variant_build`` — optional embedding-prior study-style ablation map:
  ``variants`` lists per-tag ``description``/``columns``/``categorical``
  (subset/derived column sets of the same builder), ``variant_build`` is the
  ``(mensa, tag) -> feature-table`` derivation, and the optional
  ``superset_build`` / ``variant_frame`` pair lets ``process.py`` build the
  superset once and derive all requested variants from it (equivalent by
  construction). ``process.py`` / ``train.py`` expose them via the
  ablation-only ``--variant`` flag (canonical runs without the flag stay
  bit-identical); variant fits write to separate model dirs
  (``iterN-<tag>/``), never the ladder row.

Iteration 1 delegates to :mod:`gbdata` (frozen after iter1). A builder that
outgrows this file may move to its own module, but the registry entry stays
here and stays append-only.

Structural contract (gbmatrix's import-free ``ast`` fallback parses this
file): ``FEATURE_SETS`` must stay a single module-level dict literal with
constant keys, and every ``variants`` map that the fallback must read
(iter12) must stay an explicit literal dict — not a comprehension.
"""

from gbcalendar import (
    CALENDAR_FEATURES,
    DEFAULT_SEMESTERSTATUS_REL,
    build_iter4_features,
)
from gbdata import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_features
from gbsemester import STATUS_FEATURE, build_iter4v2_features
from gbembed import (
    DEFAULT_EMBEDDINGS_REL,
    build_iter2_features,
    build_iter3_features,
    embedding_columns,
    pca_columns,
)
from gbhistory import E1_FEATURES, E2_FEATURES, E_FEATURES, build_iter_E_features
from gbweekpattern import (
    build_iter12_features,
    build_iter12_status_features,
    build_iter12_superset,
    iter12_status_columns,
    variant_columns as wp_variant_columns,
    variant_frame as wp_variant_frame,
)
from gbknn import (
    CATEGORY_FEATURE,
    KNN_FEATURES,
    VARIANT_TRANSFORMS,
    build_iter11_features,
    build_iter11_superset,
    build_iter11_variant,
    variant_columns,
    variant_frame,
)

# --- column-set shorthand (registry-only sugar; the imported constants stay
# --- frozen). gbmatrix's ast fallback only reads dict KEYS, so value
# --- expressions may reference these names.
_BASE = list(FEATURE_COLUMNS)  # frozen iteration-1 base (4 categorical + 8 numeric)
_CAT = list(CATEGORICAL_FEATURES)
_EMB = embedding_columns()  # 256-dim component embeddings (emb_000..emb_255)
_BASE_EMB = _BASE + _EMB  # the iteration-2 feature basis

FEATURE_SETS = {
    1: {
        # naive foundation (iteration 1)
        "description": (
            "naive foundation: calendar features, cutoff-relative "
            "occurrence lags, same-weekday statistics"
        ),
        "columns": _BASE,
        "categorical": _CAT,
        "build": build_features,
        # canonical row fit under v1 — fixed; explicit --config always wins
        "config": "v1",
    },
    2: {
        # component embeddings (iteration 2)
        "description": (
            "component embeddings: iteration-1 features + 256-dim semantic "
            "component embedding"
        ),
        "columns": _BASE_EMB,
        "categorical": _CAT,
        "build": build_iter2_features,
        # entry 2 is the base for the dish-role ablation (its builder
        # accepts role_feature; the iter12 superset embeds it too)
        "role_feature": True,
        # canonical row fit under v1 (see entry 1)
        "config": "v1",
        # joins the embeddings artifact — sha256 + model/library
        # provenance recorded in run.json; columns/builder stay frozen
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
    },
    3: {
        # gated embeddings (iteration 3)
        "description": (
            "gated component embeddings: embeddings active only on first "
            "occurrences (emb x (1 - has_history))"
        ),
        "columns": _BASE_EMB,
        "categorical": _CAT,
        "build": build_iter3_features,
        # canonical row fit under v1 (see entry 1)
        "config": "v1",
        # same embeddings artifact as entry 2
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
    },
    4: {
        # semester phase + holiday distance (iteration 4)
        "description": (
            "semester phase + holiday distance: academic-calendar phase, "
            "phase-run position, holiday distances and in-week holiday "
            "count (pure calendar derivations)"
        ),
        "columns": _BASE_EMB + CALENDAR_FEATURES,
        "categorical": _CAT + ["semester_phase"],
        "build": build_iter4_features,
        # canonical row fit under v1 (see entry 1)
        "config": "v1",
        # joins the iter3 embedding basis + the calendar artifact
        "artifacts": {
            "semesterstatus": DEFAULT_SEMESTERSTATUS_REL,
            "component_embeddings": DEFAULT_EMBEDDINGS_REL,
        },
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
    },
    "4-v2": {
        # v2 redesign of the calendar group (iteration 4 v2); executed after iter5-v2
        # and based on it. The key marks the feature group, not execution
        # order — int 4 is frozen (the v1 calendar group).
        "description": (
            "semester status (v2 ladder, based on iter5-v2): iteration-2 "
            "features + unified academic-calendar status teaching/break/"
            "special — data-driven unification of the 7 raw codes (v1 "
            "iter4's exam/lecture split merged; holiday distances deferred); "
            "canonical scoring is calibrated (form v2)"
        ),
        "columns": _BASE_EMB + [STATUS_FEATURE],
        "categorical": _CAT + [STATUS_FEATURE],
        "build": build_iter4v2_features,
        # joins the iter2 embedding basis + the calendar artifact
        "artifacts": {
            "semesterstatus": DEFAULT_SEMESTERSTATUS_REL,
            "component_embeddings": DEFAULT_EMBEDDINGS_REL,
        },
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
        # ADR 0001: every v2-ladder row trains v2; explicit --config always wins
        "config": "v2",
    },
    10: {
        # component-history feature study (richer component history + mensa-level demand); key 10
        # because ladder slots 5-8 are taken — the final slot is still to be decided
        "description": (
            "richer component history + mensa-level demand (component-history feature study): "
            "iter3 features + component-history statistics (occurrence "
            "count, all-time mean, median/std/EWMA/trend, 8-week offer "
            "rate, year-over-year sold) + mensa-level weekly/weekday "
            "demand totals, year-over-year week totals and ratio, "
            "component count and history share — registry key 10 because "
            "ladder numbers 5-8 are spoken for; the final ladder slot is "
            "an open user decision, renumbering (if any) at promotion"
        ),
        "columns": _BASE_EMB + list(E_FEATURES),
        "categorical": _CAT,
        "build": build_iter_E_features,
        # built on the iter3 embedding basis
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
        "variants": {
            "full": {
                "description": "E1 + E2 (the entry's canonical column set)",
                "columns": _BASE_EMB + list(E_FEATURES),
                "categorical": _CAT,
                "canonical_table": True,
            },
            "e1": {
                "description": "component-history only (drops the E2 "
                "mensa-demand model inputs)",
                "columns": _BASE_EMB
                + [c for c in E_FEATURES if c not in E2_FEATURES],
                "categorical": _CAT,
            },
            "e2": {
                "description": "mensa-level demand only (drops the E1 "
                "component-history model inputs)",
                "columns": _BASE_EMB
                + [c for c in E_FEATURES if c not in E1_FEATURES],
                "categorical": _CAT,
            },
        },
    },
    5: {
        # scoring-layer calibration (iteration 5) — NOT a feature
        # group: iter3's frozen model + per-component factors applied by
        # score.py (gbcal.py); train.py refuses to train this entry
        "description": (
            "overprediction calibration (scoring layer): per-component "
            "multiplicative correction of iter3's frozen model — "
            "weighted-median factors on the trailing 6 months <= cutoff, "
            "shrunk toward the global factor (K=10); no new model inputs"
        ),
        "columns": _BASE_EMB,
        "categorical": _CAT,
        "build": build_iter3_features,
        # artifacts declared for registry consistency only (the
        # calibration layer reuses iter3's frozen model and feature table)
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
    },
    11: {
        # embedding-prior study (kNN prior + category);
        # key 11 is the working key — final ladder slot still to be decided. The ablation matrix runs as iter11-<tag>/ dirs via
        # --variant; the variants comprehension resolves via
        # VARIANT_TRANSFORMS in gbmatrix's ast fallback
        "description": (
            "embedding kNN prior + category + compact embeddings (embedding-prior study): "
            "iteration-1 features + category + cutoff-relative kNN "
            "volume prior from the 10 nearest embedded components (k=10, "
            "linear similarity weights, ungated) + 16 PCA components "
            "replacing the 256 emb_* columns (gated); registry key 11 — "
            "final ladder slot is an open user decision, renumbering happens "
            "at promotion"
        ),
        "columns": variant_columns("f23"),
        "categorical": _CAT + [CATEGORY_FEATURE],
        "build": build_iter11_features,
        "variant_build": build_iter11_variant,
        "superset_build": build_iter11_superset,
        "variant_frame": variant_frame,
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
        # The 16-component PCA basis is deterministic; provenance recorded when
        # a variant keeps the pca_* columns
        "pca_basis": {"source": "component_embeddings"},
        "variants": {
            tag: {
                "description": spec["description"],
                "columns": variant_columns(tag),
                "categorical": _CAT + [CATEGORY_FEATURE],
                # f23 IS the entry's canonical column set, so it reads the
                # canonical iter11.csv table (all other variants read their
                # own iter11-<tag>.csv); every explicit --variant still
                # writes to its own iter11-<tag>/ model dir
                **({"canonical_table": True} if tag == "f23" else {}),
            }
            for tag, spec in VARIANT_TRANSFORMS.items()
        },
    },
    12: {
        # Lab feature-port ablation: the lab feature groups the
        # protocol ladder never measured on the embedding basis — wp_*
        # (week-pattern), hc_* (conditional history) and h_* (lab history
        # extras) on the frozen iter2 base; full variant is canonical
        # Promotion: the full variant scored 14.138 +- 0.105
        # protocol-clean (3 seeds, seed-variance study rule vs iter2-v2) — the canonical
        # column set IS that promoted set (full+refit 14.016 is an earlier
        # serving decision, not this row)
        "description": (
            "week-pattern + conditional history + history extras: "
            "iter2 features + the target-week published offering schedule "
            "(days offered, day/run position, adjacent-day offering, "
            "previous week's day count) + cutoff-legal conditional history "
            "(mean sold at past occurrences with the same days-per-week / "
            "run position, last offered week per-day mean) + the lab's "
            "history extras (last-8 max/min, last-2 mean, age, "
            "same-weekday all-time mean/count)"
        ),
        "columns": wp_variant_columns("full"),
        "categorical": _CAT,
        "build": build_iter12_features,
        "superset_build": build_iter12_superset,
        "variant_frame": wp_variant_frame,
        # Supports the structure-driven role feature (static = static-role arm,
        # day = day-role arm; --role-feature none stays canonical)
        "role_feature": True,
        # built on the iter2 embedding basis
        "artifacts": {"component_embeddings": DEFAULT_EMBEDDINGS_REL},
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
        # explicit literal keys (not a comprehension): gbmatrix's
        # import-free ast fallback reads the variant tags from this dict
        "variants": {
            "w": {
                "description": (
                    "week-pattern only: the target week's published offering "
                    "schedule on the iter2 base"
                ),
                "columns": wp_variant_columns("w"),
                "categorical": _CAT,
            },
            "hc": {
                "description": (
                    "conditional history only: mean sold at past <= cutoff "
                    "occurrences with the same days-per-week / run position, "
                    "and the last offered week's per-day mean, on the iter2 base"
                ),
                "columns": wp_variant_columns("hc"),
                "categorical": _CAT,
            },
            "hx": {
                "description": (
                    "lab-only history extras only: last-8 max/min, last-2 "
                    "mean, age since first occurrence, same-weekday all-time "
                    "mean and count, on the iter2 base"
                ),
                "columns": wp_variant_columns("hx"),
                "categorical": _CAT,
            },
            "whc": {
                "description": (
                    "week-pattern + conditional history (the two lab groups) "
                    "on the iter2 base"
                ),
                "columns": wp_variant_columns("whc"),
                "categorical": _CAT,
            },
            "full": {
                "description": (
                    "week-pattern + conditional history + history extras — "
                    "the registry entry's canonical column set"
                ),
                "columns": wp_variant_columns("full"),
                "categorical": _CAT,
                "canonical_table": True,
            },
        },
    },
    "12-status": {
        # combination row (not a new feature group): entry 12's canonical
        # column set + the single iter4-v2 `semester_status` categorical.
        # The two gains were measured on separate rows (iter12 14.138 raw,
        # iter4-v2 14.490 calibrated) and have never been fit together; the
        # open question is whether the status column recovers iter12's
        # break-week regression (+0.71 SIG) or competes with `hc_*`.
        "description": (
            "iter12 + semester status: week-pattern + conditional history + "
            "history extras (entry 12) plus the unified academic-calendar "
            "status teaching/break/special (entry 4-v2) — a combination "
            "row, not a new feature group"
        ),
        "columns": iter12_status_columns(),
        "categorical": _CAT + [STATUS_FEATURE],
        "build": build_iter12_status_features,
        # joins the iter2 embedding basis + the calendar artifact
        "artifacts": {
            "semesterstatus": DEFAULT_SEMESTERSTATUS_REL,
            "component_embeddings": DEFAULT_EMBEDDINGS_REL,
        },
        "artifact_provenance": {
            "component_embeddings": ["model", "library_versions"]
        },
        # ADR 0001: every v2-ladder row trains v2
        "config": "v2",
    },
}


def iteration_key(value) -> object:
    """CLI ``--iteration`` value: int for numeric ladder keys, the string
    itself for named ladder rows (e.g. the v2-ladder row ``4-v2``).

    Numeric keys keep their int type so every existing invocation is
    unchanged; named rows are string-keyed registry entries (the int key 4
    is frozen for the v1 calendar group, so the v2 redesign lives under
    ``"4-v2"``).
    """
    text = str(value)
    import re

    if re.fullmatch(r"\d+", text):
        return int(text)
    return text


def get_feature_set(iteration) -> dict:
    """Registry entry for ``iteration`` (SystemExit if not registered).

    ``iteration`` may be an int ladder key or a named string key
    (e.g. ``"4-v2"``).
    """
    try:
        return FEATURE_SETS[iteration]
    except KeyError:
        raise SystemExit(
            f"no feature set registered for iteration {iteration}; "
            f"known iterations: {sorted(FEATURE_SETS, key=str)}"
        )
