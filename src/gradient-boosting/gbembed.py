"""Iteration-2/3 feature layer: iteration-1 features + component embeddings.

Iteration 2 (sections
"Features" and "Implementation") appends exactly one new feature group to the
frozen iteration-1 feature set — the 256-dim L2-normalized semantic embedding
of the canonical ``component`` string, loaded from
``data/canonical/mensa/component_embeddings.json`` (contract:
``docs/schemas/mensa.md``).

Iteration 3 (sections "Features"
and "Implementation") keeps the iteration-2 column set but gates the
embeddings to history-less rows: every ``emb_*`` column is multiplied by
``(1 - has_history)``, so embeddings are active only on a component's first
occurrence and identically zero everywhere else. The iteration-2 builder is
left untouched (append-only); :func:`build_iter3_features` wraps its output
and applies the gate.

The iteration-1 builder in :mod:`gbdata` is frozen and imported unchanged;
this module only loads the embeddings artifact, validates it, joins it on the
canonical ``component`` string and appends the numeric ``emb_000`` …
``emb_255`` columns. Embeddings are a pure function of the component name
(never of sales data or dates), so the week-ahead cutoff legality of the
iteration-1 table is preserved — a component's embedding is known regardless
of the prediction date. The iteration-3 gate depends only on ``has_history``,
itself a frozen iteration-1 cutoff-relative feature, so gating preserves
cutoff legality too.

Hard-failure policy (no silent NaNs): an unreadable/invalid artifact, a
dimension mismatch, or a feature-table component absent from the artifact
raises :class:`SystemExit` with a clear message.

The default artifact path follows the module-family convention
(``REPO_ROOT / "data/..."`` via :data:`gbdata.REPO_ROOT`). For local synthetic
testing only, the environment variable :data:`EMBEDDINGS_PATH_ENV` may point
at an alternative artifact; production runs use the default.

The compact-embedding PCA basis (16 components, see
:func:`fit_pca_basis`) is deterministic; :func:`pca_basis_provenance`
fingerprints it so ``train.py`` can pin the exact projection in ``run.json``.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gbdata import REPO_ROOT, build_features

# artifact contract (docs/schemas/mensa.md)
SCHEMA_VERSION = "v1"
EMBEDDING_DIM = 256
EMBEDDING_COLUMN_PREFIX = "emb_"
EMBEDDINGS_PATH_ENV = "MENSA_COMPONENT_EMBEDDINGS"

DEFAULT_EMBEDDINGS_REL = "data/canonical/mensa/component_embeddings.json"
DEFAULT_EMBEDDINGS_PATH = REPO_ROOT / DEFAULT_EMBEDDINGS_REL

# --- Compact embeddings (embedding-prior study: 16 PCA components replace the 256 emb_*) --

# number of retained components and the column prefix (pca_00 .. pca_15)
PCA_COMPONENTS = 16
PCA_COLUMN_PREFIX = "pca_"

# the PCA basis is fit only on components whose first occurrence is at or
# before this date (the end of the protocol's train window), so the basis is
# not shaped by names that first appear in the test window. Not a sales leak
# (names are known at menu time; sales never enter the fit) — a construction
# cleanliness rule, fixed in advance.
PCA_FIT_CUTOFF = pd.Timestamp("2025-06-30")

# model metadata that must match the contract. Library versions are recorded
# in the artifact as provenance but deliberately not checked — pinning exact
# sentence-transformers/transformers versions here would make the feature
# layer brittle.
EXPECTED_MODEL_METADATA = {
    "truncate_dim": EMBEDDING_DIM,
    "normalize": "l2",
    "dtype": "float32",
}


def embedding_columns() -> list:
    """The 256 appended feature-column names, ``emb_000`` … ``emb_255``."""
    return [f"{EMBEDDING_COLUMN_PREFIX}{i:03d}" for i in range(EMBEDDING_DIM)]


def pca_columns() -> list:
    """The 16 compact-embedding column names, ``pca_00`` … ``pca_15``."""
    return [f"{PCA_COLUMN_PREFIX}{i:02d}" for i in range(PCA_COMPONENTS)]


def fit_pca_basis(
    embeddings: pd.DataFrame, first_occurrence: pd.Series
) -> tuple:
    """Fit the PCA basis: ``(fit_names, mu, basis)``.

    Single source of truth for the deterministic PCA projection —
    :func:`fit_pca` projects with it and :func:`pca_basis_provenance`
    fingerprints it, so the two can never drift.

    Fit: mean-center the embeddings of the components whose first occurrence
    is ≤ :data:`PCA_FIT_CUTOFF` (2025-06-30, the end of the train window) and
    take the first 16 right-singular vectors of ``numpy.linalg.svd`` —
    sklearn is not a dependency. Deterministic: the fit matrix is assembled in
    sorted component order and each basis vector's sign is fixed so that its
    largest-|value| entry is positive (ties resolve to the first index), the
    usual ``svd_flip`` convention.

    ``first_occurrence`` maps component -> earliest table date (the caller
    passes the per-component minimum of the feature table's ``date``);
    components absent from it never shape the basis.
    """
    first = pd.to_datetime(first_occurrence)
    fit_names = sorted(c for c in first.index if first[c] <= PCA_FIT_CUTOFF)
    if len(fit_names) < 2:
        raise SystemExit(
            "fit_pca: fewer than 2 components first occur <= "
            f"{PCA_FIT_CUTOFF.date()} — cannot fit a PCA basis"
        )
    X = embeddings.loc[fit_names].to_numpy(dtype="float64")
    mu = X.mean(axis=0)
    _U, _S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    if Vt.shape[0] < PCA_COMPONENTS:
        raise SystemExit(
            f"fit_pca: SVD produced {Vt.shape[0]} components, fewer than the "
            f"pinned {PCA_COMPONENTS}"
        )
    # sign fixing (deterministic svd_flip): largest-|entry| of each basis
    # vector forced positive; np.argmax breaks ties to the first index
    for j in range(Vt.shape[0]):
        m = int(np.argmax(np.abs(Vt[j])))
        if Vt[j, m] < 0:
            Vt[j] = -Vt[j]
    basis = Vt[:PCA_COMPONENTS].T  # (256, 16)
    return fit_names, mu, basis


def fit_pca(embeddings: pd.DataFrame, first_occurrence: pd.Series) -> pd.DataFrame:
    """Project the 256-dim embeddings onto 16 PCA components (embedding-prior study).

    Uses :func:`fit_pca_basis` and returns a float frame indexed
    by ``component`` with the :func:`pca_columns` names, holding the centered
    projections of **all** components (including those that first occur in
    the test window — the projection of a name is always cutoff-legal).
    """
    _fit_names, mu, basis = fit_pca_basis(embeddings, first_occurrence)
    projected = (embeddings.to_numpy(dtype="float64") - mu) @ basis
    frame = pd.DataFrame(projected, index=embeddings.index, columns=pca_columns())
    frame.index.name = "component"
    return frame


def pca_basis_provenance(
    embeddings: pd.DataFrame, first_occurrence: pd.Series, source: str
) -> dict:
    """Provenance of the deterministic PCA basis.

    The basis is a pure function of the embeddings artifact and the
    per-component first-occurrence map, so recording the construction
    parameters plus a sha256 fingerprint of ``(mu, basis)`` pins the exact
    256×16 projection a feature table was built with. Returns a JSON-able
    dict for ``run.json.input_artifacts``; ``source`` names the declared
    input artifact (whose own sha256 is recorded next to it).
    """
    fit_names, mu, basis = fit_pca_basis(embeddings, first_occurrence)
    digest = hashlib.sha256()
    digest.update(mu.tobytes())
    digest.update(basis.tobytes())
    return {
        "source": source,
        "algorithm": "mean-centered SVD (numpy.linalg.svd, full_matrices=False), "
                     "deterministic sign fixing (largest-|entry| positive)",
        "fit_cutoff": str(PCA_FIT_CUTOFF.date()),
        "n_components": PCA_COMPONENTS,
        "n_fit_components": len(fit_names),
        "basis_sha256": digest.hexdigest(),
    }


def resolve_embeddings_path(path=None) -> Path:
    """Artifact path: explicit argument > ``MENSA_COMPONENT_EMBEDDINGS`` > default."""
    if path is not None:
        return Path(path)
    override = os.environ.get(EMBEDDINGS_PATH_ENV)
    if override:
        return Path(override)
    return DEFAULT_EMBEDDINGS_PATH


def load_component_embeddings(path=None) -> pd.DataFrame:
    """Load + validate the embeddings artifact into a component-indexed frame.

    Returns a float ``DataFrame`` indexed by ``component`` with the 256
    ``emb_000`` … ``emb_255`` columns. Hard-fails (``SystemExit``) on a
    missing file, a wrong schema version, mismatched model metadata, a
    non-256-dim / non-finite vector, or an empty component map.
    """
    artifact_path = resolve_embeddings_path(path)
    if not artifact_path.exists():
        raise SystemExit(
            f"component embeddings artifact not found: {artifact_path} — "
            "generate it with "
            "`bash src/data-processing/mensa/generate_mensa_json.sh -e` "
            "on the training host first."
        )

    with open(artifact_path, encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise SystemExit(f"{artifact_path}: top-level JSON is not an object")

    schema_version = payload.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise SystemExit(
            f"{artifact_path}: schema_version {schema_version!r} != "
            f"expected {SCHEMA_VERSION!r}"
        )

    model = payload.get("model")
    if not isinstance(model, dict):
        raise SystemExit(f"{artifact_path}: missing/invalid 'model' metadata")
    if not model.get("id"):
        raise SystemExit(f"{artifact_path}: model metadata has no 'id'")
    for key, expected in EXPECTED_MODEL_METADATA.items():
        actual = model.get(key)
        if actual != expected:
            raise SystemExit(
                f"{artifact_path}: model.{key} is {actual!r}, expected "
                f"{expected!r} (artifact violates the embeddings contract)"
            )

    components = payload.get("components")
    if not isinstance(components, dict) or not components:
        raise SystemExit(f"{artifact_path}: 'components' map is missing or empty")

    columns = embedding_columns()
    records = {}
    for name, vector in components.items():
        arr = np.asarray(vector, dtype="float64")
        if arr.ndim != 1 or arr.shape[0] != EMBEDDING_DIM:
            raise SystemExit(
                f"{artifact_path}: component {name!r} has vector shape "
                f"{arr.shape}, expected ({EMBEDDING_DIM},)"
            )
        if not np.all(np.isfinite(arr)):
            raise SystemExit(
                f"{artifact_path}: component {name!r} contains non-finite values"
            )
        records[name] = arr

    frame = pd.DataFrame.from_dict(records, orient="index", columns=columns)
    frame.index.name = "component"
    return frame


def build_iter2_features(mensa: pd.DataFrame, role_feature: str = "none") -> pd.DataFrame:
    """Build the iteration-2 feature table (iteration-1 features + embeddings).

    Same call convention as the iteration-1 registry entry: takes the loaded
    mensa frame and returns one row per prediction unit with the frozen
    iteration-1 columns plus the 256 ``emb_*`` columns. Any feature-table
    component missing from the embeddings artifact is a hard pipeline error.

    ``role_feature`` is threaded straight into :func:`gbdata.build_features`
    ``none`` is the frozen column set; ``static`` / ``day`` add the
    categorical ``role`` column, which the join below preserves, so the whole
    iter2 (and, through it, iter12) table carries it.
    """
    base = build_features(mensa, role_feature=role_feature)
    embeddings = load_component_embeddings()

    missing = sorted(set(base["component"]) - set(embeddings.index))
    if missing:
        preview = ", ".join(repr(c) for c in missing[:10])
        suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise SystemExit(
            f"no component embedding for {len(missing)} feature-table "
            f"component(s): {preview}{suffix}. The embeddings artifact is "
            "stale relative to the canonical mensa data — re-run "
            "`generate_mensa_json.sh -e` on the training host."
        )

    joined = base.join(embeddings, on="component")
    extra = [c for c in embedding_columns() if c not in joined.columns]
    if extra:
        raise SystemExit(
            f"internal error: embedding columns missing after join: {extra[:5]}"
        )
    return joined


def build_iter3_features(mensa: pd.DataFrame, role_feature: str = "none") -> pd.DataFrame:
    """Build the iteration-3 feature table (iteration-2 features + gate).

    The iteration-3 column set is exactly the iteration-2
    one, but each ``emb_*`` column is multiplied by ``(1 - has_history)`` —
    active only on a component's first occurrence, identically zero on every
    row that already has cutoff-relative history. The iteration-2
    post-mortem found that ungated embeddings keep pulling predictions toward
    similar dishes' volumes after the component's own lags become strictly
    better, so the gate keeps the
    first-occurrence rescue while removing that pull.

    ``has_history`` is a frozen iteration-1 cutoff-relative feature, so the
    gate is cutoff-legal by construction. Same call convention as the other
    registry builders: takes the loaded mensa frame and returns one row per
    prediction unit.
    """
    gated = build_iter2_features(mensa, role_feature=role_feature)
    gate = 1 - gated["has_history"]
    for column in embedding_columns():
        gated[column] = gated[column] * gate
    return gated
