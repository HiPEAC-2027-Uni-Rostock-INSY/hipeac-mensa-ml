"""Input-artifact provenance for ``run.json``.

The feature-set registry (``features.py``) declares, per iteration, the
canonical input artifacts a feature layer joins (``artifacts``: name ->
repo-relative path) and optionally the top-level JSON keys that carry the
artifact's own provenance (``artifact_provenance``: name -> ``[keys]``).

:func:`collect` turns those declarations into the ``run.json``
``input_artifacts`` block: ``<name>_sha256`` for every declared artifact (the
shape iter4 introduced) plus ``<name>_provenance`` when keys are declared.
This module is deliberately separate from ``train.py`` so the wiring can be
unit-tested without CatBoost.

Append-only policy: existing ``run.json`` files are never rewritten — the
block is only built for future runs.
"""

import hashlib
import json
from pathlib import Path

from gbdata import REPO_ROOT


def resolve_path(rel_path) -> Path:
    """Resolve a registry-declared path against the repo root when relative."""
    path = Path(rel_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def collect(feature_set: dict, iteration) -> tuple:
    """Build the ``run.json`` ``input_artifacts`` block for a registry entry.

    Returns ``(input_artifacts, artifact_paths)``: the JSON-able provenance
    block and the resolved artifact paths (``train.py`` reuses the latter for
    the embedding-prior study PCA-basis provenance). Hard-fails (``SystemExit``) on a
    declared artifact that is missing, is not a JSON object, or lacks a
    declared provenance key — a silent fallback would leave the provenance
    gap the item exists to close.
    """
    input_artifacts = {}
    artifact_paths = {}
    provenance_keys = feature_set.get("artifact_provenance", {})
    for name, rel_path in feature_set.get("artifacts", {}).items():
        artifact_path = resolve_path(rel_path)
        if not artifact_path.exists():
            raise SystemExit(
                f"declared input artifact not found: {artifact_path} "
                f"(registry entry for iteration {iteration}, {name!r})"
            )
        artifact_paths[name] = artifact_path
        input_artifacts[f"{name}_sha256"] = hashlib.sha256(
            artifact_path.read_bytes()
        ).hexdigest()
        keys = provenance_keys.get(name)
        if keys:
            with open(artifact_path, encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise SystemExit(
                    f"declared input artifact {artifact_path} is not a JSON "
                    f"object; cannot record provenance for {name!r}"
                )
            missing = [k for k in keys if k not in payload]
            if missing:
                raise SystemExit(
                    f"declared input artifact {artifact_path} lacks the "
                    f"provenance key(s) {missing} for {name!r}"
                )
            input_artifacts[f"{name}_provenance"] = {k: payload[k] for k in keys}
    return input_artifacts, artifact_paths
