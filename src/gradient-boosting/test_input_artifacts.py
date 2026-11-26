#!/usr/bin/env python3
"""Tests for the input-artifact provenance wiring.

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_input_artifacts.py

Synthetic artifacts only; no real canonical data, no CatBoost. The registry
coverage test reads ``features.py`` via ``ast`` (importing it would pull in
the feature layers) rather than importing the registry.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import input_artifacts  # noqa: E402

# Registry entries whose feature columns join the canonical component
# embeddings artifact (follow-up: 2/3/11 plus 4, "4-v2", 5, 10, 12).
EMBEDDING_ENTRIES = [2, 3, 4, "4-v2", 5, 10, 11, 12]
EMBEDDINGS_REL_NAME = "DEFAULT_EMBEDDINGS_REL"
EMBEDDINGS_PROVENANCE = {"component_embeddings": ["model", "library_versions"]}


def _write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _feature_sets_ast() -> dict:
    """``{registry key: entry ast.Dict}`` read from ``features.py`` via ``ast``.

    Importing ``features`` pulls in pandas via the feature layers; the
    provenance declarations are plain dict literals, so an ``ast`` read keeps
    this suite stdlib-only (same technique as ``gbmatrix.py``'s fallback).
    """
    tree = ast.parse((SCRIPT_DIR / "features.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "FEATURE_SETS"
                for t in node.targets
            )
            and isinstance(node.value, ast.Dict)
        ):
            return {
                key.value: value
                for key, value in zip(node.value.keys, node.value.values)
                if isinstance(key, ast.Constant) and isinstance(value, ast.Dict)
            }
    raise AssertionError("FEATURE_SETS dict literal not found in features.py")


def _literal(node):
    """Literal value of an ``ast`` node (constant, name, list or dict)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.List):
        return [_literal(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    raise AssertionError(f"unsupported ast node: {type(node).__name__}")


def _entry_field(entry: ast.Dict, name: str):
    for key, value in zip(entry.keys, entry.values):
        if isinstance(key, ast.Constant) and key.value == name:
            return _literal(value)
    return None


def test_registry_declares_component_embeddings_for_embedding_entries():
    """Every embeddings-using entry declares the artifact + provenance keys."""
    sets = _feature_sets_ast()
    for key in EMBEDDING_ENTRIES:
        assert key in sets, f"registry entry {key!r} missing"
        artifacts = _entry_field(sets[key], "artifacts")
        assert artifacts is not None, f"entry {key!r} declares no artifacts"
        assert artifacts.get("component_embeddings") == EMBEDDINGS_REL_NAME, key
        assert _entry_field(sets[key], "artifact_provenance") == \
            EMBEDDINGS_PROVENANCE, key
    # the calendar entries keep semesterstatus alongside the embeddings artifact
    for key in (4, "4-v2"):
        assert _entry_field(sets[key], "artifacts").get("semesterstatus") == \
            "DEFAULT_SEMESTERSTATUS_REL", key
    # entry 1 joins no canonical artifact
    assert _entry_field(sets[1], "artifacts") is None


def test_collect_sha256_and_declared_provenance():
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "emb.json"
        payload = {
            "schema_version": "v1",
            "model": {"id": "google/embeddinggemma-2", "revision": "abc"},
            "library_versions": {"sentence-transformers": "6.2.0"},
            "components": {"Pommes": [0.1, 0.2]},
        }
        _write(art, payload)
        feature_set = {
            "artifacts": {"component_embeddings": str(art)},
            "artifact_provenance": {
                "component_embeddings": ["model", "library_versions"]
            },
        }
        block, paths = input_artifacts.collect(feature_set, 2)
        assert block["component_embeddings_sha256"] == hashlib.sha256(
            art.read_bytes()
        ).hexdigest()
        assert block["component_embeddings_provenance"] == {
            "model": payload["model"],
            "library_versions": payload["library_versions"],
        }
        assert paths["component_embeddings"] == art


def test_collect_sha256_only_without_provenance_declaration():
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "semesterstatus.json"
        _write(art, {"schema_version": "v1", "data": {}})
        block, _ = input_artifacts.collect(
            {"artifacts": {"semesterstatus": str(art)}}, 4
        )
        assert set(block) == {"semesterstatus_sha256"}


def test_collect_empty_without_artifacts():
    block, paths = input_artifacts.collect({}, 1)
    assert block == {}
    assert paths == {}


def test_collect_missing_artifact_aborts():
    feature_set = {"artifacts": {"component_embeddings": "/no/such/artifact.json"}}
    try:
        input_artifacts.collect(feature_set, 2)
    except SystemExit as exc:
        assert "declared input artifact not found" in str(exc)
    else:
        raise AssertionError("missing artifact must abort")


def test_collect_missing_provenance_key_aborts():
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "emb.json"
        _write(art, {"schema_version": "v1"})
        feature_set = {
            "artifacts": {"component_embeddings": str(art)},
            "artifact_provenance": {"component_embeddings": ["model"]},
        }
        try:
            input_artifacts.collect(feature_set, 2)
        except SystemExit as exc:
            assert "lacks the provenance key" in str(exc)
        else:
            raise AssertionError("missing provenance key must abort")


def test_collect_non_object_json_aborts():
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "emb.json"
        _write(art, ["not", "an", "object"])
        feature_set = {
            "artifacts": {"component_embeddings": str(art)},
            "artifact_provenance": {"component_embeddings": ["model"]},
        }
        try:
            input_artifacts.collect(feature_set, 2)
        except SystemExit as exc:
            assert "is not a JSON object" in str(exc)
        else:
            raise AssertionError("non-object JSON must abort")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {test.__name__}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
