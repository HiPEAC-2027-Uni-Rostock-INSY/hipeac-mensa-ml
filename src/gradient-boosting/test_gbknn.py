#!/usr/bin/env python3
"""Fixture tests for the embedding-prior study feature layer (gbknn + gbembed PCA + registry entry 11).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    .venv/bin/python src/gradient-boosting/test_gbknn.py

The fixture is **synthetic** (a few components over four ISO weeks in 2023,
hand-crafted 256-dim embeddings loaded through a temporary artifact) — it
exercises the code paths, not the real data. Covered:

- ``knn_prior`` against an independent brute-force reference (pool building,
  cosine top-k, linear weighting, median, self-exclusion);
- the leak test: a component that first appears AFTER the cutoff is
  never in a neighbour pool — even when its embedding makes it the nearest
  neighbour and its mean would dominate the prior;
- empty-pool rows (the first weeks) stay NaN; gated NaN stays NaN;
- the ``same_category`` sub-variant pools only same-category components;
- ``fit_pca`` determinism, the sign-fix convention, the fit-set restriction
  (components first occurring after 2025-06-30 never shape the basis), and
  agreement with a manual SVD of the fit subset;
- the variant derivation (gating + column sets) and the registry invariants
  of entry 11;
- py_compile of the CLI scripts.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import features  # noqa: E402
import gbembed  # noqa: E402
import gbknn  # noqa: E402
from gbknn import (  # noqa: E402
    CATEGORY_FEATURE,
    KNN_FEATURES,
    VARIANT_TRANSFORMS,
    knn_prior,
    variant_columns,
    variant_frame,
)
from gbdata import build_features  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]

DIM = 256


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float64")
    return v / np.linalg.norm(v)


# --- synthetic fixture ------------------------------------------------------- #
# Five weeks of a single-location mensa. Components:
#   A  lunch_component, high volume, present from week 1
#   B  lunch_component, low volume, present from week 1
#   C  cafe_bakery, first occurrence week 2, embedding near A
#   D  snack_beverage, first occurrence week 3, embedding near B
#   E  cafe_bakery, first occurrence week 4, embedding NEARLY IDENTICAL to C
#      (its tiny volume would dominate C's prior if the pool leaked)
#   Z  lunch_component, first occurrence 2025-07-01 (after the PCA fit cutoff)
#   P01..P12  other_food fillers seeded in week 1 — the PCA basis needs at
#   least 16 fit components (16 retained directions)
def make_embeddings() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base_a = _unit(rng.normal(size=DIM))
    base_b = _unit(rng.normal(size=DIM))
    c_vec = _unit(0.9 * base_a + 0.1 * _unit(rng.normal(size=DIM)))
    vec = {
        "A": base_a,
        "B": base_b,
        "C": c_vec,
        "D": _unit(0.9 * base_b + 0.1 * _unit(rng.normal(size=DIM))),
        # E: nearly identical to C — cos(E, C) > cos(A, C), the adversarial
        # future neighbour (E first occurs in week 4)
        "E": _unit(c_vec + 0.01 * _unit(rng.normal(size=DIM))),
        "Z": _unit(rng.normal(size=DIM)),
    }
    for i in range(1, 13):
        vec[f"P{i:02d}"] = _unit(rng.normal(size=DIM))
    return pd.DataFrame(vec, index=[f"emb_{i:03d}" for i in range(DIM)]).T


def make_mensa() -> pd.DataFrame:
    rows = []
    def add(day, comp, sold, category, veg=None):
        rows.append(
            {"location": "mensa-sued", "date": pd.Timestamp(day),
             "component": comp, "category": category, "sold": float(sold),
             "veg": veg}
        )

    # week 1 (2023-01-02 ..): A and B seed the pool, plus PCA fillers
    add("2023-01-02", "A", 100, "lunch_component")
    add("2023-01-03", "B", 10, "lunch_component")
    for i in range(1, 13):
        add("2023-01-04", f"P{i:02d}", 15 + i, "other_food")
    # week 2 (2023-01-09 ..): C first occurs (pool: A, B)
    add("2023-01-09", "A", 110, "lunch_component")
    add("2023-01-10", "B", 12, "lunch_component")
    add("2023-01-11", "C", 50, "cafe_bakery")
    # week 3 (2023-01-16 ..): D first occurs (pool: A, B, C)
    add("2023-01-16", "A", 105, "lunch_component")
    add("2023-01-17", "D", 30, "snack_beverage")
    add("2023-01-18", "C", 48, "cafe_bakery")
    # week 4 (2023-01-23 ..): E first occurs (pool: A, B, C, D)
    add("2023-01-23", "E", 7, "cafe_bakery")
    add("2023-01-24", "C", 52, "cafe_bakery")
    # late first occurrence (after the PCA fit cutoff 2025-06-30)
    add("2025-07-01", "Z", 40, "lunch_component")
    return pd.DataFrame(rows)


def write_embeddings_artifact(embeddings: pd.DataFrame, directory: Path) -> Path:
    payload = {
        "schema_version": "v1",
        "model": {
            "id": "synthetic-fixture",
            "truncate_dim": DIM,
            "normalize": "l2",
            "dtype": "float32",
        },
        "components": {
            comp: [float(x) for x in vec]
            for comp, vec in embeddings.iterrows()
        },
    }
    path = directory / "component_embeddings.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


class Fixture:
    """Loaded fixture: feature table + embeddings frame."""

    def __init__(self):
        self.embeddings = make_embeddings()
        self.mensa = make_mensa()
        self.table = build_features(self.mensa)


FIXTURE = Fixture()


def reference_knn(frame: pd.DataFrame, embeddings: pd.DataFrame, k: int,
                  same_category: bool = False, include_self: bool = False) -> pd.DataFrame:
    """Independent brute-force reference for knn_prior (slow, obviously right).

    ``include_self`` is the *leak* mode: the row's own component stays in its
    pool (what a self-leak would produce), used to prove self-exclusion.
    """
    out = pd.DataFrame(np.nan, index=frame.index, columns=KNN_FEATURES)
    for i, row in frame.iterrows():
        cutoff = pd.Timestamp(row["cutoff"])
        comp = row["component"]
        hist = frame[pd.to_datetime(frame["date"]) <= cutoff]
        if not include_self:
            hist = hist[hist["component"] != comp]
        if same_category:
            hist = hist[hist[CATEGORY_FEATURE] == row[CATEGORY_FEATURE]]
        if hist.empty:
            continue
        pool = sorted(hist["component"].unique())
        means = np.array([hist.loc[hist["component"] == c, "sold"].mean()
                          for c in pool])
        v = embeddings.loc[comp].to_numpy(dtype="float64")
        sims = np.array([float(v @ embeddings.loc[c].to_numpy(dtype="float64"))
                         for c in pool])
        k_eff = min(k, len(pool))
        top = np.argsort(-sims, kind="stable")[:k_eff]
        sim_k, mean_k = sims[top], means[top]
        w = sim_k.sum()
        out.loc[i] = [
            float((sim_k * mean_k).sum() / w) if w > 0 else float(mean_k.mean()),
            float(np.median(mean_k)),
            float(sim_k[0]),
            float(sim_k.mean()),
        ]
    return out


# --- knn_prior --------------------------------------------------------------- #

def test_knn_prior_matches_reference():
    got = knn_prior(FIXTURE.table, FIXTURE.embeddings, k=10)
    want = reference_knn(FIXTURE.table, FIXTURE.embeddings, k=10)
    for col in KNN_FEATURES:
        g, w = got[col].to_numpy(dtype="float64"), want[col].to_numpy(dtype="float64")
        assert np.allclose(g, w, rtol=1e-12, atol=1e-12, equal_nan=True), col


def test_future_component_never_in_pool():
    """The plan's leak test: E first occurs in week 4 — when C is scored in
    week 3 (cutoff 2023-01-15), E must not be a neighbour even though
    cos(E, C) > cos(anything, C) and E's tiny mean would dominate the prior."""
    table = FIXTURE.table
    row = table[(table["component"] == "C")
                & (pd.to_datetime(table["date"]) == pd.Timestamp("2023-01-18"))]
    assert len(row) == 1
    cutoff = pd.Timestamp(row.iloc[0]["cutoff"])
    assert pd.Timestamp("2025-07-01") > cutoff  # sanity: Z is future for every row
    assert pd.Timestamp("2023-01-23") > cutoff  # E first occurs after the cutoff

    got = knn_prior(table, FIXTURE.embeddings, k=10)
    e = FIXTURE.embeddings.loc["C"].to_numpy() @ FIXTURE.embeddings.loc["E"].to_numpy()
    a = FIXTURE.embeddings.loc["C"].to_numpy() @ FIXTURE.embeddings.loc["A"].to_numpy()
    assert e > a, "fixture: E must be C's nearest embedding (adversarial)"

    # the reference pool at that cutoff is {A, B} (C excluded as self)
    want = reference_knn(table, FIXTURE.embeddings, k=10)
    for col in KNN_FEATURES:
        assert np.isclose(got.loc[row.index[0], col],
                          want.loc[row.index[0], col], rtol=1e-12)

    # and the values would differ if E leaked in (E's mean 7 vs A's ~105)
    hist = table[(pd.to_datetime(table["date"]) <= cutoff)
                 & (table["component"] != "C")]
    assert "E" not in set(hist["component"]), "future component in pool"
    # pool = everything first-occurring <= cutoff, minus C itself; D, E, Z
    # all first occur after this row's cutoff
    assert set(hist["component"]) == set(table["component"]) - {"C", "D", "E", "Z"}
    knn_mean = got.loc[row.index[0], "knn_mean_sold"]
    # nearest neighbour is A (not the future E): sim1 matches cos(C, A)
    # and is well below cos(C, E) — the value a pool leak would produce
    assert np.isclose(got.loc[row.index[0], "knn_sim1"], a, rtol=1e-9)
    assert got.loc[row.index[0], "knn_sim1"] < e - 0.001


def test_self_exclusion():
    table = FIXTURE.table
    got = knn_prior(table, FIXTURE.embeddings, k=10)
    # A in week 2 (has history): pool minus self — the without-self reference
    # must match, and the with-self variant (what a leak would produce)
    # must differ, because cos(A, A) = 1 would dominate the weights
    row = table[(table["component"] == "A")
                & (pd.to_datetime(table["date"]) == pd.Timestamp("2023-01-09"))]
    assert len(row) == 1
    without = reference_knn(table, FIXTURE.embeddings, k=10)
    with_self = reference_knn(table, FIXTURE.embeddings, k=10, include_self=True)
    for col in KNN_FEATURES:
        assert np.isclose(got.loc[row.index[0], col],
                          without.loc[row.index[0], col], rtol=1e-12), col
    # the leak mode must differ: with self in the pool, cos(A, A) = 1.0 wins
    # the top-k and drags the prior toward A's own cutoff-known mean
    assert np.isclose(with_self.loc[row.index[0], "knn_sim1"], 1.0, atol=1e-12)
    assert got.loc[row.index[0], "knn_sim1"] < 0.999  # no self at sim 1.0
    assert not np.isclose(got.loc[row.index[0], "knn_mean_sold"],
                          with_self.loc[row.index[0], "knn_mean_sold"],
                          rtol=1e-3)


def test_topk_and_linear_weighting():
    table = FIXTURE.table
    got = knn_prior(table, FIXTURE.embeddings, k=1)  # k=1: nearest neighbour only
    row = table[(table["component"] == "C")
                & (pd.to_datetime(table["date"]) == pd.Timestamp("2023-01-11"))]
    hist = table[(pd.to_datetime(table["date"]) <= pd.Timestamp("2023-01-08"))]
    a_mean = hist.loc[hist["component"] == "A", "sold"].mean()
    # A is C's nearest (cos > B), so with k=1 mean = median = A's mean
    assert np.isclose(got.loc[row.index[0], "knn_mean_sold"], a_mean, rtol=1e-12)
    assert np.isclose(got.loc[row.index[0], "knn_median_sold"], a_mean, rtol=1e-12)

    got10 = knn_prior(table, FIXTURE.embeddings, k=10)
    # with the full pool of 2: weighted mean and mean-of-2 median
    w = reference_knn(table, FIXTURE.embeddings, k=10)
    for col in KNN_FEATURES:
        assert np.isclose(got10.loc[row.index[0], col],
                          w.loc[row.index[0], col], rtol=1e-12)


def test_empty_pool_rows_are_nan():
    got = knn_prior(FIXTURE.table, FIXTURE.embeddings, k=10)
    week1 = FIXTURE.table[pd.to_datetime(FIXTURE.table["date"])
                          < pd.Timestamp("2023-01-08")]
    assert len(week1) == 14  # A, B and the 12 PCA fillers
    for col in KNN_FEATURES:
        assert got.loc[week1.index, col].isna().all(), col


def test_same_category_pool():
    table = gbknn._join_category(FIXTURE.table, FIXTURE.mensa)
    got = knn_prior(table, FIXTURE.embeddings, k=10, same_category=True)
    want = reference_knn(table, FIXTURE.embeddings, k=10, same_category=True)
    for col in KNN_FEATURES:
        g = got[col].to_numpy(dtype="float64")
        w = want[col].to_numpy(dtype="float64")
        assert np.allclose(g, w, rtol=1e-12, atol=1e-12, equal_nan=True), col
    # D (snack_beverage) in week 3: A/B/C are other categories -> NaN
    row = table[(table["component"] == "D")
                & (pd.to_datetime(table["date"]) == pd.Timestamp("2023-01-17"))]
    assert len(row) == 1
    for col in KNN_FEATURES:
        assert pd.isna(got.loc[row.index[0], col]), col


def test_gated_nan_stays_nan():
    # gating semantics: NaN stays NaN (0 x NaN = NaN), matching variant_frame
    frame = FIXTURE.table.copy()
    gated = np.where(frame["has_history"] == 1, 0.0, np.nan) * (
        (1 - frame["has_history"]).to_numpy(dtype="float64")
    )
    assert np.isnan(gated).sum() == int((frame["has_history"] == 0).sum())
    # ...and a NaN kNN value gated on a history row stays NaN, not 0
    knn = knn_prior(frame, FIXTURE.embeddings, k=10)
    gated_knn = knn["knn_mean_sold"].to_numpy(dtype="float64") * (
        (1 - frame["has_history"]).to_numpy(dtype="float64")
    )
    n_nan = int(np.isnan(knn["knn_mean_sold"].to_numpy(dtype="float64")).sum())
    assert int(np.isnan(gated_knn).sum()) == n_nan


# --- fit_pca ------------------------------------------------------------ #

def test_fit_pca_deterministic_and_sign_fixed():
    first = pd.to_datetime(FIXTURE.table.groupby("component")["date"].min())
    one = gbembed.fit_pca(FIXTURE.embeddings, first)
    two = gbembed.fit_pca(FIXTURE.embeddings, first)
    assert list(one.columns) == gbembed.pca_columns()
    pd.testing.assert_frame_equal(one, two)
    # sign convention: the basis is sign-fixed via the projection — running
    # twice identical proves determinism; check the manual SVD agreement below


def test_fit_pca_matches_manual_svd_and_excludes_late_components():
    first = pd.to_datetime(FIXTURE.table.groupby("component")["date"].min())
    got = gbembed.fit_pca(FIXTURE.embeddings, first)
    # fit set: every component except Z (first occurrence 2025-07-01 > cutoff)
    fit_names = sorted(c for c in first.index
                       if first[c] <= gbembed.PCA_FIT_CUTOFF)
    assert "Z" not in fit_names
    assert set(fit_names) == {"A", "B", "C", "D", "E"} | {f"P{i:02d}" for i in range(1, 13)}
    X = FIXTURE.embeddings.loc[fit_names].to_numpy(dtype="float64")
    mu = X.mean(axis=0)
    _U, _S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    for j in range(Vt.shape[0]):
        m = int(np.argmax(np.abs(Vt[j])))
        if Vt[j, m] < 0:
            Vt[j] = -Vt[j]
    expected = (FIXTURE.embeddings.to_numpy(dtype="float64") - mu) @ Vt[:16].T
    assert np.allclose(got.to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_fit_pca_fit_set_restriction_changes_basis():
    # a component first occurring after the cutoff must not shape the basis:
    # including Z in the fit set would change the projections
    first = pd.to_datetime(FIXTURE.table.groupby("component")["date"].min())
    without = gbembed.fit_pca(FIXTURE.embeddings, first)
    late = first.copy()
    late["Z"] = pd.Timestamp("2025-01-01")  # now inside the fit window
    with_z = gbembed.fit_pca(FIXTURE.embeddings, late)
    assert not np.allclose(without.to_numpy(), with_z.to_numpy())


def test_pca_basis_provenance_pins_the_basis():
    # the run.json PCA provenance is deterministic and sensitive to a
    # changed fit set (a different basis must yield a different fingerprint)
    first = pd.to_datetime(FIXTURE.table.groupby("component")["date"].min())
    one = gbembed.pca_basis_provenance(
        FIXTURE.embeddings, first, source="component_embeddings"
    )
    two = gbembed.pca_basis_provenance(
        FIXTURE.embeddings, first, source="component_embeddings"
    )
    assert one == two
    assert one["source"] == "component_embeddings"
    assert one["fit_cutoff"] == str(gbembed.PCA_FIT_CUTOFF.date())
    assert one["n_components"] == gbembed.PCA_COMPONENTS
    # A-E + P01..P12 (Z first occurs after the cutoff)
    assert one["n_fit_components"] == 17
    assert len(one["basis_sha256"]) == 64
    late = first.copy()
    late["Z"] = pd.Timestamp("2025-01-01")  # now inside the fit window
    changed = gbembed.pca_basis_provenance(
        FIXTURE.embeddings, late, source="component_embeddings"
    )
    assert changed["n_fit_components"] == 18
    assert changed["basis_sha256"] != one["basis_sha256"]


def test_fit_pca_requires_fit_support():
    first = pd.to_datetime(FIXTURE.table.groupby("component")["date"].min())
    late_only = first.copy()
    for c in late_only.index:
        late_only[c] = pd.Timestamp("2025-07-01")
    try:
        gbembed.fit_pca(FIXTURE.embeddings, late_only)
    except SystemExit:
        return
    raise AssertionError("fit_pca accepted an empty fit set")


# --- superset + variants + registry ------------------------------------------- #

def test_superset_variants_and_registry():
    # a synthetic artifact through the env var so the frozen loaders run
    with tempfile.TemporaryDirectory() as tmp:
        path = write_embeddings_artifact(FIXTURE.embeddings, Path(tmp))
        old = os.environ.get(gbembed.EMBEDDINGS_PATH_ENV)
        os.environ[gbembed.EMBEDDINGS_PATH_ENV] = str(path)
        try:
            superset = gbknn.build_iter11_superset(FIXTURE.mensa)
            assert set(KNN_FEATURES) <= set(superset.columns)
            assert set(gbembed.embedding_columns()) <= set(superset.columns)
            assert set(gbembed.pca_columns()) <= set(superset.columns)
            assert CATEGORY_FEATURE in superset.columns
            # superset kNN is ungated: present (non-NaN) on rows with history
            hist_rows = superset[superset["has_history"] == 1]
            assert hist_rows["knn_mean_sold"].notna().sum() > 0
            # superset emb is raw (ungated): nonzero on rows with history
            assert (hist_rows["emb_000"] != 0).any()
            # superset PCA is gated: exactly zero wherever has_history == 1
            for col in gbembed.pca_columns():
                assert (superset.loc[superset["has_history"] == 1, col] == 0).all()

            # --- variants ---------------------------------------------------
            hh1 = superset["has_history"] == 1
            f1 = variant_frame(superset, "f1")
            assert CATEGORY_FEATURE in f1.columns
            assert set(gbembed.embedding_columns()) <= set(f1.columns)
            assert not set(KNN_FEATURES) & set(f1.columns)
            for col in gbembed.embedding_columns():
                assert (f1.loc[hh1, col] == 0).all()  # gated like iter3

            f2u = variant_frame(superset, "f2u")
            # the frame carries the metadata block + exactly the variant's
            # model-input columns (the registry order matters for the Pool,
            # not for the table file; 'component' is both a metadata key and
            # a model input, so it stays in both sides)
            meta = {"location", "date", "cutoff", "sold"}
            assert set(f2u.columns) - meta == set(variant_columns("f2u"))
            assert (f2u.loc[hh1, "knn_mean_sold"] != 0).any()  # ungated
            for col in gbembed.embedding_columns():
                assert (f2u.loc[hh1, col] == 0).all()

            f2g = variant_frame(superset, "f2g")
            for col in KNN_FEATURES:
                gated_vals = f2g.loc[hh1, col]
                # 0 x NaN = NaN: gated means zero-or-NaN on history rows
                assert gated_vals.isna().all() or (gated_vals == 0).all()

            f3 = variant_frame(superset, "f3")
            assert not set(gbembed.embedding_columns()) & set(f3.columns)
            assert not set(KNN_FEATURES) & set(f3.columns)
            assert set(gbembed.pca_columns()) <= set(f3.columns)

            f23 = variant_frame(superset, "f23")
            assert set(f23.columns) - meta == set(variant_columns("f23"))
            assert set(f23.columns) & set(gbembed.embedding_columns()) == set()

            # --- registry invariants ----------------------------------------
            entry = features.FEATURE_SETS[11]
            assert entry["columns"] == variant_columns("f23")
            assert entry["categorical"] == features.FEATURE_SETS[1]["categorical"] + [CATEGORY_FEATURE]
            assert set(entry["variants"]) == set(VARIANT_TRANSFORMS)
            for tag, spec in entry["variants"].items():
                assert spec["columns"] == variant_columns(tag), tag
                assert spec["categorical"] == entry["categorical"], tag
            assert entry["artifacts"]["component_embeddings"] == \
                gbembed.DEFAULT_EMBEDDINGS_REL
            # artifact provenance keys + the deterministic PCA-basis
            # provenance marker
            assert entry["artifact_provenance"] == {
                "component_embeddings": ["model", "library_versions"]
            }
            assert entry["pca_basis"] == {"source": "component_embeddings"}
            assert "ladder slot is an open user decision" in entry["description"]
        finally:
            if old is None:
                os.environ.pop(gbembed.EMBEDDINGS_PATH_ENV, None)
            else:
                os.environ[gbembed.EMBEDDINGS_PATH_ENV] = old


def test_variant_tags_documented():
    for tag, spec in VARIANT_TRANSFORMS.items():
        assert spec["description"], tag
        assert spec["emb"] in (None, "gated"), tag
        assert spec["knn"] in (None, "ungated", "gated"), tag
        assert isinstance(spec["pca"], bool), tag
    assert set(VARIANT_TRANSFORMS) == {"f1", "f2u", "f2g", "f3", "f23"}


def test_cli_scripts_compile():
    for name in ("process.py", "train.py", "spotcheck.py", "fslices.py"):
        py_compile.compile(str(SCRIPT_DIR / name), doraise=True)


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
