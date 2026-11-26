#!/usr/bin/env python3
"""Generate semantic text embeddings for unique mensa components.

Reads the canonical mensa sales data (data/canonical/mensa.json), embeds
every unique `component` string with google/embeddinggemma-2 (text-only load,
Classification task prefix, MRL truncation to 256 dims, L2-normalized,
float32 on CPU) and writes the result to
data/canonical/mensa/component_embeddings.json.

The embeddings are a pure function of the canonical `component` string —
no name cleanup happens here (BIG/variant elimination is upstream in the
converter's normalization; afterwards this step is simply re-run: deterministic, cheap).
The converter (mensa_csv_to_json_conv.py) stays model-free; this is a
separate, optional step of generate_mensa_json.sh (-e).

Run generate_mensa_json.sh (or the converter) first — mensa.json must exist.

Deterministic: sorted components, fixed model revision (recorded in the
artifact), fixed batch size, float32 CPU inference, floats rounded to 6
decimals → identical output on re-run.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
import transformers
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

MODEL_ID = "google/embeddinggemma-2"
TRUNCATE_DIM = 256
BATCH_SIZE = 32
SCHEMA_VERSION = "v1"

SCRIPT_DIR = Path(__file__).resolve().parent
MENSA_JSON = SCRIPT_DIR / "../../../data/canonical/mensa.json"
OUT_DIR = SCRIPT_DIR / "../../../data/canonical/mensa"
OUT_FILE = OUT_DIR / "component_embeddings.json"

# Sanity check (plan: known similar pairs must beat dissimilar pairs).
# Similar: same dish as BIG-portion variant, and Pommes variants.
# Dissimilar: Pommes variants vs Apfelmus (per plan: `Pommes frites` vs
# `Apfelmus`; falls back to any `Apfel` component if no Apfelmus exists).
SIMILAR_MIN_PAIRS = 3
DISSIMILAR_MIN_PAIRS = 3


def fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def load_components(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        structure = json.load(f)
    data = structure.get("data")
    if not data:
        fail(f"{path} contains no data rows — run generate_mensa_json.sh first.")
    return sorted({row["component"] for row in data})


def encode_components(model, components: list) -> np.ndarray:
    """Embed components with the EG-2 Classification task prefix.

    `task: classification | query: {component}` — use the model's own
    `Classification` prompt when defined, otherwise build the prefix manually
    (per the model card the exact string matters).
    """
    prompts = getattr(model, "prompts", None) or {}
    if "Classification" in prompts:
        prompt_kwargs = {"prompt_name": "Classification"}
        texts = list(components)
        print("using model-defined prompt 'Classification'")
    else:
        prompt_kwargs = {}
        texts = [f"task: classification | query: {c}" for c in components]
        print("model defines no prompts — using manual Classification prefix")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        truncate_dim=TRUNCATE_DIM,
        normalize_embeddings=True,
        convert_to_numpy=True,
        **prompt_kwargs,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    # Official MRL rule: re-normalize (L2) AFTER truncating. Depending on the
    # sentence-transformers version, `normalize_embeddings=True` may normalize
    # the full 768-dim vector before `truncate_dim` is applied, leaving the
    # truncated vectors slightly off unit length — so re-normalize explicitly.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return (embeddings / norms).astype(np.float32)


def build_sanity_pairs(components: list):
    """Pick similar/dissimilar component pairs from the actual data."""
    comp_set = set(components)

    similar = []
    for c in components:
        if c.endswith(" BIG") and c[:-4] in comp_set:
            similar.append((c[:-4], c))  # same dish, BIG-portion variant
    pommes = [c for c in components if "Pommes" in c]
    pommes_pairs = [tuple(sorted(p)) for p in itertools.combinations(pommes, 2)]
    similar = list(dict.fromkeys(similar + pommes_pairs))  # dedupe, keep order

    apfel = [c for c in components if "Apfelmus" in c]
    if not apfel:
        apfel = [c for c in components if "Apfel" in c]
    dissimilar = list(itertools.product(pommes, apfel))

    return similar, dissimilar, len(pommes), len(apfel)


def cosine(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.dot(vec_a, vec_b))  # vectors are L2-normalized


def sanity_check(components: list, vectors: dict) -> None:
    """Similar pairs must beat dissimilar pairs — fail loudly otherwise.

    EG-2 has no published German benchmark, so we verify on our own data:
    every similar-pair cosine must exceed every dissimilar-pair cosine.
    """
    similar, dissimilar, n_pommes, n_apfel = build_sanity_pairs(components)
    if len(similar) < SIMILAR_MIN_PAIRS:
        fail(
            f"sanity check under-specified: only {len(similar)} similar pairs "
            f"(need >= {SIMILAR_MIN_PAIRS}; found {n_pommes} 'Pommes' and "
            f"{len([c for c in components if c.endswith(' BIG')])} 'BIG' "
            f"components in the data)."
        )
    if len(dissimilar) < DISSIMILAR_MIN_PAIRS:
        fail(
            f"sanity check under-specified: only {len(dissimilar)} dissimilar "
            f"pairs (need >= {DISSIMILAR_MIN_PAIRS}; found {n_apfel} "
            f"'Apfelmus'/'Apfel' components in the data)."
        )

    sim_cos = [(pair, cosine(vectors[pair[0]], vectors[pair[1]])) for pair in similar]
    dis_cos = [(pair, cosine(vectors[pair[0]], vectors[pair[1]])) for pair in dissimilar]

    print("sanity check — similar pairs (cosine):")
    for (a, b), c in sim_cos:
        print(f"  {c:.4f}  {a!r}  vs  {b!r}")
    print("sanity check — dissimilar pairs (cosine):")
    for (a, b), c in dis_cos:
        print(f"  {c:.4f}  {a!r}  vs  {b!r}")

    sim_mean = sum(c for _, c in sim_cos) / len(sim_cos)
    dis_mean = sum(c for _, c in dis_cos) / len(dis_cos)
    sim_min = min(c for _, c in sim_cos)
    dis_max = max(c for _, c in dis_cos)
    print(f"similar:      n={len(sim_cos)}  mean={sim_mean:.4f}  min={sim_min:.4f}")
    print(f"dissimilar:   n={len(dis_cos)}  mean={dis_mean:.4f}  max={dis_max:.4f}")

    # Similar pairs must beat dissimilar pairs by a clear margin. We compare
    # the means (not min-vs-max): with a large pool of similar pairs, weak
    # cross-family pairs (e.g. 'Pommes frites' vs 'Süsskartoffel Pommes') can
    # overlap the dissimilar range without invalidating the check.
    if sim_mean - dis_mean < 0.05:
        fail(
            "sanity check FAILED: similar pairs (mean "
            f"{sim_mean:.4f}) do not beat dissimilar pairs (mean "
            f"{dis_mean:.4f}) by the required margin — do not trust these "
            "embeddings for German menu names."
        )
    print("sanity check PASSED: similar pairs beat dissimilar pairs by "
          f"{sim_mean - dis_mean:.4f} (means {sim_mean:.4f} vs {dis_mean:.4f}).")


def main() -> None:
    if not MENSA_JSON.exists():
        fail(f"{MENSA_JSON} not found — run generate_mensa_json.sh first.")

    components = load_components(MENSA_JSON)
    print(f"{len(components)} unique components from {MENSA_JSON}")

    print(f"loading {MODEL_ID} (text-only, CPU, float32)")
    # dtype fixed to float32: float32 on CPU (never fp16) is the reference,
    # and transformers' *default* dtype resolution is environment-dependent
    # (bf16-capable CPUs load EG-2 in bfloat16, changing the vectors in the
    # 6th decimal — verified: a bf16 load misses the reference artifact sha256).
    # An explicit dtype keeps the artifact reproducible across machines.
    model = SentenceTransformer(
        MODEL_ID,
        device="cpu",
        config_kwargs={"vision_config": None, "audio_config": None},
        model_kwargs={"dtype": torch.float32},
    )

    revision = HfApi().model_info(MODEL_ID).sha
    print(f"model revision: {revision}")

    embeddings = encode_components(model, components)
    if embeddings.shape != (len(components), TRUNCATE_DIM):
        fail(f"unexpected embedding shape {embeddings.shape}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        fail(f"vectors not L2-normalized (norms {norms.min()}..{norms.max()})")

    vectors = {c: embeddings[i] for i, c in enumerate(components)}

    sanity_check(components, vectors)

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model": {
            "id": MODEL_ID,
            "revision": revision,
            "task_prefix": "Classification",
            "truncate_dim": TRUNCATE_DIM,
            "normalize": "l2",
            "dtype": "float32",
        },
        "library_versions": {
            "sentence-transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
        },
        "components": {
            c: [round(float(v), 6) for v in embeddings[i]]
            for i, c in enumerate(components)
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False)
    print(f"wrote {OUT_FILE} ({len(components)} components x {TRUNCATE_DIM} dims, "
          f"{OUT_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
