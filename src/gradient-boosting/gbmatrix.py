#!/usr/bin/env python3
"""gbmatrix — batch runner for named gradient-boosting variant runs.

Executes the append-only run matrix in ``gbmatrix_runs.py`` — the "smart
variants" of the gradient-boosting configuration (config x loss x seed x
feature-variant x refit combinations) — as
ONE batch and logs every run's values into a single sweep table, instead of
hand-written command sequences whose results scatter over ``iterN-<tag>/``
dirs.

Usage (from the repo root):

    # inspect / validate the matrix (local, no compute)
    .venv/bin/python src/gradient-boosting/gbmatrix.py list
    .venv/bin/python src/gradient-boosting/gbmatrix.py validate
    .venv/bin/python src/gradient-boosting/gbmatrix.py dry-run --sweep main --units 2

    # emit the primary-host entry-point script (run it by hand on the primary
    #     training host: bash <dir>/run-<sweep>.sh )
    .venv/bin/python src/gradient-boosting/gbmatrix.py emit-script --sweep main --out /tmp/gbmatrix-scripts

    # execution modes (used by the emitted script; --shard i/n selects the
    # round-robin shard, one fit at a time per unit, CPU only)
    .venv/bin/python src/gradient-boosting/gbmatrix.py run --sweep main --shard 0/2 --cpuset 5-9,15-19
    .venv/bin/python src/gradient-boosting/gbmatrix.py collect --sweep main

Sweep log: ``data/sweeps/<sweep>.shard<i>.csv`` rows are appended after each
entry (resumable: a completed entry is skipped on re-run), and
``collect`` merges all shards into ``data/sweeps/<sweep>.csv`` + ``.json`` —
one row per run with the full resolved hyperparameters (from ``run.json``),
the commands, wall time, and the headline test metrics (from
``metrics.json``), the same shape as ``data/tuning/v2_trials.csv``.

Execution: heavy runs happen only on the training hosts. Only the primary host is directly reachable; the peer host is reached
FROM the primary over the direct link via its ssh alias (in the primary's
``~/.ssh/config`` — the address stays out of the repo). The emitted script
therefore runs shard 0 locally on the primary and shard 1 on the peer — job-level
fan-out only, never multi-node CatBoost (pointless at ~46k rows and blocked
on the training hosts' GPU stack). Within a unit one fit runs
at a time, bound to the 10 P-cores (``--cpuset 5-9,15-19``,
``thread_count=10``; the catboost#3126 deadlock workaround). CPU only.

Guardrails enforced by ``validate``: every ``train.py`` step passes
``--config`` explicitly (never the default) and a *tagged*
``--model-dir`` under ``data/models/gradient-boosting/`` (canonical
``iter<N>`` dirs are rejected, so ladder artifacts stay untouched);
``--loss`` / ``--iteration`` / ``--variant`` must exist in the registries;
``process.py`` / ``rolling.py`` steps pass tagged output paths. Selection
never reads the test window — entries score it for reporting only, choices
are made on <= 2025 data (tracks README rules).

This module imports only the stdlib + ``configs`` (pure python) at import
time; ``features`` (pandas) is imported lazily and ``train.LOSS_SPECS`` is
read via ``ast`` so validation never pulls in CatBoost.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parents[1]

from configs import CONFIGS  # noqa: E402  (pure-python registry)

MODELS_ROOT = "data/models/gradient-boosting"
FEATURES_ROOT = "data/features/gradient-boosting"
SWEEPS_ROOT = "data/sweeps"
TUNING_ROOT = "data/tuning"

# step scripts allowed in the matrix (repo-relative, under src/gradient-boosting/)
CLI_PREFIX = "src/gradient-boosting/"
MODEL_DIR_FLAGS = ("--model-dir", "--out-dir")  # model-dir / out-dir spellings
CANONICAL_BASENAME_RE = re.compile(r"^iter\d+$")  # canonical dirs/tables: iterN, iterN.csv
DEFAULT_CPUSET = "5-9,15-19"  # performance-core set of the training host (catboost#3126)

SWEEP_COLUMNS = [
    "run_id", "sweep", "shard", "status", "started_utc", "finished_utc",
    "wall_seconds", "out_dir", "done_marker", "commands", "config_name",
    "hyperparameters", "best_iteration", "trees_trained", "test_mae",
    "test_rmse", "test_volume_weighted_mae", "test_overall_mae_ci95", "error",
]


# ------------------------------------------------------------- registries --
def load_runs() -> dict:
    """The append-only run matrix from ``gbmatrix_runs.py``."""
    import gbmatrix_runs

    return gbmatrix_runs.RUNS


def loss_choices() -> list:
    """``--loss`` choices = the keys of ``train.LOSS_SPECS``, read via ``ast``
    so importing this module never pulls in CatBoost."""
    tree = ast.parse((SCRIPT_DIR / "train.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LOSS_SPECS" for t in node.targets
        ) and isinstance(node.value, ast.Dict):
            return [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    raise SystemExit("LOSS_SPECS not found in train.py — registry moved?")


def _ast_const_keys(d: ast.Dict) -> list:
    return [k.value for k in d.keys if isinstance(k, ast.Constant)]


def _ast_assign_dict(path: Path, name: str):
    """The ``ast.Dict`` assigned to module-level ``name`` in ``path`` (or None)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
            and isinstance(node.value, ast.Dict)
        ):
            return node.value
    return None


def _registry_views():
    """(feature-set keys, variant-tags-for-key fn).

    Real registries via ``import features`` when pandas is available (on the
    primary-host venv); otherwise an ``ast`` fallback reading ``FEATURE_SETS`` /
    ``VARIANT_TRANSFORMS`` from source, so ``list`` / ``validate`` / ``dry-run``
    / ``emit-script`` work on any machine without heavy deps. In fallback mode
    the variant check is best-effort: an entry whose ``variants`` map is a
    comprehension (embedding-prior study) falls back to the ``VARIANT_TRANSFORMS`` keys.
    """
    try:
        import features  # pulls in pandas via the feature layers

        return (
            list(features.FEATURE_SETS),
            lambda k: list((features.FEATURE_SETS.get(k) or {}).get("variants") or []),
        )
    except ImportError:
        fs = _ast_assign_dict(SCRIPT_DIR / "features.py", "FEATURE_SETS") or ast.Dict(keys=[], values=[])
        keys = _ast_const_keys(fs)
        vt = _ast_assign_dict(SCRIPT_DIR / "gbknn.py", "VARIANT_TRANSFORMS") or ast.Dict(keys=[], values=[])
        vt_keys = _ast_const_keys(vt)

        def tags_for(key):
            for k, v in zip(fs.keys, fs.values):
                if isinstance(k, ast.Constant) and k.value == key and isinstance(v, ast.Dict):
                    for kk, vv in zip(v.keys, v.values):
                        if isinstance(kk, ast.Constant) and kk.value == "variants":
                            if isinstance(vv, ast.Dict):
                                return _ast_const_keys(vv)
                            return vt_keys  # comprehension (embedding-prior study) -> VARIANT_TRANSFORMS
                    return []
            return []

        return keys, tags_for


def parse_iteration(value: str):
    """Mirror of ``features.iteration_key``: int for numeric keys, str else."""
    return int(value) if value.lstrip("-").isdigit() else value


# -------------------------------------------------------------- validation --
def flag_value(argv: list, flag: str):
    """Value of ``--flag v`` / ``--flag=v`` in an argv list (None if absent)."""
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a[len(flag) + 1 :]
    return None


def _check_tagged_dir(value, root: str, problems: list, what: str):
    """A path under ``root`` must be tagged (``iter...-<tag>``), never canonical."""
    if value is None:
        problems.append(f"{what}: missing (guardrail: explicit tagged output dir required)")
        return
    p = value.rstrip("/")
    if not (p == root or p.startswith(root + "/")):
        problems.append(f"{what}: {value!r} is not under {root}/")
        return
    stem = Path(p).name
    if stem.endswith(".csv"):
        stem = stem[: -len(".csv")]
    if CANONICAL_BASENAME_RE.match(stem):
        problems.append(
            f"{what}: {value!r} is a canonical dir/table — batch runs must use a "
            "tagged name (canonical ladder artifacts are never written)"
        )


def validate_entry(name: str, entry: dict, runs: dict | None = None) -> list:
    """Structural validation of one matrix entry; returns a list of problems."""
    problems: list = []
    steps = entry.get("steps")
    if not isinstance(steps, list) or not steps:
        return [f"{name}: 'steps' must be a non-empty list of argv lists"]
    for si, step in enumerate(steps):
        if not isinstance(step, list) or not step or not all(isinstance(a, str) for a in step):
            problems.append(f"{name}: step {si} must be a list of strings")
            continue
        script = step[0]
        if not script.startswith(CLI_PREFIX) or not script.endswith(".py"):
            problems.append(f"{name}: step {si} script {script!r} must be a .py under {CLI_PREFIX}")
            continue
        cli = Path(script).name
        argv = step[1:]
        if cli == "train.py":
            cfg = flag_value(argv, "--config")
            if cfg is None:
                problems.append(f"{name}: train.py step {si} must pass --config explicitly")
            elif cfg not in CONFIGS:
                problems.append(f"{name}: unknown --config {cfg!r} (known: {sorted(CONFIGS)})")
            _check_tagged_dir(flag_value(argv, "--model-dir"), MODELS_ROOT, problems,
                              f"{name}: train.py step {si} --model-dir")
            loss = flag_value(argv, "--loss")
            if loss is not None and loss not in loss_choices():
                problems.append(f"{name}: unknown --loss {loss!r} (choices: {loss_choices()})")
            it = flag_value(argv, "--iteration")
            var = flag_value(argv, "--variant")
            if it is not None:
                key = parse_iteration(it)
                fs_keys, tags_for = _registry_views()
                if fs_keys and key not in fs_keys:
                    problems.append(f"{name}: unknown --iteration {it!r} (known: {fs_keys})")
                elif var is not None and key in fs_keys:
                    tags = tags_for(key)
                    if tags and var not in tags:
                        problems.append(
                            f"{name}: --variant {var!r} not registered for iteration "
                            f"{it!r} (variants: {sorted(tags)})"
                        )
        elif cli == "process.py":
            _check_tagged_dir(flag_value(argv, "--out"), FEATURES_ROOT, problems,
                              f"{name}: process.py step {si} --out")
            it = flag_value(argv, "--iteration")
            var = flag_value(argv, "--variant")
            if it is not None and var is not None and var != "all":
                key = parse_iteration(it)
                fs_keys, tags_for = _registry_views()
                if fs_keys and key in fs_keys:
                    tags = tags_for(key)
                    if tags and var not in tags:
                        problems.append(
                            f"{name}: --variant {var!r} not registered for iteration "
                            f"{it!r} (variants: {sorted(tags)})"
                        )
        elif cli == "rolling.py":
            _check_tagged_dir(flag_value(argv, "--out-dir"), MODELS_ROOT, problems,
                              f"{name}: rolling.py step {si} --out-dir")
        elif cli == "tune.py":
            study = flag_value(argv, "--study")
            if study is None or not (study == TUNING_ROOT or study.startswith(TUNING_ROOT + "/")):
                problems.append(f"{name}: tune.py step {si} --study must live under {TUNING_ROOT}/")
        # generic guardrail: any model/features output flag must be tagged
        for flag in (*MODEL_DIR_FLAGS, "--out"):
            v = flag_value(argv, flag)
            if v is None:
                continue
            if v.startswith(MODELS_ROOT + "/") or v == MODELS_ROOT:
                _check_tagged_dir(v, MODELS_ROOT, problems, f"{name}: step {si} {flag}")
            elif v.startswith(FEATURES_ROOT + "/") or v == FEATURES_ROOT:
                _check_tagged_dir(v, FEATURES_ROOT, problems, f"{name}: step {si} {flag}")
    return problems


def validate_all(runs: dict) -> list:
    problems = []
    for name in sorted(runs):
        problems.extend(validate_entry(name, runs[name]))
    return problems


# ----------------------------------------------------------------- sharding --
def select_names(runs: dict, only: str | None) -> list:
    names = sorted(runs)
    if only:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        unknown = wanted - set(names)
        if unknown:
            raise SystemExit(f"unknown run id(s): {sorted(unknown)}; known: {names}")
        names = sorted(wanted)
    return names


def assign_shards(names: list, units: int, runs: dict | None = None) -> dict:
    """Deterministic shard assignment.

    With per-entry ``est_minutes`` hints (``runs`` given and any hint set):
    greedy longest-first into the least-loaded shard (LPT) — balances wall
    clock when one entry dominates (e.g. a tune.py study at ~150 min vs
    ~5 min variant fits). Without hints: round-robin over sorted names.
    """
    names = sorted(names)
    if units < 1:
        raise SystemExit("--units must be >= 1")
    if runs is not None and any((runs.get(n) or {}).get("est_minutes") for n in names):
        loads = [0.0] * units
        out = {}
        for n in sorted(names, key=lambda n: (-((runs.get(n) or {}).get("est_minutes") or 0), n)):
            s = min(range(units), key=lambda i: (loads[i], i))
            out[n] = s
            loads[s] += (runs.get(n) or {}).get("est_minutes") or 0
        return out
    return {name: i % units for i, name in enumerate(names)}


def shard_loads(names: list, shards: dict, runs: dict) -> dict:
    """Estimated minutes per shard (0 when no hints are set)."""
    loads = {}
    for n in names:
        s = shards[n]
        loads[s] = loads.get(s, 0.0) + ((runs.get(n) or {}).get("est_minutes") or 0)
    return loads


# ------------------------------------------------------------ completion ----
def entry_out_dir(entry: dict) -> str | None:
    """The entry's output model dir: the first ``--out-dir`` (rolling/score
    write there), else the first ``--model-dir`` (train.py writes there)."""
    for step in entry.get("steps", []):
        for flag in ("--out-dir", *MODEL_DIR_FLAGS):
            v = flag_value(step, flag)
            if v is not None and (v.startswith(MODELS_ROOT + "/") or v == MODELS_ROOT):
                return v
    return None


def entry_done(entry: dict, repo_root: Path) -> bool:
    """done_marker file exists, else out_dir has run.json + predictions.csv."""
    marker = entry.get("done_marker")
    if marker:
        return (repo_root / marker).is_file()
    out = entry_out_dir(entry)
    if out is None:
        return False
    d = repo_root / out
    return (d / "run.json").is_file() and (d / "predictions.csv").is_file()


# -------------------------------------------------------------- sweep log ---
def shard_log_path(repo_root: Path, sweep: str, shard: int) -> Path:
    return repo_root / SWEEPS_ROOT / f"{sweep}.shard{shard}.csv"


def append_row(path: Path, row: dict) -> None:
    """Append one sweep-log row (header written on first use; flock for
    shared-filesystem shards)."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        w = csv.DictWriter(fh, fieldnames=SWEEP_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SWEEP_COLUMNS})
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read_run_json(out_dir: str | None, repo_root: Path) -> dict:
    if not out_dir:
        return {}
    p = repo_root / out_dir / "run.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _read_metrics(out_dir: str | None, repo_root: Path) -> dict:
    if not out_dir:
        return {}
    p = repo_root / out_dir / "metrics.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def build_row(run_id, sweep, shard, status, started, finished, wall, entry,
              out_dir, error, repo_root: Path) -> dict:
    run = _read_run_json(out_dir, repo_root)
    metrics = _read_metrics(out_dir, repo_root)
    test = metrics.get("test", {})
    overall = test.get("overall", {})
    boot = test.get("bootstrap", {})
    training = run.get("training", {})
    return {
        "run_id": run_id,
        "sweep": sweep,
        "shard": shard,
        "status": status,
        "started_utc": started,
        "finished_utc": finished,
        "wall_seconds": round(wall, 1),
        "out_dir": out_dir or "",
        "done_marker": entry.get("done_marker", ""),
        "commands": json.dumps(entry.get("steps", [])),
        "config_name": (run.get("config") or {}).get("name", ""),
        "hyperparameters": json.dumps(run.get("hyperparameters", {}), sort_keys=True),
        "best_iteration": training.get("best_iteration", ""),
        "trees_trained": training.get("trees_trained", ""),
        "test_mae": overall.get("mae", ""),
        "test_rmse": overall.get("rmse", ""),
        "test_volume_weighted_mae": test.get("volume_weighted_mae", ""),
        "test_overall_mae_ci95": json.dumps(boot.get("overall_mae_ci95", "")),
        "error": error,
    }


# ------------------------------------------------------------------ run -----
def run_entry(run_id: str, entry: dict, sweep: str, shard: int, cpuset: str | None,
              repo_root: Path) -> dict:
    """Execute one entry's steps sequentially; append one sweep-log row."""
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    out_dir = entry_out_dir(entry)
    prefix = ["taskset", "-c", cpuset] if cpuset else []
    error = ""
    status = "ok"
    for step in entry["steps"]:
        cmd = [*prefix, sys.executable, *step]
        print(f"[{run_id}] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        r = subprocess.run(cmd, cwd=repo_root)
        if r.returncode != 0:
            status = "failed"
            error = f"step {' '.join(step[:2])} exited {r.returncode}"
            break
    finished = datetime.now(timezone.utc).isoformat()
    wall = time.monotonic() - t0
    row = build_row(run_id, sweep, shard, status, started, finished, wall, entry,
                    out_dir, error, repo_root)
    append_row(shard_log_path(repo_root, sweep, shard), row)
    print(f"[{run_id}] {status} in {wall:.0f}s -> {row['out_dir'] or entry.get('done_marker', '')}",
          flush=True)
    return row


# ------------------------------------------------------------------ cmds ----
def cmd_list(args) -> None:
    runs = load_runs()
    problems = validate_all(runs)
    for name in select_names(runs, args.only):
        e = runs[name]
        out = entry_out_dir(e) or e.get("done_marker", "-")
        cfg = ""
        for step in e["steps"]:
            c = flag_value(step, "--config")
            if c:
                cfg = c
                break
        done = "done" if entry_done(e, REPO_ROOT) else "pending"
        print(f"{name:32s} {done:7s} config={cfg or '-':4s} out={out}")
        print(f"{'':32s} {e['description']}")
    if problems:
        print("\nvalidation problems:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)


def cmd_validate(args) -> None:
    runs = load_runs()
    problems = validate_all(runs)
    if problems:
        for p in problems:
            print("  -", p)
        raise SystemExit(f"{len(problems)} validation problem(s)")
    print(f"ok: {len(runs)} run entries valid")


def cmd_dry_run(args) -> None:
    runs = load_runs()
    problems = validate_all(runs)
    if problems:
        for p in problems:
            print("  -", p)
        raise SystemExit("invalid matrix — fix before dry-run")
    names = select_names(runs, args.only)
    shards = assign_shards(names, args.units, runs)
    loads = shard_loads(names, shards, runs)
    peer = args.peer_alias
    mode = "greedy LPT on est_minutes" if any(loads.values()) else "round-robin over sorted names"
    print(f"sweep {args.sweep!r}: {len(names)} run(s), {args.units} unit(s), sharding = {mode}")
    hdr = ("run_id", "unit", "shard", "state", "est_min", "config", "steps")
    print(f"{hdr[0]:28s} {hdr[1]:10s} {hdr[2]:5s} {hdr[3]:7s} {hdr[4]:7s} {hdr[5]:6s} {hdr[6]:5s} out_dir")
    for name in names:
        e = runs[name]
        s = shards[name]
        unit = "primary" if s == 0 else peer
        out = entry_out_dir(e) or e.get("done_marker", "-")
        cfg = next((c for step in e["steps"] if (c := flag_value(step, "--config"))), "-")
        state = "done" if entry_done(e, REPO_ROOT) else "pending"
        est = e.get("est_minutes", "")
        print(f"{name:28s} {unit:10s} {s}/{args.units} {state:7s} {str(est):7s} {cfg:6s} {len(e['steps']):5d} {out}")
    if any(loads.values()):
        per = ", ".join(f"shard {s} ({'primary' if s == 0 else peer}): ~{loads.get(s, 0):.0f} min"
                        for s in sorted(loads))
        print(f"\nestimated shard loads: {per}")
        print(f"estimated wall clock ~ {max(loads.values()):.0f} min "
              f"(= {max(loads.values()) / 60:.1f} h) on {args.units} unit(s)")
    print("\ncommands per entry (first step):")
    for name in names:
        print(f"  {name}: {' '.join(shlex.quote(a) for a in runs[name]['steps'][0])}")


def cmd_run(args) -> None:
    m = re.fullmatch(r"(\d+)/(\d+)", args.shard)
    if not m or int(m.group(1)) >= int(m.group(2)) or int(m.group(2)) < 1:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    shard, units = int(m.group(1)), int(m.group(2))
    runs = load_runs()
    problems = validate_all(runs)
    if problems:
        for p in problems:
            print("  -", p, file=sys.stderr)
        raise SystemExit("invalid matrix — refusing to run")
    names = select_names(runs, args.only)
    shards = assign_shards(names, units, runs)
    mine = [n for n in names if shards[n] == shard]
    print(f"sweep {args.sweep!r} shard {shard}/{units}: {len(mine)}/{len(names)} run(s) "
          f"on this unit (cpuset={args.cpuset or 'none'})", flush=True)
    failures = 0
    for name in mine:
        entry = runs[name]
        if entry_done(entry, REPO_ROOT) and not args.force:
            print(f"[{name}] already done — skipping (use --force to re-run)", flush=True)
            continue
        row = run_entry(name, entry, args.sweep, shard, args.cpuset, REPO_ROOT)
        if row["status"] != "ok":
            failures += 1
    if failures:
        raise SystemExit(f"{failures} run(s) failed — see {SWEEPS_ROOT}/{args.sweep}.shard{shard}.csv")
    print(f"shard {shard}/{units} complete; log: {SWEEPS_ROOT}/{args.sweep}.shard{shard}.csv")


def cmd_collect(args) -> None:
    sweeps_dir = REPO_ROOT / SWEEPS_ROOT
    shard_files = sorted(sweeps_dir.glob(f"{args.sweep}.shard*.csv"))
    if not shard_files:
        raise SystemExit(f"no shard logs for sweep {args.sweep!r} under {sweeps_dir}")
    merged: dict = {}
    for f in shard_files:
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                merged[row["run_id"]] = row  # last shard wins on duplicate run_id
    rows = [merged[k] for k in sorted(merged)]
    out_csv = sweeps_dir / f"{args.sweep}.csv"
    out_json = sweeps_dir / f"{args.sweep}.json"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SWEEP_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"collected {len(rows)} run(s) from {len(shard_files)} shard log(s):")
    print(f"  {out_csv}\n  {out_json}")
    for r in rows:
        print(f"  {r['run_id']:32s} {r['status']:7s} cfg={r['config_name'] or '-':4s} "
              f"mae={r['test_mae'] or '-':>8s} {r['out_dir'] or r['done_marker']}")


SCRIPT_TEMPLATE = """#!/usr/bin/env bash
# Emitted by src/gradient-boosting/gbmatrix.py -- sweep {sweep!r}.
# Run this on the primary training host: bash <this-script>
# Only the primary host is reachable directly; the peer host is reached FROM the
# primary over the direct link via its ssh alias (configured in the primary's
# ~/.ssh/config -- the address stays out of the repo, like the primary alias itself).
set -euo pipefail
REPO="${{GBMATRIX_REPO:-$HOME/repos/hipeac-mensa-ml}}"
PEER="${{GBMATRIX_PEER:-{peer_alias}}}"
PEER_REPO="${{GBMATRIX_PEER_REPO:-$REPO}}"
CPUSET="${{GBMATRIX_CPUSET:-{cpuset}}}"   # training host P-cores (catboost#3126 workaround)
SWEEP={sweep_q}
ONLY={only_q}
PY="$REPO/.venv/bin/python"
mkdir -p "$REPO/{sweeps_root}"
# If the peer does not share this filesystem, sync repo+data first, e.g.:
#   rsync -a --exclude .git "$REPO/" "$PEER:$PEER_REPO/"
{shard_lines}
{peer_pull_line}( cd "$REPO" && "$PY" src/gradient-boosting/gbmatrix.py collect --sweep "$SWEEP" )
echo "sweep '$SWEEP' complete: $REPO/{sweeps_root}/$SWEEP.csv (+ .json)"
"""

LOCAL_SHARD_LINE = (
    '( cd "$REPO" && "$PY" src/gradient-boosting/gbmatrix.py run --sweep "$SWEEP" '
    '{only_arg} --shard {i}/{n} --cpuset "$CPUSET" )'
)
PEER_SHARD_LINE = (
    'ssh "$PEER" "cd \'$PEER_REPO\' && .venv/bin/python src/gradient-boosting/gbmatrix.py '
    'run --sweep \'$SWEEP\' {only_arg} --shard {i}/{n} --cpuset \'$CPUSET\'"'
)


def cmd_emit_script(args) -> None:
    if args.units not in (1, 2):
        raise SystemExit("--units must be 1 or 2 (two connected training hosts; the peer is reached from the primary)")
    if args.units == 2 and not args.peer_alias:
        raise SystemExit(
            "--units 2 needs the peer's ssh alias: set GBMATRIX_PEER to the peer's ssh alias "
            "as configured on the primary host (or pass --peer-alias)"
        )
    runs = load_runs()
    problems = validate_all(runs)
    if problems:
        for p in problems:
            print("  -", p, file=sys.stderr)
        raise SystemExit("invalid matrix — refusing to emit")
    names = select_names(runs, args.only)
    shards = assign_shards(names, args.units, runs)
    loads = shard_loads(names, shards, runs)
    only_q = shlex.quote(args.only) if args.only else ""
    only_arg = f"--only {only_q}" if args.only else ""
    lines = ["# --- shard 0/{n}: this unit (primary), one fit at a time, CPU only ---".format(n=args.units)]
    local = LOCAL_SHARD_LINE.format(i=0, n=args.units, only_arg=only_arg)
    if args.units == 2:
        lines.append(local + " &")
        lines.append("# --- shard 1/2: the peer training host (job-level fan-out only, no distributed CatBoost) ---")
        lines.append(PEER_SHARD_LINE.format(i=1, n=args.units, only_arg=only_arg) + " &")
        lines.append("wait")
        # Pull the peer's shard log to a temp file and only swap it into place on
        # success. Redirecting the ssh straight onto the local shard path would
        # truncate the locally produced shard-1 results *before* ssh runs, so an
        # unreachable peer would silently destroy them (the `|| true` kept the
        # script alive but left a 0-byte file). Keep the non-fatal `|| true`
        # semantics, but make the failure visible on stderr.
        peer_pull = (
            "# pull the peer's shard log (no-op on a shared filesystem), then merge all shards\n"
            "# pull to a temp file first; only replace the local shard on success so a\n"
            "# missing peer cannot truncate the locally produced shard log\n"
            'peer_tmp="$REPO/{sweeps_root}/$SWEEP.shard1.csv.peer.tmp"\n'
            'if ssh "$PEER" "cat \'$PEER_REPO/{sweeps_root}/$SWEEP.shard1.csv\'" '
            '> "$peer_tmp" 2>/dev/null; then\n'
            '    mv "$peer_tmp" "$REPO/{sweeps_root}/$SWEEP.shard1.csv"\n'
            "else\n"
            '    rm -f "$peer_tmp"\n'
            '    echo "warning: could not pull peer shard1 log from $PEER; '
            'local $SWEEP.shard1.csv left untouched" >&2\n'
            "fi\n"
        ).format(sweeps_root=SWEEPS_ROOT)
    else:
        lines.append(local)
        peer_pull = "# single unit: no peer shard to pull\n"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = out_dir / f"run-{args.sweep}.sh"
    script.write_text(
        SCRIPT_TEMPLATE.format(
            sweep=args.sweep,
            sweep_q=shlex.quote(args.sweep),
            only_q=only_q,
            peer_alias=args.peer_alias,
            cpuset=args.cpuset,
            sweeps_root=SWEEPS_ROOT,
            shard_lines="\n".join(lines) + "\n",
            peer_pull_line=peer_pull,
        ),
        encoding="utf-8",
    )
    script.chmod(0o755)
    print(f"emitted {script}")
    print(f"  {len(names)} run(s), units={args.units}, peer alias={args.peer_alias!r}, "
          f"cpuset={args.cpuset}")
    if any(loads.values()):
        print("  estimated shard loads: " + ", ".join(
            f"shard {s}: ~{loads.get(s, 0):.0f} min" for s in sorted(loads))
            + f"  -> wall ~ {max(loads.values()):.0f} min ({max(loads.values()) / 60:.1f} h)")
    print("  owner runs it on the primary training host:  bash %s" % script)


# ------------------------------------------------------------------ main ----
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list matrix entries + validation status")
    p.add_argument("--only", default=None, help="comma-separated run ids")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("validate", help="validate the whole matrix (registries + guardrails)")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("dry-run", help="print the job list with per-unit shard assignment")
    p.add_argument("--sweep", default="default")
    p.add_argument("--only", default=None)
    p.add_argument("--units", type=int, default=2)
    p.add_argument("--peer-alias", default=os.environ.get("GBMATRIX_PEER", ""))
    p.set_defaults(func=cmd_dry_run)

    p = sub.add_parser("run", help="execute this unit's shard (used by the emitted script)")
    p.add_argument("--sweep", default="default")
    p.add_argument("--shard", required=True, help="i/n, e.g. 0/2")
    p.add_argument("--only", default=None)
    p.add_argument("--cpuset", default=DEFAULT_CPUSET,
                   help=f"taskset cpuset prefix per job (default: {DEFAULT_CPUSET}, the training host P-cores)")
    p.add_argument("--force", action="store_true", help="re-run even if already done")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("collect", help="merge all shard logs into <sweep>.csv/.json")
    p.add_argument("--sweep", default="default")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("emit-script", help="write the primary-host entry-point script (owner runs it on the primary)")
    p.add_argument("--sweep", default="default")
    p.add_argument("--out", required=True, help="output directory for run-<sweep>.sh")
    p.add_argument("--only", default=None)
    p.add_argument("--units", type=int, default=2, help="1 or 2 (default 2: both training hosts)")
    p.add_argument("--peer-alias", default=os.environ.get("GBMATRIX_PEER", ""),
                   help="ssh alias of the peer training host as configured on the primary "
                        "(default: $GBMATRIX_PEER; required for --units 2)")
    p.add_argument("--cpuset", default=DEFAULT_CPUSET)
    p.set_defaults(func=cmd_emit_script)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
