#!/usr/bin/env python3
"""Tests for gbmatrix (the variant-matrix runner).

Pytest-compatible (plain ``test_*`` functions with asserts) and also runnable
without pytest from the repo root::

    python3 src/gradient-boosting/test_gbmatrix.py

Stdlib-only by design: ``features`` (which pulls in pandas) is replaced by a
synthetic module in ``sys.modules`` before validation runs, and
``train.LOSS_SPECS`` is read via ``ast`` by gbmatrix itself. Covered:

- import hygiene: importing gbmatrix pulls in neither pandas nor catboost;
- LOSS_SPECS extraction from train.py source via ast;
- entry validation: explicit --config required, registered config/loss/
  iteration/variant, tagged (non-canonical) output dirs, process --out,
  rolling --out-dir, tune --study location;
- shard assignment (deterministic round-robin, full coverage);
- completion detection (done_marker vs run.json + predictions.csv);
- run_entry end-to-end against a fake train.py step (sweep-log row contents);
- failure handling (failed step stops the entry, row records the error);
- collect: shard merge with last-wins dedupe, csv + json outputs;
- emit-script: peer fan-out lines, shard args, no absolute peer address;
- dry-run: job table with per-unit assignment.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import gbmatrix  # noqa: E402


def _install_fake_features():
    """Synthetic ``features`` module so validation needs no pandas."""
    fake = types.ModuleType("features")
    fake.FEATURE_SETS = {
        1: {"columns": [], "categorical": []},
        2: {"columns": [], "categorical": []},
        10: {
            "columns": [],
            "categorical": [],
            "variants": {"e1": {}, "e2": {}, "full": {}},
        },
        11: {
            "columns": [],
            "categorical": [],
            "variants": {"f1": {}, "f2u": {}, "f2g": {}, "f3": {}, "f23": {}},
        },
        12: {
            "columns": [],
            "categorical": [],
            "variants": {"w": {}, "hc": {}, "hx": {}, "whc": {}, "full": {}},
        },
        "4-v2": {"columns": [], "categorical": []},
    }
    fake.iteration_key = gbmatrix.parse_iteration
    fake.get_feature_set = lambda k: fake.FEATURE_SETS[k]
    sys.modules["features"] = fake
    return fake


_FAKE = _install_fake_features()


def _entry(steps, **kw):
    e = {"description": "test entry", "steps": steps}
    e.update(kw)
    return e


def _train_step(**overrides):
    flags = {
        "iteration": "2",
        "config": "v2",
        "model-dir": "data/models/gradient-boosting/iter2-v2-test",
    }
    flags.update(overrides)
    argv = ["src/gradient-boosting/train.py"]
    for k, v in flags.items():
        argv += [f"--{k}", str(v)]
    return argv


# ------------------------------------------------------------- import hygiene
def test_import_pulls_no_pandas_or_catboost():
    assert "pandas" not in sys.modules
    assert "catboost" not in sys.modules
    assert "numpy" not in sys.modules


def test_loss_choices_read_from_train_source_via_ast():
    losses = gbmatrix.loss_choices()
    assert {"rmse", "mae", "q50", "tweedie", "poisson", "multiquantile", "huber"} <= set(losses)


def test_parse_iteration():
    assert gbmatrix.parse_iteration("11") == 11
    assert gbmatrix.parse_iteration("4-v2") == "4-v2"


# ------------------------------------------------------------------ validation
def test_validate_ok_entry():
    assert gbmatrix.validate_entry("t", _entry([_train_step()])) == []


def test_validate_requires_explicit_config():
    step = _train_step()
    i = step.index("--config")
    del step[i : i + 2]
    problems = gbmatrix.validate_entry("t", _entry([step]))
    assert any("--config" in p for p in problems)


def test_validate_rejects_unknown_config():
    problems = gbmatrix.validate_entry("t", _entry([_train_step(config="v9")]))
    assert any("unknown --config" in p for p in problems)


def test_validate_rejects_canonical_model_dir():
    problems = gbmatrix.validate_entry(
        "t", _entry([_train_step(**{"model-dir": "data/models/gradient-boosting/iter2"})])
    )
    assert any("canonical" in p for p in problems)


def test_validate_rejects_model_dir_outside_models_root():
    problems = gbmatrix.validate_entry(
        "t", _entry([_train_step(**{"model-dir": "data/models/other/iter2-x"})])
    )
    assert any("not under" in p for p in problems)


def test_validate_rejects_unknown_loss_iteration_variant():
    p1 = gbmatrix.validate_entry("t", _entry([_train_step(loss="banana")]))
    assert any("unknown --loss" in p for p in p1)
    p2 = gbmatrix.validate_entry("t", _entry([_train_step(iteration="99")]))
    assert any("unknown --iteration" in p for p in p2)
    p3 = gbmatrix.validate_entry("t", _entry([_train_step(iteration="11", variant="f9")]))
    assert any("--variant" in p for p in p3)
    assert gbmatrix.validate_entry("t", _entry([_train_step(iteration="11", variant="f3")])) == []


def test_validate_process_and_rolling_and_tune():
    proc_canonical = ["src/gradient-boosting/process.py", "--iteration", "11",
                      "--out", "data/features/gradient-boosting/iter11.csv"]
    assert any("canonical" in p for p in gbmatrix.validate_entry("t", _entry([proc_canonical])))
    proc_ok = ["src/gradient-boosting/process.py", "--iteration", "11", "--variant", "f3",
               "--out", "data/features/gradient-boosting/iter11-f3.csv"]
    assert gbmatrix.validate_entry("t", _entry([proc_ok])) == []
    roll = ["src/gradient-boosting/rolling.py", "--iteration", "2",
            "--out-dir", "data/models/gradient-boosting/iter2-rolling-monthly"]
    assert gbmatrix.validate_entry("t", _entry([roll])) == []
    roll_canon = ["src/gradient-boosting/rolling.py", "--iteration", "2",
                  "--out-dir", "data/models/gradient-boosting/iter2"]
    assert any("canonical" in p for p in gbmatrix.validate_entry("t", _entry([roll_canon])))
    tune_bad = ["src/gradient-boosting/tune.py", "--study", "data/elsewhere/x.sqlite"]
    assert any("--study" in p for p in gbmatrix.validate_entry("t", _entry([tune_bad])))
    tune_ok = ["src/gradient-boosting/tune.py", "--loss", "mae", "--trials", "80",
               "--study", "data/tuning/mae-v3.sqlite"]
    assert gbmatrix.validate_entry("t", _entry([tune_ok], done_marker="data/tuning/mae-v3.sqlite")) == []


def test_validate_rejects_unknown_script():
    step = ["src/other/thing.py", "--config", "v2"]
    assert any("must be a .py under" in p for p in gbmatrix.validate_entry("t", _entry([step])))


def test_shipped_registry_is_valid():
    runs = gbmatrix.load_runs()
    problems = gbmatrix.validate_all(runs)
    assert problems == [], f"shipped gbmatrix_runs.RUNS invalid: {problems}"
    # the linked items' entries are present
    for rid in ("i001-mae-study", "i003-refit-v2-trainval", "i003-rolling-v2-monthly",
                "i007-f3-v2", "i007-f3-v2-seed1", "i007-f23-v2", "i008-quantiles-v2"):
        assert rid in runs, rid


# -------------------------------------------------------------------- sharding
def test_assign_shards_deterministic_full_coverage():
    names = [f"r{i}" for i in range(7)]
    a1 = gbmatrix.assign_shards(names, 2)
    a2 = gbmatrix.assign_shards(names, 2)
    assert a1 == a2
    assert set(a1.values()) == {0, 1}
    assert sorted(n for n, s in a1.items() if s == 0) == ["r0", "r2", "r4", "r6"]
    a3 = gbmatrix.assign_shards(names, 3)
    assert set(a3.values()) == {0, 1, 2}
    assert len(a3) == 7


def test_assign_shards_lpt_balances_dominant_entry():
    runs = {"study": {"est_minutes": 150}, "a": {"est_minutes": 10},
            "b": {"est_minutes": 10}, "c": {"est_minutes": 5}}
    names = sorted(runs)
    a1 = gbmatrix.assign_shards(names, 2, runs)
    a2 = gbmatrix.assign_shards(names, 2, runs)
    assert a1 == a2  # deterministic
    assert a1["study"] == 0  # heaviest first, alone on shard 0
    loads = gbmatrix.shard_loads(names, a1, runs)
    assert loads[0] == 150 and loads[1] == 25
    assert max(loads.values()) == 150  # wall = max load, not sum/2
    # without hints -> round-robin (backwards compatible)
    assert gbmatrix.assign_shards(names, 2, {n: {} for n in names}) == gbmatrix.assign_shards(names, 2)


def test_select_names_only_filter():
    runs = {"a": {}, "b": {}, "c": {}}
    assert gbmatrix.select_names(runs, "a,c") == ["a", "c"]
    try:
        gbmatrix.select_names(runs, "zzz")
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown --only id must SystemExit")


# ------------------------------------------------------------------ completion
def test_entry_done_detection():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        e = _entry([_train_step()])
        assert not gbmatrix.entry_done(e, root)
        out = root / e["steps"][0][-1]
        out.mkdir(parents=True)
        (out / "run.json").write_text("{}")
        assert not gbmatrix.entry_done(e, root)  # predictions.csv still missing
        (out / "predictions.csv").write_text("x\n")
        assert gbmatrix.entry_done(e, root)
        e2 = _entry([], done_marker="data/tuning/x.sqlite")
        assert not gbmatrix.entry_done(e2, root)
        (root / "data/tuning").mkdir(parents=True)
        (root / "data/tuning/x.sqlite").write_text("")
        assert gbmatrix.entry_done(e2, root)


# --------------------------------------------------------------- run + log ---
FAKE_TRAIN = """\
import json, sys
from pathlib import Path
argv = sys.argv[1:]
md = argv[argv.index("--model-dir") + 1]
d = Path(md)
d.mkdir(parents=True, exist_ok=True)
(d / "run.json").write_text(json.dumps({
    "hyperparameters": {"loss_function": "RMSE", "random_seed": 42},
    "config": {"name": "v2", "params": {"depth": 7}},
    "training": {"best_iteration": 100, "trees_trained": 101},
}))
(d / "predictions.csv").write_text("date,location,component\\n")
(d / "metrics.json").write_text(json.dumps({"test": {
    "overall": {"mae": 14.5, "rmse": 30.1},
    "volume_weighted_mae": 45.0,
    "bootstrap": {"overall_mae_ci95": [13.9, 14.5, 15.1]},
}}))
"""

FAKE_FAIL = "import sys\nsys.exit(3)\n"


def _make_repo(td, scripts):
    root = Path(td)
    for name, content in scripts.items():
        p = root / "src/gradient-boosting" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return root


def test_run_entry_logs_sweep_row():
    with tempfile.TemporaryDirectory() as td:
        root = _make_repo(td, {"train.py": FAKE_TRAIN})
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = root
        try:
            entry = _entry([_train_step()])
            row = gbmatrix.run_entry("t1", entry, "sw", 0, None, root)
        finally:
            gbmatrix.REPO_ROOT = old_root
        assert row["status"] == "ok"
        assert row["config_name"] == "v2"
        assert json.loads(row["hyperparameters"])["random_seed"] == 42
        assert row["best_iteration"] == 100 and row["trees_trained"] == 101
        assert row["test_mae"] == 14.5 and row["test_rmse"] == 30.1
        assert row["test_volume_weighted_mae"] == 45.0
        assert json.loads(row["test_overall_mae_ci95"]) == [13.9, 14.5, 15.1]
        log = root / "data/sweeps/sw.shard0.csv"
        assert log.is_file()
        import csv as csvmod
        rows = list(csvmod.DictReader(log.open()))
        assert len(rows) == 1 and rows[0]["run_id"] == "t1" and rows[0]["status"] == "ok"


def test_run_entry_failure_stops_and_is_logged():
    with tempfile.TemporaryDirectory() as td:
        root = _make_repo(td, {"train.py": FAKE_FAIL, "report.py": FAKE_TRAIN})
        entry = _entry([_train_step(),
                        ["src/gradient-boosting/report.py", "--model-dir",
                         "data/models/gradient-boosting/iter2-v2-test"]])
        row = gbmatrix.run_entry("t2", entry, "sw", 1, "5-9,15-19", root)
        assert row["status"] == "failed"
        assert "exited 3" in row["error"]
        # the second step never ran: no run.json was produced
        assert not (root / "data/models/gradient-boosting/iter2-v2-test/run.json").exists()


# -------------------------------------------------------------------- collect
def test_collect_merges_shards_last_wins():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = root
        try:
            import csv as csvmod
            sweeps = root / "data/sweeps"
            sweeps.mkdir(parents=True)
            for shard, rows in ((0, [("a", "ok")]), (1, [("b", "ok"), ("a", "failed")])):
                p = sweeps / f"sw.shard{shard}.csv"
                with p.open("w", newline="") as fh:
                    w = csvmod.DictWriter(fh, fieldnames=gbmatrix.SWEEP_COLUMNS)
                    w.writeheader()
                    for run_id, status in rows:
                        w.writerow({"run_id": run_id, "sweep": "sw", "shard": shard, "status": status})
            args = types.SimpleNamespace(sweep="sw")
            with contextlib.redirect_stdout(io.StringIO()):
                gbmatrix.cmd_collect(args)
            merged = list(csvmod.DictReader((sweeps / "sw.csv").open()))
            assert [r["run_id"] for r in merged] == ["a", "b"]
            assert next(r for r in merged if r["run_id"] == "a")["status"] == "failed"
            data = json.loads((sweeps / "sw.json").read_text())
            assert len(data) == 2
        finally:
            gbmatrix.REPO_ROOT = old_root


# --------------------------------------------------------------- emit-script --
def test_emit_script_two_units():
    with tempfile.TemporaryDirectory() as td:
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = Path(td)
        try:
            args = types.SimpleNamespace(sweep="main", out=td, only=None, units=2,
                                         peer_alias="peer-host", cpuset="5-9,15-19")
            with contextlib.redirect_stdout(io.StringIO()):
                gbmatrix.cmd_emit_script(args)
            script = (Path(td) / "run-main.sh").read_text()
        finally:
            gbmatrix.REPO_ROOT = old_root
    assert 'ssh "$PEER"' in script
    assert "--shard 0/2" in script and "--shard 1/2" in script
    assert "peer-host" in script  # alias only — no absolute address
    assert "5-9,15-19" in script
    assert "collect --sweep" in script
    assert "GBMATRIX_PEER" in script
    # no hard-coded IP/hostname of the peer
    import re as _re
    assert not _re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", script)


def test_emit_script_peer_pull_does_not_truncate_local_shard():
    """Regression: the peer pull must not clobber the local shard-1 log.

    The emitted `ssh ... > local.shard1.csv` truncated the local shard before
    ssh ran, so an unreachable peer (no `peer-host`) destroyed the locally produced
    shard-1 results. The redirect must go to a temp path and the local file may
    only be replaced by a conditional `mv`.
    """
    with tempfile.TemporaryDirectory() as td:
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = Path(td)
        try:
            args = types.SimpleNamespace(sweep="main", out=td, only=None, units=2,
                                         peer_alias="peer-host", cpuset="5-9,15-19")
            with contextlib.redirect_stdout(io.StringIO()):
                gbmatrix.cmd_emit_script(args)
            script = (Path(td) / "run-main.sh").read_text()
        finally:
            gbmatrix.REPO_ROOT = old_root
    # the ssh pull redirects to a temp file, never straight onto the local shard
    assert '> "$peer_tmp" 2>/dev/null' in script
    assert '"$REPO/data/sweeps/$SWEEP.shard1.csv.peer.tmp"' in script
    assert '> "$REPO/data/sweeps/$SWEEP.shard1.csv"' not in script
    # the local shard is replaced only inside the success branch
    assert 'if ssh "$PEER"' in script
    assert 'mv "$peer_tmp" "$REPO/data/sweeps/$SWEEP.shard1.csv"' in script
    if_pos = script.index('if ssh "$PEER"')
    mv_pos = script.index('mv "$peer_tmp"')
    assert if_pos < mv_pos
    # failure is non-fatal but visible
    assert "left untouched" in script
    assert ">&2" in script


def test_emit_script_two_units_requires_peer_alias():
    with tempfile.TemporaryDirectory() as td:
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = Path(td)
        try:
            args = types.SimpleNamespace(sweep="main", out=td, only=None, units=2,
                                         peer_alias="", cpuset="5-9,15-19")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    gbmatrix.cmd_emit_script(args)
            except SystemExit as exc:
                assert "GBMATRIX_PEER" in str(exc)
            else:
                raise AssertionError("units=2 without a peer alias must be rejected")
        finally:
            gbmatrix.REPO_ROOT = old_root


def test_emit_script_single_unit_and_rejects_three():
    with tempfile.TemporaryDirectory() as td:
        old_root = gbmatrix.REPO_ROOT
        gbmatrix.REPO_ROOT = Path(td)
        try:
            args = types.SimpleNamespace(sweep="s", out=td, only=None, units=1,
                                         peer_alias="peer-host", cpuset="5-9,15-19")
            with contextlib.redirect_stdout(io.StringIO()):
                gbmatrix.cmd_emit_script(args)
            script = (Path(td) / "run-s.sh").read_text()
            assert "--shard 0/1" in script and 'ssh "$PEER"' not in script
            bad = types.SimpleNamespace(sweep="s", out=td, only=None, units=3,
                                        peer_alias="peer-host", cpuset="5-9,15-19")
            try:
                gbmatrix.cmd_emit_script(bad)
            except SystemExit:
                pass
            else:
                raise AssertionError("units=3 must be rejected")
        finally:
            gbmatrix.REPO_ROOT = old_root


# -------------------------------------------------------------------- dry-run
def test_dry_run_prints_job_table():
    runs = {
        "b-run": _entry([_train_step(**{"model-dir": "data/models/gradient-boosting/iter2-v2-b"})]),
        "a-run": _entry([_train_step(**{"model-dir": "data/models/gradient-boosting/iter2-v2-a"})]),
    }
    old = gbmatrix.load_runs
    gbmatrix.load_runs = lambda: runs
    try:
        args = types.SimpleNamespace(sweep="main", only=None, units=2, peer_alias="peer-host")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gbmatrix.cmd_dry_run(args)
        out = buf.getvalue()
    finally:
        gbmatrix.load_runs = old
    assert "a-run" in out and "b-run" in out
    assert "primary" in out and "peer-host" in out  # shard 0 on primary, shard 1 on the peer
    assert "round-robin" in out  # no est_minutes hints in this fixture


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
