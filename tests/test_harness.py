# coding=utf-8
# Copyright 2023-present the International Business Machines.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Tests of the experiment harness: the run registry and its naming scheme,
# the CLI, the record schema, the per-instance evidence, and the analysis
# (certified-only reference, scored runs, inner / outer rates, guarantee
# checks, solved counts). The smoke test runs part of the grid end to end on
# a tiny instance.

import argparse
import json
import math
import os
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

import analyze_results as ar  # noqa: E402
import run_algorithm as ra  # noqa: E402
import run_experiment as rx  # noqa: E402
import runs as R  # noqa: E402

_ALARM = os.path.join(_ROOT, "examples", "alarm.lcn")

from pyomo.environ import SolverFactory  # noqa: E402

_needs_scip = pytest.mark.skipif(
    not SolverFactory("scip").available(exception_flag=False),
    reason="SCIP solver not available")


def _parse(argv):
    p = argparse.ArgumentParser()
    ra.add_algorithm_arguments(p)
    return p.parse_args(argv)


# ----------------------------------------------------------------------
# Registry and names
# ----------------------------------------------------------------------

def test_the_grid_runs():
    assert R.RUNS == ["exact_scip", "exact_ipopt", "ariel", "cjt_scip",
                      "cjt_ipopt", "cve", "cve_eps_0.1", "ivbp", "cdve",
                      "l2u", "cnmc"]
    assert R.ALGORITHMS == ["exact", "ariel", "cjt", "cve", "ivbp", "cdve",
                            "l2u", "cnmc", "consistency"]
    assert ra.ALGORITHMS == R.ALGORITHMS


@pytest.mark.parametrize("name", R.RUNS + ["cve_eps_0.01", "cve_eps_0.5",
                                           "cdve_r0", "cdve_it10_r2",
                                           "ariel_it20", "ivbp_it50"])
def test_names_round_trip(name):
    algo, params = R.parse_run(name)
    assert R.run_name(algo, params) == name


@pytest.mark.parametrize("bad", [
    "exact", "cjt", "cjt_l", "cjt_g", "exact_g", "exact_l",   # solver implicit
    "approxlp", "ibp", "ccte", "ijgp", "cve_cm", "cve_cp", "cve_d4",
    "cve_e0.1", "cve_eps", "cve_eps_0", "cve_eps0.1",          # eps naming
    "cdve_r8", "ariel_it10", "ivbp_r2"])                       # non-canonical
def test_removed_and_non_canonical_names_are_rejected(bad):
    with pytest.raises(ValueError):
        R.parse_run(bad)


def test_cve_eps_naming():
    assert R.run_name("cve", {"epsilon": 0.1}) == "cve_eps_0.1"
    assert R.run_name("cve", {"epsilon": 0.001}) == "cve_eps_0.001"
    assert R.run_name("cve", {"epsilon": 0.0}) == "cve"      # eps 0 = exact
    assert R.parse_run("cve_eps_0.1") == ("cve", {"epsilon": 0.1})


def test_solver_is_required_for_exact_and_cjt():
    for algo in ("exact", "cjt"):
        with pytest.raises(ValueError):
            R.run_name(algo, {})
        assert R.run_name(algo, {"solver": "ipopt"}) == f"{algo}_ipopt"
        with pytest.raises(ValueError):
            ra.run_single(_ALARM, algo, verbosity=0)


def test_guarantees_and_labels():
    g = {n: R.guarantee(n) for n in R.RUNS}
    assert g == {"exact_scip": "certified", "exact_ipopt": "none",
                 "ariel": "none", "cjt_scip": "certified", "cjt_ipopt": "none",
                 "cve": "exact_se", "cve_eps_0.1": "inner_eps",
                 "ivbp": "exact_poly", "cdve": "inner",
                 "l2u": "none", "cnmc": "inner"}
    assert R.label("cjt_scip") == "CJT (SCIP)"
    assert R.label("ivbp") == "IVBP" and R.label("cdve") == "CDVE"
    assert "0.1" in R.label("cve_eps_0.1")
    assert sorted(R.RUNS, key=R.order_key) == R.RUNS


def test_per_solve_budget_names():
    assert R.run_name("cjt", {"solver": "scip", "per_solve": 1800}) == \
        "cjt_scip_ps1800"
    assert R.parse_run("exact_ipopt_ps60.5") == \
        ("exact", {"solver": "ipopt", "per_solve": 60.5, "feastol": None,
                   "lmc": "full"})
    assert R.parse_run("cjt_scip") == ("cjt", {"solver": "scip",
                                               "per_solve": None,
                                               "feastol": None,
                                               "cut": False})
    assert R.guarantee("cjt_scip_ps1800") == "certified"
    assert "1800 s/solve" in R.label("cjt_scip_ps1800")
    assert R.parse_run("vacuous") == ("vacuous", {})
    with pytest.raises(ValueError):
        R.parse_run("cjt_scip_ps0")


# ----------------------------------------------------------------------
# CLI and records
# ----------------------------------------------------------------------

def test_cli_flags_map_to_kwargs():
    kw = ra.kwargs_from_args(_parse([
        "--solver", "ipopt", "--epsilon", "0.1", "--cn-solver", "scip",
        "--n-iters", "7", "--n-restarts", "2", "--no-cache"]))
    assert kw["solver"] == "ipopt" and kw["epsilon"] == 0.1
    assert kw["cn_solver"] == "scip"
    assert kw["n_iters"] == 7 and kw["n_restarts"] == 2
    assert kw["cache"] is False
    assert ra.kwargs_from_args(_parse([])) == {}      # no hidden solver


def test_record_identity_fields():
    r = ra.run_single(_ALARM, "cdve", verbosity=0, n_restarts=0)
    assert r["status"] == "ok"
    assert r["run"] == "cdve_r0" and r["algorithm"] == "cdve"
    assert r["params"] == {"n_iters": 50, "n_restarts": 0}
    assert r["guarantee"] == "inner"
    assert "cdve_sweeps" in r and "variant" not in r


def test_timeout_record_carries_identity():
    r = ra.run_single(_ALARM, "cve", verbosity=0, time_limit=0.01,
                      epsilon=0.1)
    assert r["status"] in ("timeout", "ok", "error")
    assert r["run"] == "cve_eps_0.1" and r["params"] == {"epsilon": 0.1}


def test_deadline_clamps_every_solve():
    # The time limit is per instance: each solve gets the time left.
    import time as _t
    from lcn.inference.utils import global_solvers as gs
    gs.set_deadline(_t.time() + 10)
    try:
        assert gs.clamp_time(3600) <= 10 and not gs.deadline_passed()
        gs.set_deadline(_t.time() - 1)
        assert gs.clamp_time(3600) == 0.0 and gs.deadline_passed()
    finally:
        gs.set_deadline(None)
    assert gs.clamp_time(3600) == 3600


def test_timeout_rule_requires_every_marginal_certified():
    kw = {"solver": "scip"}
    cert = {"status": "ok", "cjt_certified": True}
    part = {"status": "ok", "cjt_certified": False}
    assert ra._apply_timeout_rule(dict(cert), "cjt", kw)["status"] == "ok"
    r = ra._apply_timeout_rule(dict(part), "cjt", kw)
    assert r["status"] == "timeout" and r["timeout_reason"] == "uncertified"
    # local solver: no certificate is expected
    assert ra._apply_timeout_rule(dict(part), "cjt",
                                  {"solver": "ipopt"})["status"] == "ok"
    ex = {"status": "ok", "exact_status": {
        "a": {"min": "confirmed", "max": "unconfirmed"}}}
    assert ra._apply_timeout_rule(dict(ex), "exact", kw)["status"] == "timeout"
    ex["exact_status"]["a"]["max"] = "confirmed"
    assert ra._apply_timeout_rule(dict(ex), "exact", kw)["status"] == "ok"
    # other engines are untouched
    assert ra._apply_timeout_rule(dict(part), "cve", kw)["status"] == "ok"


@_needs_scip
def test_cjt_run_respects_the_instance_deadline():
    r = ra.run_single(_ALARM, "cjt", solver="scip", verbosity=0,
                      time_limit=30)
    assert r["status"] in ("ok", "timeout"), r.get("error")
    assert r["total_time"] < 30 and r["engine_budget"] <= 0.95 * 30
    if r["status"] == "timeout":
        assert r["marginals"] and r["timeout_reason"] in ("deadline",
                                                          "uncertified")


def test_per_instance_evidence_is_deterministic():
    e1 = rx.sample_evidence(_ALARM, 2, seed=0)
    assert e1 == rx.sample_evidence(_ALARM, 2, seed=0)
    assert len(e1) == 2 and set(e1.values()) <= {0, 1}
    assert rx.sample_evidence(_ALARM, 0) == {}
    assert any(rx.sample_evidence(_ALARM, 2, seed=s) != e1 for s in range(1, 6))


# ----------------------------------------------------------------------
# Analysis on synthetic records
# ----------------------------------------------------------------------

def _rec(run, marg, **extra):
    r = {"run": run, "algorithm": R.parse_run(run)[0], "status": "ok",
         "instance": "i.lcn", "benchmark": "b", "evidence_atoms": 0,
         "evidence": {}, "graph_type": "tree_fr",
         "num_vars": len(set(marg) | set(extra.get("evidence") or {})),
         "build_time": 0.0, "run_time": 0.0, "total_time": 0.0,
         "marginals": {a: {"lower": [1 - hi, lo], "upper": [1 - lo, hi]}
                       for a, (lo, hi) in marg.items()}}
    r.update(extra)
    return r


def _row(rows, run):
    return [r for r in rows if r["run"] == run][0]


def test_reference_uses_certified_endpoints_only():
    cjt = _rec("cjt_scip", {"x": (0.2, 0.9), "y": (0.1, 0.5)}, cjt_solves=[
        {"atom": "x", "sense": "min", "certified": True},
        {"atom": "x", "sense": "max", "certified": False},
        {"atom": "y", "sense": "min", "certified": True},
        {"atom": "y", "sense": "max", "certified": True}],
        cjt_atom_structural={"x": True, "y": True})
    ivbp = _rec("ivbp", {"x": (0.1, 0.3), "y": (0.1, 0.6)})
    rows, _ = ar.analyze([cjt, ivbp], verbose=False)
    r = _row(rows, "ivbp")
    assert r["mae_lb"] == pytest.approx(0.05)    # x 0.1, y 0
    assert r["mae_ub"] == pytest.approx(0.1)     # y only (x upper uncertified)


def test_reference_requires_structural_exactness():
    """A certified CJT endpoint whose route is not structurally exact (H1-H4,
    e.g. a relaxed H3) is only an outer bound and is not a reference."""
    solves = [{"atom": a, "sense": s, "certified": True}
              for a in ("x", "y") for s in ("min", "max")]
    cjt = _rec("cjt_scip", {"x": (0.2, 0.9), "y": (0.1, 0.5)},
               cjt_solves=solves, cjt_atom_structural={"x": True, "y": False})
    assert ar.certified_endpoints(cjt) == {"x": (True, True),
                                           "y": (False, False)}
    legacy = _rec("cjt_scip", {"x": (0.2, 0.9)}, cjt_solves=solves[:2],
                  cjt_structurally_exact=True)
    assert ar.certified_endpoints(legacy) == {"x": (True, True)}


def test_exact_scip_certification_is_read():
    ex = _rec("exact_scip", {"x": (0.2, 0.9)},
              exact_status={"x": {"min": "confirmed", "max": "unsolved"}})
    assert ar.certified_endpoints(ex) == {"x": (True, False)}


def test_ipopt_runs_and_the_other_certified_engine_are_scored():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6)})
    recs = [ref, _rec("cjt_ipopt", {"x": (0.25, 0.6)}),
            _rec("exact_scip", {"x": (0.2, 0.6)}),
            _rec("exact_ipopt", {"x": (0.2, 0.5)})]
    rows, _ = ar.analyze(recs, verbose=False)
    assert {r["run"] for r in rows} == {"cjt_ipopt", "exact_scip",
                                        "exact_ipopt"}
    assert _row(rows, "exact_scip")["mae_lb"] == 0.0


def test_inner_outer_rates_and_guarantee_violations():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6), "y": (0.1, 0.4)})
    cdve = _rec("cdve", {"x": (0.25, 0.5), "y": (0.05, 0.4)})   # y not inner
    ivbp_loopy = _rec("ivbp", {"x": (0.1, 0.7), "y": (0.1, 0.4)},
                      ivbp_exact=False)
    rows, viol = ar.analyze([ref, cdve, ivbp_loopy], verbose=False)
    c = _row(rows, "cdve")
    assert c["inner"] == pytest.approx(0.5) and c["viol"] == 1
    assert _row(rows, "ivbp")["outer"] == 1.0
    assert _row(rows, "ivbp")["viol"] == 0       # loopy: no guarantee
    assert [v[3:6] for v in viol] == [("cdve", "y", "lower")]


def test_exact_poly_and_cve_eps_checks():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6)})
    ivbp = _rec("ivbp", {"x": (0.2, 0.65)}, ivbp_exact=True)
    cve = _rec("cve", {"x": (0.2, 0.6)})
    ok = _rec("cve_eps_0.1", {"x": (0.21, 0.56)})
    rows, _ = ar.analyze([ref, ivbp, cve, ok], verbose=False)
    assert _row(rows, "ivbp")["viol"] == 1
    assert _row(rows, "cve_eps_0.1")["viol"] == 0
    bad = _rec("cve_eps_0.1", {"x": (0.3, 0.6)})       # 0.3 > 1.1 * 0.2
    rows, _ = ar.analyze([ref, cve, bad], verbose=False)
    assert _row(rows, "cve_eps_0.1")["viol"] == 1


def test_evidence_atoms_are_not_scored_and_solved_counts():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6), "e": (1.0, 1.0)},
               evidence={"e": 1}, evidence_atoms=1)
    cve = _rec("cve", {"x": (0.2, 0.6), "e": (0.0, 1.0)},
               evidence={"e": 1}, evidence_atoms=1)
    tout = dict(_rec("cdve", {}, evidence_atoms=1, evidence={"e": 1},
                     num_vars=2), status="timeout")
    rows, _ = ar.analyze([ref, cve, tout], verbose=False)
    r = _row(rows, "cve")
    assert r["n_atoms"] == 1 and r["evidence"] == "ev1" and r["viol"] == 0
    rows_all = ar.analyze([ref, cve, tout, dict(
        _rec("cdve", {"x": (0.2, 0.6)}, evidence_atoms=1,
             evidence={"e": 1}))], verbose=False)[0]
    # the timeout record counts in 'solved', the ok one is scored
    c = _row(rows_all, "cdve")
    assert c["timeout"] == 1 and c["ok"] == 1


def test_group_by_fields():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6)})
    cve = _rec("cve", {"x": (0.2, 0.6)})
    rows, _ = ar.analyze([ref, cve], group_by=["evidence", "type"],
                         verbose=False)
    assert set(rows[0]) >= {"evidence", "type", "run"}
    with pytest.raises(ValueError):
        ar.analyze([ref, cve], group_by=["nonsense"], verbose=False)


def test_records_without_run_field_are_skipped(tmp_path):
    (tmp_path / "old.jsonl").write_text(json.dumps(
        {"algorithm": "approxlp", "status": "ok"}) + "\n")
    recs, skipped = ar.load_records(str(tmp_path))
    assert recs == [] and skipped == 1


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------

def test_smoke_grid_end_to_end(tmp_path):
    bench = tmp_path / "bench"
    bench.mkdir()
    src = os.path.join(_ROOT, "benchmarks", "tree_small_fr", "tree_fr_n5_1.lcn")
    (bench / "tree_fr_n5_1.lcn").write_text(open(src).read())
    out = tmp_path / "results"
    exp = os.path.join(_ROOT, "experiments")
    runs = ["ariel", "cjt_scip", "cve", "cve_eps_0.1", "ivbp", "cdve"]
    for k in (0, 1):
        subprocess.run(
            [sys.executable, os.path.join(exp, "run_experiment.py"),
             "--input-dir", str(bench), "--output-dir", str(out),
             "--runs", *runs, "--evidence-atoms", str(k),
             "--time-limit", "120", "--verbosity", "0"],
            # pytest leaves fd 0 unusable; the time-limit worker spawned by
            # multiprocessing would inherit it and fail to start.
            check=True, capture_output=True, cwd=_ROOT,
            stdin=subprocess.DEVNULL)
    files = sorted(p.relative_to(out).as_posix()
                   for p in out.rglob("*.jsonl"))
    assert files == sorted(f"bench/ev{k}/{r}.jsonl"
                           for k in (0, 1) for r in runs)
    rec = json.loads((out / "bench/ev1/cve_eps_0.1.jsonl").read_text())
    assert rec["run"] == "cve_eps_0.1" and rec["evidence_atoms"] == 1
    assert len(rec["evidence"]) == 1 and rec["status"] == "ok", rec["error"]
    records, _ = ar.load_records(str(out))
    rows, viol = ar.analyze(records, verbose=False)
    assert {(r["evidence"], r["run"]) for r in rows} == {
        (k, r) for k in ("ev0", "ev1") for r in runs if r != "cjt_scip"}
    # a family-realizable tree: every declared guarantee holds
    assert not [v for v in viol if R.guarantee(v[3]) != "none"]
    csv_path = tmp_path / "a.csv"
    ar.write_csv(rows, str(csv_path))
    subprocess.run(
        [sys.executable, os.path.join(exp, "plot_results.py"), "--csv",
         str(csv_path), "--output", str(tmp_path / "p"), "--by-evidence"],
        check=True, capture_output=True, cwd=_ROOT, stdin=subprocess.DEVNULL)
    assert (tmp_path / "p_mae.pdf").exists()


# ----------------------------------------------------------------------
# Review Phase 2 additions: vacuous baseline, widths, CDVE containment,
# re-solve merge, dual-bound check
# ----------------------------------------------------------------------

def test_vacuous_baseline_and_reference_width_columns():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6), "y": (0.0, 1.0)})
    rows, _ = ar.analyze([ref, _rec("cve", {"x": (0.2, 0.6),
                                            "y": (0.0, 1.0)})],
                         verbose=False, vacuous=True)
    vac = _row(rows, "vacuous")
    assert vac["mae_lb"] == pytest.approx(0.1)     # (0.2 + 0) / 2
    assert vac["mae_ub"] == pytest.approx(0.2)     # (0.4 + 0) / 2
    cve = _row(rows, "cve")
    assert cve["ref_w_med"] == pytest.approx(0.7)  # median of 0.4 and 1.0
    assert cve["ref_w_ge08"] == pytest.approx(0.5)
    assert cve["nmae"] == 0.0
    rows, _ = ar.analyze([ref], verbose=False)     # opt-in only
    assert all(r["run"] != "vacuous" for r in rows)


def test_exact_engine_must_contain_cdve():
    ref = _rec("cjt_scip", {"x": (0.2, 0.6)})
    recs = [ref, _rec("cve", {"x": (0.3, 0.6)}),       # misses CDVE's 0.25
            _rec("cdve", {"x": (0.25, 0.55)})]
    _, viol = ar.analyze(recs, verbose=False)
    assert any(v[3] == "cve" and v[5] == "lower-vs-cdve" for v in viol)


def test_merge_resolved_overlays_certified_endpoints():
    ref = _rec("cjt_scip", {"x": (0.1, 0.9)}, cjt_structurally_exact=True,
               cjt_solves=[{"atom": "x", "sense": "min", "certified": True},
                           {"atom": "x", "sense": "max", "certified": False}])
    new = _rec("cjt_scip_ps1800", {"x": (0.1, 0.7)}, cjt_solves=[
        {"atom": "x", "sense": "max", "certified": True, "value": 0.7}])
    assert ar.merge_resolved([ref, new], "cjt_scip", "cjt_scip_ps1800") == 1
    assert ar.certified_endpoints(ref)["x"] == (True, True)
    assert ref["marginals"]["x"]["upper"][1] == 0.7


def test_check_duals_on_realizable_sets():
    ref = _rec("cjt_scip", {"x": (0.2, 0.7), "y": (0.3, 0.5)},
               benchmark="tree_small_fr", cjt_structurally_exact=True,
               cjt_solves=[{"atom": "x", "sense": "min", "certified": True},
                           {"atom": "x", "sense": "max", "certified": False},
                           {"atom": "y", "sense": "min", "certified": True},
                           {"atom": "y", "sense": "max", "certified": False}])
    cve = _rec("cve", {"x": (0.2, 0.6), "y": (0.3, 0.55)},
               benchmark="tree_small_fr")
    d = ar.check_duals([ref, cve])
    assert d["certified"] == 2 and d["uncertified"] == 2
    # y's upper dual bound 0.5 lies INSIDE CVE's exact 0.55: wrong side
    assert [b[5] for b in d["bad"]] == ["dual-wrong-side"]


def test_sidecar_evidence_and_query_parsing(tmp_path):
    import importlib.util
    import json as _json
    import run_experiment as rx
    lcn = tmp_path / "inst.lcn"
    lcn.write_text("s: 0.1 <= P(A) <= 0.2\n")
    assert rx.sidecar_evidence(str(lcn)) == {}
    (tmp_path / "inst.evidence.json").write_text(
        _json.dumps({"evidence": {"A": 1, "B": 0}}))
    assert rx.sidecar_evidence(str(lcn)) == {"A": 1, "B": 0}
    spec = importlib.util.spec_from_file_location(
        "cg_benchmarks", os.path.join(_ROOT, "tools", "cg_benchmarks.py"))
    cg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cg)
    meta = {"queries": [
        {"target": "X and Y", "evidence": "A"},           # compound target
        {"target": "D", "evidence": "R and not S"}]}
    ev, q = cg.query_evidence(meta)
    assert ev == {"R": 1, "S": 0} and q["target"] == "D"
    assert cg.query_evidence({"queries": []}) == (None, None)


# ----------------------------------------------------------------------
# Revision additions: Couenne, variants, consistency, evidence levels
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "exact_couenne", "cjt_couenne", "cjt_scip_cut", "cjt_couenne_cut",
    "cjt_scip_cut_ps1800", "exact_scip_ord", "exact_scip_ord_ps1800",
    "cjt_scip_ft1e-09", "cjt_scip_ft1e-09_ps1800", "exact_scip_ft1e-09",
    "consistency_scip", "consistency_couenne", "cve_eps_1", "ariel_it50"])
def test_variant_names_round_trip(name):
    algo, params = R.parse_run(name)
    assert R.run_name(algo, params) == name


@pytest.mark.parametrize("bad", [
    "cjt_ipopt_cut", "exact_scip_cut", "cjt_scip_ord", "exact_couenne_ft1e-09",
    "consistency_ipopt", "cjt_scip_ft1e-9", "cjt_scip_ps1800_cut"])
def test_invalid_variants_are_rejected(bad):
    with pytest.raises(ValueError):
        R.parse_run(bad)


def test_variant_guarantees_labels_and_flags():
    assert R.guarantee("cjt_couenne") == "certified"
    assert R.guarantee("exact_couenne") == "certified"
    assert R.guarantee("consistency_scip") == "none"
    assert R.label("cjt_scip_cut_ps1800") == \
        "CJT (SCIP, CVE cut, 1800 s/solve)"
    assert R.label("exact_scip_ord") == "Exact (SCIP, ordered rows)"
    assert R.style("cjt_scip_cut")["marker"] == R.style("cjt_scip")["marker"]
    kw = ra.kwargs_from_args(_parse(["--solver", "scip", "--cve-cut",
                                     "--feastol", "1e-9"]))
    assert R.run_name("cjt", kw) == "cjt_scip_cut_ft1e-09"
    kw = ra.kwargs_from_args(_parse(["--solver", "couenne", "--lmc",
                                     "ordered"]))
    assert R.run_name("exact", kw) == "exact_couenne_ord"


def test_evidence_count_and_aligned_evidence():
    assert rx.evidence_count(100, 0, 0.1) == 10
    assert rx.evidence_count(5, 0, 0.1) == 1
    assert rx.evidence_count(30, 3) == 3
    star = os.path.join(_ROOT, "examples", "cn_strong_evidence_star.lcn")
    e = rx.aligned_evidence(star, 10)
    assert len(e) == 10 and set(e.values()) == {1}
    assert e == rx.aligned_evidence(star, 10)
    assert "A" not in e                       # the root is never a child


def test_evidence_levels_key_the_instances():
    a = _rec("cve", {"x": (0.1, 0.2)}, evidence_atoms=10,
             evidence_level="eva10")
    b = _rec("cve", {"x": (0.1, 0.2)}, evidence_atoms=10,
             evidence_level="ev10")
    c = _rec("cve", {"x": (0.1, 0.2)}, evidence_atoms=3)
    assert ar._instance_key(a) != ar._instance_key(b)
    assert ar.evidence_level(c) == "ev3"
    assert ar.evidence_level(_rec("cve", {}, evidence_atoms=-1)) == "evq"


def test_merge_resolved_overlays_per_atom_exact_records():
    ref = _rec("exact_scip", {"x": (0.0, 1.0), "y": (0.2, 0.3)},
               exact_status={"x": {"min": "unconfirmed", "max": "confirmed"},
                             "y": {"min": "confirmed", "max": "confirmed"}})
    new = _rec("exact_scip_ps1800", {"x": (0.15, 0.9)},
               exact_status={"x": {"min": "confirmed", "max": "confirmed"}})
    n = ar.merge_resolved([ref, new], "exact_scip", "exact_scip_ps1800")
    assert n == 1
    assert ref["exact_status"]["x"]["min"] == "confirmed"
    assert ref["marginals"]["x"]["lower"][1] == pytest.approx(0.15)
    assert ref["marginals"]["x"]["upper"][1] == pytest.approx(1.0)


def test_applied_cut_certificates_can_be_distrusted():
    rec = _rec("cjt_scip_cut", {"x": (0.2, 0.4)}, cjt_structurally_exact=True,
               cjt_solves=[{"atom": "x", "sense": "min", "certified": True,
                            "cut_applied": True, "cut_binding": False},
                           {"atom": "x", "sense": "max", "certified": True,
                            "cut_applied": False}])
    assert ar.certified_endpoints(rec)["x"] == (True, True)
    ar.TRUST_CUTS = False
    try:
        assert ar.certified_endpoints(rec)["x"] == (False, True)
    finally:
        ar.TRUST_CUTS = True


def test_inconsistent_answers_are_flagged():
    cons = {("b", "i.lcn"): "inconsistent"}
    recs = [_rec("cve", {"x": (0.2, 0.4)}), _rec("cjt_scip", {"x": (0.0, 1.0)})]
    assert ar.inconsistent_answers(recs, cons) == {"cve": 1}


# ----------------------------------------------------------------------
# Per-instance time limit: reference endpoints from timeout records,
# coverage, brackets, --common
# ----------------------------------------------------------------------

def _timeout_ref():
    # x: min certified 0.2; max uncertified, incumbent 0.7, dual 0.9
    return _rec("cjt_scip", {"x": (0.2, 0.9)}, status="timeout",
                timeout_reason="deadline", cjt_atom_structural={"x": True},
                cjt_solves=[
                    {"atom": "x", "sense": "min", "certified": True,
                     "value": 0.2, "primal": 0.2, "dual": 0.2},
                    {"atom": "x", "sense": "max", "certified": False,
                     "value": 0.9, "primal": 0.7, "dual": 0.9}])


def test_timeout_reference_contributes_certified_endpoints():
    cdve = _rec("cdve", {"x": (0.25, 0.8)})
    rows, viol = ar.analyze([_timeout_ref(), cdve], verbose=False)
    r = _row(rows, "cdve")
    assert r["n_instances"] == 1 and r["mae_lb"] == pytest.approx(0.05)
    assert math.isnan(r["mae_ub"])            # the max is not certified
    assert r["ref_cov"] == pytest.approx(0.5) and r["ref_full"] == 0.0
    # bracketed max: true max in [0.7, 0.9]; |0.8 - t| in [0, 0.1]
    assert r["n_bracketed"] == 1
    assert r["mae_all_lo"] == pytest.approx(0.025)   # (0.05 + 0) / 2
    assert r["mae_all_hi"] == pytest.approx(0.075)   # (0.05 + 0.1) / 2
    assert not viol


def test_bracket_violation_of_an_inner_method():
    # an inner method above the dual bound of the max is certainly wrong
    cdve = _rec("cdve", {"x": (0.25, 0.95)})
    rows, viol = ar.analyze([_timeout_ref(), cdve], verbose=False)
    assert _row(rows, "cdve")["viol"] == 1
    assert viol[0][5] == "upper-bracket" and viol[0][7] == pytest.approx(0.9)


def test_bracket_drops_incumbent_off_exact_routes():
    ref = _timeout_ref()
    ref["cjt_atom_structural"] = {"x": False}
    assert ar.reference_bracket(ref, "x", "max") == (0.0, 0.9)
    assert ar.reference_bracket(_timeout_ref(), "x", "max") == (0.7, 0.9)
    assert ar.reference_bracket(_timeout_ref(), "x", "min") == (0.2, 0.2)


def test_common_restricts_to_instances_solved_by_all():
    ref2 = dict(_timeout_ref(), instance="j.lcn")
    cve = _rec("cve", {"x": (0.1, 0.95)})
    cdve1 = _rec("cdve", {"x": (0.25, 0.8)})
    cdve2 = dict(_rec("cdve", {"x": (0.25, 0.8)}), instance="j.lcn")
    recs = [_timeout_ref(), ref2, cve, cdve1, cdve2]
    assert _row(ar.analyze(recs, verbose=False)[0], "cdve")["n_instances"] == 2
    rows, _ = ar.analyze(recs, verbose=False, common=True)
    assert _row(rows, "cdve")["n_instances"] == 1
    assert _row(rows, "cve")["n_instances"] == 1


def test_out_of_range_output_is_an_error():
    rec = _rec("cdve", {"x": (-56.3, 57.3)})
    ar._normalize_status(rec)
    assert rec["status"] == "error" and rec["output_issues"]
    assert rec["marginals"]  # retain the raw values for forensic inspection
    assert ar._interval(rec, "x") is None
    ok = _rec("cdve", {"x": (0.2, 0.6)})
    ar._normalize_status(ok)
    assert ok["status"] == "ok"
