"""Regression checks for review-driven populations and paired intervals."""
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "docs/research-chain-lcn/icml2027")]
import make_review_artifacts as review
import make_class_artifacts as mc

spec = importlib.util.spec_from_file_location("artifact_fixtures", ROOT / "tests/test_icml_artifact_analysis.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
record = fixtures.record
ar = mc.ar


@pytest.mark.parametrize("k,group", [(7, "k78"), (10, "k910")])
def test_width_is_read_from_model_name_not_directory_group(k, group):
    assert review.model_dimensions(f"benchmarks/ktree_sweep_{group}_fr_ar/ktree_fr_k{k}_ar_n50_1.lcn") == (k, 50)


def test_current_tables_accept_heterogeneous_algorithm_records(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(review, "HERE", tmp_path)
    monkeypatch.setattr(review, "OUT", tmp_path)
    monkeypatch.setattr(review, "CSV", tmp_path)
    raw = tmp_path / "data/current_checks"
    raw.mkdir(parents=True)
    records = [dict(kind="inference", mode="cve", instance="model.lcn", evidence_level="ev0",
                    status="timeout", cve_alpha=1),
               dict(kind="inference", mode="ivbp", instance="model.lcn", evidence_level="ev0",
                    status="error", ivbp_iterations=4)]
    for i, r in enumerate(records):
        (raw / f"{i}.json").write_text(json.dumps(r))
    review.current_tables()
    assert "cve" in (tmp_path / "current_inference.csv").read_text()
    assert "ivbp" in (tmp_path / "current_inference.csv").read_text()
    assert "0/1" in (tmp_path / "current-inference.tex").read_text()


def test_reference_task_requires_all_requested_certified_audit_surviving_endpoints():
    ref = record()
    assert review.full_reference(ref)
    ref["reference_audit_excluded"] = {"a:min": "unresolved"}
    assert not review.full_reference(ref)
    ref["reference_audit_excluded"] = {}
    ref["cjt_solves"].pop()
    assert not review.full_reference(ref)
    assert not review.full_reference(record(status="timeout"))
    assert not review.full_reference(None)


def test_reference_task_requires_structural_route_and_complete_output():
    ref = record()
    ref["cjt_atom_structural"]["a"] = False
    assert not review.full_reference(ref)
    ref = record()
    ref["requested_atoms"] = ["a", "b", "c"]
    assert not review.full_reference(ref)


def test_paired_width_support_requires_both_reference_ends_for_every_method():
    ref = record(level="ev1", evidence={"e": 1})
    cve = record("cve", level="ev1", evidence={"e": 1}, bounds={"a": (.1, .8), "b": (.2, .9)})
    cdve = record("cdve", level="ev1", evidence={"e": 1})
    key = ar._instance_key(ref)
    runs = ["cve", "cdve"]
    values = review.interval_support([ref, cve, cdve], [key], runs)
    assert len(values) == 2
    assert values[0][3]["cve"][1] - values[0][3]["cve"][0] == pytest.approx(.7)
    ref["reference_audit_excluded"] = {"a:min": "unresolved"}
    values = review.interval_support([ref, cve, cdve], [key], runs)
    assert [v[1] for v in values] == ["b"]
    cdve["status"] = "timeout"
    assert review.interval_support([ref, cve, cdve], [key], runs) == []
    assert review.interval_support([ref, cve], [key], runs) == []


def test_matched_realistic_population_keeps_failures_but_excludes_unattempted(monkeypatch):
    keys = [("real", "ev0", p) for p in ("a", "b", "c")]
    monkeypatch.setattr(mc, "F_REALISTIC", ["real"])
    monkeypatch.setattr(mc, "main_class_keys", lambda *args: keys)
    solved = {(k, run): "ok" for k in keys[:2] for run in mc.CACTUS_RUNS}
    solved[(keys[1], "exact_scip")] = "timeout"
    solved[(keys[2], mc.REF)] = "ok"
    assert mc.matched_realistic_keys({}, solved) == keys[:2]
