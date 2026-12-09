"""Regression tests for valid outputs and unbiased ICML analysis populations."""
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import analyze_results as ar

spec = importlib.util.spec_from_file_location(
    "icml_class_artifacts", ROOT / "docs/research-chain-lcn/icml2027/make_class_artifacts.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def record(run="cjt_scip", *, instance="missing_fixture.lcn", status="ok",
           bounds=None, evidence=None, level="ev0", n=2):
    bounds = {"a": (.2, .6), "b": (.3, .7)} if bounds is None else bounds
    rec = dict(run=run, instance=instance, benchmark="tree_small_fr_ar",
               status=status, evidence=evidence or {}, evidence_level=level,
               num_vars=n, total_time=1., marginals={
                   a: {"lower": [1-hi, lo], "upper": [1-lo, hi]}
                   for a, (lo, hi) in bounds.items()})
    if run == "cjt_scip":
        rec["cjt_atom_structural"] = {a: True for a in bounds}
        rec["cjt_solves"] = [dict(atom=a, sense=s, certified=True)
                             for a in bounds for s in ("min", "max")]
    return rec


def test_paper_diagnostics_use_only_displayed_classes(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "CSV", str(tmp_path))
    monkeypatch.setattr(mc, "NUMBERS", [])
    ref = record(instance="paper_model.lcn")
    method = record("cve", instance="paper_model.lcn",
                    bounds={"a": (.3, .5), "b": (.4, .6)})
    method["cn_factorizing"] = True
    ref["cjt_structurally_exact"] = True
    excluded = record(instance="extra_model.lcn")
    excluded["benchmark"] = "cg_random"
    excluded["reference_audit_excluded"] = {"a:min": "unresolved"}
    wide = record(instance="dense_wide_model.lcn")
    wide["benchmark"] = "tree_small_fr_ar_e3"
    records = [ref, method, excluded, wide]
    meta = {ar._instance_key(r): mc.classify(r) for r in records}
    before = list(mc.mk.NUMBERS)
    mc.paper_scope_numbers(records, meta)
    numbers = dict(mc.NUMBERS)
    assert numbers["papercjtrunsevzero"] == "1"
    assert numbers["papercjtrunsev"] == "0"
    assert numbers["papercvefacn"] == "4"
    assert numbers["papercvefacmiss"] == "4"
    assert numbers["paperreferenceauditexcluded"] == "0"
    assert mc.mk.NUMBERS == before
    audit = (tmp_path / "paper_scope_audit.csv").read_text()
    assert "paper_model.lcn" in audit
    assert "extra_model.lcn" not in audit
    assert "dense_wide_model.lcn" not in audit


def test_reversed_and_nonfinite_outputs_are_failures_but_raw_values_survive():
    rec = record("cnmc", bounds={"a": (1, 0), "b": (.2, .8)})
    ar._normalize_status(rec)
    assert rec["status"] == "error"
    assert rec["original_status"] == "ok"
    assert rec["marginals"]["a"]["lower"][1] == 1
    assert ar._interval(rec, "a") is None
    assert not ar.valid_interval({"lower": [0, float("nan")], "upper": [1, 1]})


def test_missing_requested_atoms_do_not_count_as_solved(tmp_path):
    path = tmp_path / "model.lcn"
    path.write_text("s0: 0.2 <= P(a and b) <= 0.7 ; True\n")
    rec = record("cve", instance=str(path), bounds={"a": (.2, .6)})
    ar._normalize_status(rec)
    assert rec["status"] == "error"
    assert any("missing atoms: b" in issue for issue in rec["output_issues"])


def test_explicit_target_subset_does_not_require_unrequested_atoms():
    rec = record("cve", bounds={"a": (.2, .6)}, n=100)
    rec["requested_atoms"] = ["a"]
    assert ar.requested_endpoint_count(rec) == 2
    assert not ar.output_validation_errors(rec)


def test_relaxed_conditional_program_does_not_supply_a_reference_bracket():
    ref = record(bounds={"a": (.5, .5)}, evidence={"e": 1})
    ref["cjt_atom_structural"] = {"a": False}
    ref["cjt_solves"] = [dict(atom="a", sense="min", certified=False,
                               primal=.5, dual=.5, value=.5)]
    assert ar.reference_bracket(ref, "a", "min") is None


def test_missing_reference_stays_in_population_and_coverage():
    good = record(instance="first.lcn")
    failed = record(instance="second.lcn", status="error", bounds={})
    methods = [record("cve", instance=path) for path in ("first.lcn", "second.lcn")]
    E, meta, solved = mc.collect([good, failed, *methods])
    assert len(meta) == 2
    assert mc.coverage({ar._instance_key(good): good}, list(meta)) == .5
    stat = mc.cell_stats(E, solved, list(meta), "cve")
    assert stat["runs"] == stat["solved"] == 2
    assert stat["n_scored_lb"] == 2
    audit, _, _ = mc.analysis_audits(E, meta, solved, [good, failed, *methods], ["cve"])
    assert audit[0]["population_tasks"] == 2
    assert audit[0]["missing_reference_tasks"] == 1
    assert audit[0]["expected_endpoints"] == 8


def test_analyzer_reports_unsolved_and_missing_reference_cases():
    recs = [record(instance="first.lcn"), record("cve", instance="first.lcn"),
            record(instance="second.lcn", status="error", bounds={}),
            record("cve", instance="second.lcn", status="timeout", bounds={})]
    rows, _ = ar.analyze(recs, verbose=False)
    row = next(r for r in rows if r["run"] == "cve")
    assert row["ok"] == row["timeout"] == 1
    assert row["population_instances"] == 2
    assert row["population_endpoints"] == 8
    assert row["ref_cov"] == .5


def test_manifest_only_task_survives_collection():
    task = record(instance="planned.lcn", status="not_run", bounds={})
    E, meta, solved = mc.collect([], planned_records=[task])
    assert len(meta) == 1
    assert mc.coverage({}, list(meta)) == 0
    assert (ar._instance_key(task), "cve") not in solved


def test_evidence_assignments_and_nr_variants_share_base_clusters(tmp_path):
    base = "s0: 0.2 <= P(a) <= 0.7 ; True\ns1: 0.1 <= P(b | a) <= 0.8 ; True\n"
    p1, p2 = tmp_path / "nr1.lcn", tmp_path / "nr2.lcn"
    p1.write_text(base + "nr0: 0.3 <= P(b) <= 0.6 ; False\n")
    p2.write_text(base + "nr0: 0.3 <= P(b) <= 0.6 ; False\nnr1: 0.1 <= P(a or b) <= 0.9\n")
    keys = [("nr_tree", "ev0", str(p1)), ("nr_tree", "ev1", str(p1)),
            ("nr_tree", "ev3", str(p2))]
    E = {(k, "cve"): {"lb": [i], "ub": []} for i, k in enumerate(keys)}
    assert mc._cluster_errors(E, keys, "cve", ("lb",)) == [[0, 1, 2]]


def test_identity_keeps_structure_even_when_probability_bounds_match(tmp_path):
    paths = [tmp_path / f"model{i}.lcn" for i in range(3)]
    paths[0].write_text("s0: 0.1 <= P(a and b) <= 0.9 ; True\n")
    paths[1].write_text("s0: 0.1 <= P(x and y) <= 0.9 ; True\n")
    paths[2].write_text("s0: 0.1 <= P(x or y) <= 0.9 ; True\n")
    assert mc.fingerprint(str(paths[0])) == mc.fingerprint(str(paths[1]))
    assert mc.fingerprint(str(paths[0])) != mc.fingerprint(str(paths[2]))


def test_bootstrap_returns_actual_asymmetric_percentiles():
    groups = [[0.], [0.], [0.], [0.], [1.]]
    mean, limits, _ = mc._boot(groups)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 5, size=(mc.N_BOOT, 5))
    expected = np.percentile(np.array([0., 0., 0., 0., 1.])[idx].mean(axis=1), [2.5, 97.5])
    assert limits == pytest.approx(expected)
    assert mean != pytest.approx(sum(limits) / 2)
    assert f"[{limits[0]:.3f},{limits[1]:.3f}]" in mc.fmt(mean, limits)


def test_common_support_uses_identical_atom_endpoints():
    ref = record()
    ref["cjt_solves"][-1]["certified"] = False
    recs = [ref, record("cve"), record("ariel", bounds={"a": (.1, .8), "b": (.3, .7)})]
    E, meta, solved = mc.collect(recs)
    _, common, _ = mc.analysis_audits(E, meta, solved, recs, ["cve", "ariel"])
    upper = [r for r in common if r["side"] == "ub"]
    assert all(r["matched_endpoints"] == 1 for r in upper)
    assert next(r for r in upper if r["run"] == "ariel")["mae"] == pytest.approx(.2)
    population, common, _ = mc.analysis_audits(E, meta, solved, recs)
    assert {"cve_eps_0.1", "exact_scip", "exact_ipopt", "cjt_scip"} <= {
        row["run"] for row in population}
    assert "cve_eps_0.1" in {row["run"] for row in common}


def test_audit_exclusions_remove_reference_and_bracket():
    ref = record()
    ref["reference_audit_excluded"] = {"a:min": "forensic discrepancy"}
    assert ar.certified_endpoints(ref)["a"] == (False, True)
    assert ar._cert(ref, "a") == (False, True)
    assert ar.reference_bracket(ref, "a", "min") is None


def test_missing_solve_direction_is_not_inferred_certified():
    ref = record(bounds={"a": (.2, .6)}, n=1)
    ref["cjt_solves"] = ref["cjt_solves"][:1]
    assert ar.certified_endpoints(ref)["a"] == (True, False)


def test_excluded_baselines_are_absent_from_report_lists():
    for runs in (mc.ALL_RUNS, mc.F_MAE_RUNS, mc.BN_RUNS, mc.COMPILED, mc.MAIN_RUNS):
        assert not {"l2u", "cnmc"} & set(runs)
    assert "ariel" in mc.F_MAE_RUNS
    assert "exact_scip" in mc.ENGINES["ev0"]


def cut_record(run="cjt_scip_cut", **kwargs):
    """An explicit request with the historical selected-attempt schema."""
    kwargs.setdefault("level", "ev1")
    kwargs.setdefault("evidence", {"e": 1})
    rec = record("cjt_scip", **kwargs)
    rec.update(run=run, algorithm="cjt", requested_atoms=["a", "b"],
               params={"solver": "scip", "cut": run == "cjt_scip_cut"},
               scheduler="deepening", cjt_schedule={"passes": 2, "slices": [1, 4]})
    for solve in rec["cjt_solves"]:
        solve.update(value=.5, primal=.5, dual=.5, termination="optimal",
                     attempts=2, seconds=.2)
    return rec


def test_cut_pairing_keeps_failures_and_distinguishes_missing_assignments_and_requests():
    recs = [cut_record("cjt_scip", instance="paired.lcn", status="timeout"),
            cut_record(instance="paired.lcn"),
            cut_record(instance="cut_only.lcn"),
            cut_record("cjt_scip", instance="different_evidence.lcn", evidence={"e": 0}),
            cut_record(instance="different_evidence.lcn", evidence={"e": 1}),
            cut_record("cjt_scip", instance="different_request.lcn"),
            cut_record(instance="different_request.lcn", bounds={"a": (.2, .6)}, n=1),
            cut_record("cjt_scip", instance="partial.lcn"),
            cut_record(instance="partial.lcn", bounds={"a": (.2, .6)})]
    recs[6]["requested_atoms"] = ["a"]
    _, meta, _ = mc.collect(recs)
    row, = mc.paired_cut_comparison(recs, meta)
    assert row["matched_n"] == 2
    assert row["uncut_paired_complete"] == row["cut_paired_complete"] == 1
    assert row["uncut_paired_timeout"] == row["cut_paired_error"] == 1
    assert row["uncut_attempted"] == 4
    assert row["cut_attempted"] == 5
    assert row["cut_unmatched"] == 3
    assert row["cut_unmatched_missing_counterpart"] == 1
    assert row["cut_unmatched_query_mismatch_or_unknown"] == 2
    assert row["uncut_unmatched_query_mismatch_or_unknown"] == 2


def test_cut_pairing_does_not_drop_different_assignments_under_same_generic_key():
    recs = [cut_record(run, evidence={"e": evidence})
            for run in ("cjt_scip", "cjt_scip_cut") for evidence in (0, 1)]
    _, meta, _ = mc.collect(recs)
    row, = mc.paired_cut_comparison(recs, meta)
    assert row["matched_n"] == row["uncut_attempted"] == row["cut_attempted"] == 2
    # Exact duplicate archive lines never count as additional attempts.
    assert mc.paired_cut_comparison(recs + [recs[-1]], meta) == [row]


def test_unknown_request_is_not_inferred_from_partial_returned_marginals():
    a, b = cut_record("cjt_scip"), cut_record()
    for rec in (a, b):
        rec.pop("requested_atoms")
        rec.pop("cjt_atom_structural")
    _, meta, _ = mc.collect([a, b])
    row, = mc.paired_cut_comparison([a, b], meta)
    assert row["matched_n"] == 0
    assert row["uncut_unmatched"] == row["cut_unmatched"] == 1


def test_renamed_model_copies_are_not_paired_without_translating_queries(tmp_path):
    first, second = tmp_path / "first.lcn", tmp_path / "second.lcn"
    first.write_text("s0: 0.2 <= P(a) <= 0.2 ; True\ns1: 0.4 <= P(b | a) <= 0.4 ; True\n")
    second.write_text("s0: 0.2 <= P(b) <= 0.2 ; True\ns1: 0.4 <= P(a | b) <= 0.4 ; True\n")
    assert mc.fingerprint(str(first)) == mc.fingerprint(str(second))
    recs = [cut_record("cjt_scip", instance=str(first), evidence={"a": 1}),
            cut_record(instance=str(second), evidence={"a": 1})]
    _, meta, _ = mc.collect(recs)
    row, = mc.paired_cut_comparison(recs, meta)
    assert row["matched_n"] == 0


def test_nonbinding_invalid_cut_is_dependent_even_when_the_optimum_is_interior():
    # Discrete feasible objective values {0, .5}; invalid lower cut .1 removes
    # the true optimum. The surviving optimum .5 is not on the cut boundary.
    objective_values = [0., .5]
    solve = dict(cut=.1, cut_binding=False, cut_validated=False, certified=True,
                 value=min(v for v in objective_values if v >= .1), dual=.5)
    assert solve["value"] != min(objective_values)
    provenance = mc.cut_provenance({}, solve)
    assert provenance["application"] == "applied"
    assert provenance["binding"] == "nonbinding"
    assert not provenance["independent_of_cve"]


@pytest.mark.parametrize("value", [0, 0.0, .1])
def test_cut_field_application_uses_presence_not_truthiness(value):
    assert mc.cut_provenance({}, {"cut": value})["application"] == "applied"


def test_cut_provenance_knows_legacy_no_cut_and_rejects_unknown_or_conflicting_metadata():
    rec = cut_record()
    rec["cjt_cut"] = {"used": False, "reason": "prepass failed"}
    solve = rec["cjt_solves"][0]
    p = mc.cut_provenance(rec, solve)
    assert p["application"] == "no_cut"
    assert p["independent_of_cve"]
    assert mc.cut_provenance({"run": "cjt_scip"}, {})["application"] == "unknown"
    assert mc.cut_provenance({}, {"cut_applied": False,
                                  "cut_provenance_schema": "cjt-objective-cut-v1"})["application"] == "no_cut"
    assert mc.cut_provenance({}, {"cut_applied": False, "cut": .1})["application"] == "unknown"
    assert mc.cut_provenance({}, {"cut_applied": False, "cut_binding": True})["application"] == "unknown"
    assert mc.cut_provenance({}, {"cut_applied": True, "independent_of_cve": True})["application"] == "unknown"
    validated = mc.cut_provenance({}, {"cut_applied": True, "cut_validated": True,
                                      "independent_of_cve": False})
    assert validated["validation"] == "validated"
    assert not validated["independent_of_cve"]


def test_cut_sensitivity_reconciles_categories_and_separate_uncut_support():
    ref, cut = cut_record("cjt_scip"), cut_record()
    cut["cjt_solves"][0].update(cut=.1, cut_binding=True)
    cut["cjt_solves"][1].update(cut=.9, cut_binding=False)
    # Third endpoint's unfamiliar metadata must remain unknown.
    cut["cjt_solves"][2].pop("attempts")
    recs = [ref, cut]
    _, meta, _ = mc.collect(recs)
    row = next(r for r in mc.cut_sensitivity(recs, meta) if r["run"] == mc.CUT_RUN)
    assert row["numerically_certified"] == 4
    assert row["applied"] == row["cut_dependent"] == 2
    assert row["applied_binding"] == row["applied_nonbinding"] == 1
    assert row["no_cut"] == row["unknown"] == 1
    assert row["independent_of_cve_cut"] == 1
    assert row["with_independently_certified_uncut"] == 4
    assert row["applied_validation_unvalidated"] == 2
    # Repeating a summary does not double-count it or manufacture provenance.
    cut["cjt_solves"].append(dict(cut["cjt_solves"][0]))
    row = next(r for r in mc.cut_sensitivity(recs, meta) if r["run"] == mc.CUT_RUN)
    assert row["numerically_certified"] == 4
    assert row["unknown"] == 2


def test_uncut_support_requires_same_query_and_a_retained_certificate():
    ref, cut = cut_record("cjt_scip"), cut_record()
    ref["reference_audit_excluded"] = {"a:min": "questioned"}
    _, meta, _ = mc.collect([ref, cut])
    rows = mc.cut_sensitivity([ref, cut], meta)
    row = next(r for r in rows if r["run"] == mc.CUT_RUN)
    assert row["with_independently_certified_uncut"] == 3
    ref["evidence"] = {"e": 0}
    row = next(r for r in mc.cut_sensitivity([ref, cut], meta) if r["run"] == mc.CUT_RUN)
    assert row["with_independently_certified_uncut"] == 0


@pytest.mark.parametrize("metadata,accepted", [
    ({"cut": .1, "cut_binding": False}, False),
    ({"cut_applied": True, "cut_validated": True}, False),
    ({"cut_applied": False}, True),
    ({"independent_of_cve": True}, True),
    ({}, False),
])
def test_distrust_cuts_excludes_applied_and_unknown_certificates_and_brackets(monkeypatch, metadata, accepted):
    ref = record(bounds={"a": (.2, .6)}, n=1)
    ref["cjt_solves"] = [dict(atom="a", sense=sense, certified=True,
                               value=value, primal=value, dual=value, **metadata)
                          for sense, value in (("min", .2), ("max", .6))]
    monkeypatch.setattr(ar, "TRUST_CUTS", False)
    assert ar.certified_endpoints(ref)["a"] == (accepted, accepted)
    assert (ar.reference_bracket(ref, "a", "min") is not None) == accepted
    # Uncertified numerical brackets obey the same provenance rule.
    ref["cjt_solves"][0].update(certified=False, dual=.1, primal=.3)
    assert (ar.reference_bracket(ref, "a", "min") is not None) == accepted


def test_resolved_endpoint_keeps_new_provenance_not_stale_cut_metadata(monkeypatch):
    ref, new = cut_record(), cut_record("cjt_scip")
    for solve in ref["cjt_solves"]:
        solve.update(certified=False, cut=.1, cut_binding=True)
    assert ar.merge_resolved([ref, new], mc.CUT_RUN, mc.REF) == 4
    assert all("cut" not in s for s in ref["cjt_solves"])
    assert all(mc.cut_provenance(ref, s)["application"] == "no_cut" for s in ref["cjt_solves"])
    monkeypatch.setattr(ar, "TRUST_CUTS", False)
    assert ar.certified_endpoints(ref)["a"] == (True, True)


def test_resolved_unknown_provenance_cannot_inherit_legacy_writer_identity():
    ref, new = cut_record(), cut_record("cjt_scip")
    new.pop("algorithm")
    for solve in ref["cjt_solves"]:
        solve["certified"] = False
    assert ar.merge_resolved([ref, new], mc.CUT_RUN, mc.REF) == 4
    assert all(mc.cut_provenance(ref, s)["application"] == "unknown" for s in ref["cjt_solves"])


def test_paired_table_and_prose_use_the_same_comparison(tmp_path, monkeypatch):
    recs = [cut_record("cjt_scip", instance="one.lcn", status="timeout"),
            cut_record(instance="one.lcn"), cut_record(instance="cut_only.lcn"),
            cut_record("cjt_scip", instance="one.lcn", level="ev0", evidence={})]
    _, meta, solved = mc.collect(recs)
    # Label this fixture dense to exercise the production dense-class macros.
    for m in meta.values():
        m.update(cls="Trees", sub="dense")
    row, = mc.paired_cut_comparison(recs, meta)
    monkeypatch.setattr(mc, "OUT", str(tmp_path))
    monkeypatch.setattr(mc, "NUMBERS", [])
    mc.table_cert(recs, meta, solved)
    mc.cut_comparison_numbers(recs, meta)
    table = (tmp_path / "class-cert.tex").read_text()
    macros = dict(mc.NUMBERS)
    assert row["matched_n"] == 1
    assert "0/1" in table and "1/1" in table
    assert macros["certevD"] == "0"
    assert macros["certevDcut"] == "100"
    assert macros["pairedtreen"] == "1"
    assert macros["pairedtreecutonly"] == "1"
