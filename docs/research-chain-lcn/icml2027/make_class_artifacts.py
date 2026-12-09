"""Class-based tables and figures of the revision experiments (PRESENTATION_PLAN.md).

    /proj/guardian/radu/envs/lcn/bin/python \
        docs/research-chain-lcn/icml2027/make_class_artifacts.py

Writes outputs_v2/class-*.tex, figs_v2/class-*.pdf (+ png/ previews) and
outputs_v2/csv/class_*.csv, plus outputs_v2/numbers_class.tex (macros).

Per (problem class, method) it reports endpoint-weighted MAE of the LOWER
and UPPER bound separately, with actual 95% percentile intervals from a
base-model bootstrap (all evidence assignments and nested NR variants stay
together), on the certified, structurally exact endpoints of the CJT (SCIP)
reference -- also from reference runs that timed out. Scored runs need an ok
record; inconsistent instances are dropped (as in make_artifacts.py).
"""
import collections
import argparse
import math
import json
import os
import re
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, HERE)
import analyze_results as ar  # noqa: E402
import make_artifacts as mk  # noqa: E402

REF = "cjt_scip"
OUT = os.path.join(HERE, "outputs_v2")
FIG = os.path.join(HERE, "figs_v2")
CSV = os.path.join(OUT, "csv")
N_BOOT = 2000
NUMBERS = []
RESULTS_DIR = os.path.join(REPO, "results")

# ----------------------------------------------------------------------
# problem classes
# ----------------------------------------------------------------------

TOPO = {"tree": "Trees", "polytree": "Polytrees", "ktree": "$k$-Trees",
        "dag": "DAGs"}
DOMAIN = {"alarm_response": "Emergency response",
          "alarm_cascade": "Emergency response",
          "wildfire_evacuation_chain": "Emergency response",
          "clinic_triage": "Healthcare",
          "clinic_referral_chain": "Healthcare",
          "specialist_board_chain": "Healthcare",
          "maintenance_escalation": "Operations"}
FAMILY_NAME = {"alarm_response": "Alarm Response",
               "alarm_cascade": "Alarm Cascade / Wildfire Evacuation",
               "wildfire_evacuation_chain": "Alarm Cascade / Wildfire Evacuation",
               "clinic_triage": "Clinic Triage",
               "clinic_referral_chain": "Clinic Referral Chain",
               "specialist_board_chain": "Specialist Board Chain",
               "maintenance_escalation": "Maintenance Escalation"}
BN_NAME = {"toy": "Toy", "cancer": "Cancer", "earthquake": "Earthquake",
           "asia": "Asia", "engine": "Engine", "alarm": "Alarm",
           "hepatitis": "Hepatitis", "suicide": "Suicide", "tank": "Tank",
           "credit": "Credit"}
BN_ORDER = list(BN_NAME.values())
REALISTIC_MAIN = ["BN-based (IJCAI 2023)", "Emergency response", "Healthcare",
                  "Operations", "Supreme Court", "Random chain graphs"]
SYNTH_MAIN = ["Trees", "Polytrees", "$k$-Trees", "DAGs", "Almost-realizable"]
# The main-text tables drop the random chain graphs (appendix only).
REALISTIC_PAPER = [c for c in REALISTIC_MAIN if c != "Random chain graphs"]
# Supreme Court models are kept out of the paper for now: the compiled
# methods fail on 21 of the 24 instances with k <= 5 (vertex enumeration on
# the compound voter node), to be fixed before they are reported.
REALISTIC_REPORTED = [c for c in REALISTIC_MAIN if c != "Supreme Court"]
LIMIT = 3600.0      # per-run wall-clock limit [s]

_header_cache = {}
_fp_cache = {}
# Preference when the same LCN appears in several sets (kept representative).
SET_PREF = ["chain_graph_tau", "cg_lp", "cg_nonconvex", "chain_graph", "real",
            "prior_work", "cg_court", "cg_random", "compound_examples"]


def fingerprint(path):
    """Conservative identity preserving formulas, bounds and dependence flags."""
    return ar.model_identity(path)


def dedupe(keys, meta):
    """Keep one instance per (evidence level, reading, fingerprint), the one
    from the preferred set. Random evidence (ev1, ev3, evp10) is drawn per
    file name, so duplicates there are different problems and are kept."""
    best = {}
    out = []
    for k in keys:
        if k[1] not in ("ev0", "evq"):
            out.append(k)
            continue
        g = (k[1], meta[k].get("sub"), fingerprint(k[2]))
        rank = SET_PREF.index(k[0]) if k[0] in SET_PREF else len(SET_PREF)
        if g not in best or rank < best[g][0]:
            best[g] = (rank, k)
    return out + [v[1] for v in best.values()]


def _family(path):
    """'# Benchmark Family:' header of an instance file (cached)."""
    if path not in _header_cache:
        fam = None
        p = path if os.path.isabs(path) else os.path.join(REPO, path)
        try:
            with open(p) as f:
                for _ in range(40):
                    line = f.readline()
                    if line.startswith("# Benchmark Family:"):
                        fam = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        _header_cache[path] = fam
    return _header_cache[path]


def classify(rec):
    """dict(cls, sub, label) of a record; cls None if not presented.
    cls: the paper class; sub: density / reading / program type / size;
    label: instance-group label for per-instance appendix tables."""
    b = rec.get("benchmark", "")
    inst = rec.get("instance", "")
    base = os.path.basename(inst)[:-4]
    m = re.match(r"(tree|polytree|ktree|dag)_(small|large)_fr(_ar(_e3)?)?$", b)
    if m:
        dens = "dense-wide" if m.group(4) else "dense" if m.group(3) \
            else "sparse"
        return {"cls": TOPO[m.group(1)], "sub": dens, "size": m.group(2),
                "label": None}
    if b.startswith("nr_"):
        base_topo = next(TOPO[t] for t in ("polytree", "ktree", "tree", "dag")
                         if b.startswith(f"nr_{t}"))
        mm = re.search(r"_m(\d+)_", base)
        return {"cls": "Almost-realizable", "sub": base_topo,
                "dense": b.endswith("_ar"), "m": int(mm.group(1)) if mm else 0,
                "ablation": b == "nr_dag_ablation", "label": None}
    if b in ("ktree_sweep_fr_ar", "dag_tw_sweep_fr_ar"):
        return {"cls": "Treewidth sweeps", "sub": b, "label": None}
    if b == "real":
        key = base.replace("_consistent", "")
        return {"cls": "BN-based (IJCAI 2023)", "sub": "chain",
                "label": BN_NAME.get(key, key)}
    if b == "prior_work":
        return {"cls": "LCN examples (NeurIPS 2022)", "sub": "chain",
                "label": {"smokers": "Smokers & Friends",
                          "factual": "Factual"}.get(base, base)}
    if b in ("chain_graph_tau", "chain_graph", "cg_lp", "cg_nonconvex"):
        fam = _family(inst) or re.sub(r"_(seed|stages|sites|zones).*", "",
                                      base)
        dom = DOMAIN.get(fam, "Other application")
        reading = "DAG reading" if b == "chain_graph" else "chain-graph reading"
        ptype = {"cg_lp": "LP-type", "cg_nonconvex": "nonconvex"}.get(
            b, "as generated")
        return {"cls": dom, "sub": reading, "ptype": ptype,
                "label": FAMILY_NAME.get(fam, fam)}
    if b == "cg_court":
        mm = re.search(r"_v(\d+)_", base)
        return {"cls": "Supreme Court", "sub": "chain",
                "label": f"$k={mm.group(1)}$ voters" if mm else base}
    if b == "cg_random":
        mm = re.search(r"_n(\d+)_c(\d+)", base)
        return {"cls": "Random chain graphs", "sub": "chain",
                "label": f"$n={mm.group(1)}$" if mm else base}
    if b == "compound_examples":
        return {"cls": "Compound examples", "sub": "chain", "label": base}
    return {"cls": None}


# ----------------------------------------------------------------------
# per-endpoint errors
# ----------------------------------------------------------------------

def collect(recs, planned_records=()):
    """Per (instance key, run): lists of lower / upper errors on certified
    reference endpoints, plus outer/inner flags; and solved counters.
    Returns (E, meta, solved): E[(key, run)] = dict(lb, ub, outer, inner,
    time); meta[key] = classify() of the instance; solved[(key, run)] =
    status."""
    by = collections.defaultdict(dict)
    TIMES.clear()
    POPULATION.clear()
    for r in planned_records:
        k = ar._instance_key(r)
        POPULATION[k] = r
        by[k]
    for original in recs:
        r = dict(original)
        ar._normalize_status(r)
        k = ar._instance_key(r)
        old = POPULATION.get(k)
        if old is None or ar.requested_endpoint_count(r) > ar.requested_endpoint_count(old):
            POPULATION[k] = r
        TIMES[(k, r["run"])] = _eff_time(r)
        if r["run"] == REF:
            by[k].setdefault("_all", []).append(r)   # solved status only
            if r["status"] in ("ok", "timeout") and r.get("marginals"):
                by[k][REF] = r
        else:
            by[k].setdefault("_all", []).append(r)
            if r["status"] == "ok":
                by[k][r["run"]] = r
    E, meta, solved = {}, {}, {}
    for k, d in by.items():
        for r in d.get("_all", []):
            solved[(k, r["run"])] = r["status"]
        exemplar = POPULATION[k]
        meta[k] = classify(exemplar)
        ref = d.get(REF) or {"run": REF, "marginals": {}, "status": "error"}
        ref_cert = ar.certified_endpoints(ref)
        ref["_analysis_solves"] = {(s.get("atom"), s.get("sense")): s
                                   for s in ref.get("cjt_solves") or []}
        ev = set(exemplar.get("evidence") or {})
        cand = {n: x for n, x in d.items() if n not in (REF, "_all")}
        cand[ar.VACUOUS] = {"run": ar.VACUOUS, "marginals": {
            a: {"lower": [0.0, 0.0], "upper": [1.0, 1.0]}
            for a in ar.requested_atoms(exemplar)}}
        for run, rec in cand.items():
            e = {"lb": [], "ub": [], "outer": [], "inner": [],
                 "time": rec.get("total_time"),
                 # error over ALL endpoints: an uncertified reference endpoint
                 # enters through its sound bracket as (min, max) error
                 "lb_all_lo": [], "lb_all_hi": [], "ub_all_lo": [],
                 "ub_all_hi": [], "lb_by_atom": {}, "ub_by_atom": {}}
            for a in ref.get("marginals", {}):
                if a in ev:
                    continue
                r_, a_ = ar._interval(ref, a), ar._interval(rec, a)
                if r_ is None or a_ is None:
                    continue
                lo_ok, hi_ok = ref_cert.get(a, (False, False)) \
                    if ref_cert is not None else (True, True)
                for side, sense, ok_, av, rv in (("lb", "min", lo_ok, a_[0],
                                                  r_[0]),
                                                 ("ub", "max", hi_ok, a_[1],
                                                  r_[1])):
                    if ok_:
                        err = (abs(av - rv),) * 2
                    else:
                        b = ar.reference_bracket(ref, a, sense)
                        if b is None:
                            continue
                        err = ar._bracket_err(av, b)
                    e[f"{side}_all_lo"].append(err[0])
                    e[f"{side}_all_hi"].append(err[1])
                if lo_ok:
                    e["lb"].append(abs(r_[0] - a_[0]))
                    e["lb_by_atom"][a] = abs(r_[0] - a_[0])
                if hi_ok:
                    e["ub"].append(abs(a_[1] - r_[1]))
                    e["ub_by_atom"][a] = abs(a_[1] - r_[1])
                if lo_ok and hi_ok:
                    e["outer"].append(a_[0] <= r_[0] + 1e-4 and
                                      a_[1] >= r_[1] - 1e-4)
                    e["inner"].append(a_[0] >= r_[0] - 1e-4 and
                                      a_[1] <= r_[1] + 1e-4)
            E[(k, run)] = e
            if run == ar.VACUOUS:
                solved[(k, run)] = "ok"
    return E, meta, solved


TIMES = {}
POPULATION = {}  # attempted/planned tasks, including missing-reference cases


def _eff_time(r):
    """Wall-clock of a run, counting every run that did not finish (timeout,
    memory, error) as the limit, so a median reflects unsolved runs."""
    t = r.get("total_time")
    if r.get("status") != "ok" or t is None:
        return LIMIT
    return min(float(t), LIMIT)


def _boot(groups, seed=0):
    """Endpoint-weighted mean, actual 95% cluster-percentile limits, and SD."""
    groups = [g for g in groups if g]
    if not groups:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    s = np.array([sum(g) for g in groups], dtype=float)
    c = np.array([len(g) for g in groups], dtype=float)
    mean = s.sum() / c.sum()
    sd = float(np.std(np.concatenate([np.asarray(g, float) for g in groups])))
    if len(groups) < 2:
        return mean, (float("nan"), float("nan")), sd
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    bm = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return mean, (float(lo), float(hi)), sd


def _cluster_errors(E, keys, run, sides):
    grouped = collections.defaultdict(list)
    for k in keys:
        if (k, run) in E:
            for side in sides:
                grouped[ar.bootstrap_cluster_key(k)].extend(E[(k, run)][side])
    return list(grouped.values())


def _ci_band(stats, side):
    """Actual asymmetric percentile limits, with no band for one cluster."""
    return tuple(np.array([s[f"ci_{side}"][i]
                           if math.isfinite(s[f"ci_{side}"][i])
                           else s[f"mae_{side}"] for s in stats]) for i in (0, 1))


def cell_stats(E, solved, keys, run):
    """Aggregate of one (set of instances, method)."""
    lbs = [E[(k, run)]["lb"] for k in keys if (k, run) in E]
    ubs = [E[(k, run)]["ub"] for k in keys if (k, run) in E]
    outs = [x for k in keys if (k, run) in E for x in E[(k, run)]["outer"]]
    ins = [x for k in keys if (k, run) in E for x in E[(k, run)]["inner"]]
    st_ = [solved.get((k, run)) for k in keys]
    st_ = [s for s in st_ if s is not None]
    ml, cl, sl = _boot(_cluster_errors(E, keys, run, ("lb",)))
    mu, cu, su = _boot(_cluster_errors(E, keys, run, ("ub",)))
    ma, ca, _sa = _boot(_cluster_errors(E, keys, run, ("lb", "ub")))
    allerr = [x for g in lbs + ubs for x in g]
    times = [E[(k, run)]["time"] for k in keys if (k, run) in E
             and E[(k, run)]["time"] is not None]
    return {"mae_lb": ml, "ci_lb": cl, "sd_lb": sl, "mae_ub": mu,
            "ci_ub": cu, "sd_ub": su, "mae_all": ma, "ci_all": ca,
            "ci_lb_lo": cl[0], "ci_lb_hi": cl[1],
            "ci_ub_lo": cu[0], "ci_ub_hi": cu[1],
            "ci_all_lo": ca[0], "ci_all_hi": ca[1],
            "n_scored_lb": sum(map(len, lbs)), "n_scored_ub": sum(map(len, ubs)),
            "max": max(allerr) if allerr else float("nan"),
            "outer": (sum(outs) / len(outs)) if outs else float("nan"),
            "inner": (sum(ins) / len(ins)) if ins else float("nan"),
            "solved": sum(s == "ok" for s in st_), "runs": len(st_),
            "n_inst": sum(1 for k in keys if (k, run) in E),
            "time": st.median(times) if times else float("nan")}


def coverage(recs_ref, keys, side=None):
    ce = ne = 0
    for k in keys:
        r = recs_ref.get(k)
        exemplar = POPULATION.get(k) or r
        if exemplar is not None:
            ne += ar.requested_endpoint_count(exemplar) // (2 if side else 1)
        if r is None:
            continue
        ev = set(r.get("evidence") or {})
        for a, (lo, hi) in (ar.certified_endpoints(r) or {}).items():
            if a not in ev:
                ce += int(lo) if side == "lb" else int(hi) if side == "ub" else int(lo) + int(hi)
    return ce / ne if ne else float("nan")


CUT_RUN = "cjt_scip_cut"


def _cut_task_identity(rec):
    """Conservative query identity, independent of returned output/success.

    The generic instance key omits the actual evidence assignment. Pairing
    additionally needs that assignment and the complete requested atom set;
    returned marginals alone cannot establish a request after a failed run.
    """
    evidence = rec.get("evidence")
    if not isinstance(evidence, dict):
        return None, "unknown_evidence"
    atoms = rec.get("requested_atoms", rec.get("atoms_subset"))
    if atoms is None:
        atoms = ar.instance_atoms(rec.get("instance", ""))
        if not atoms:
            atoms = rec.get("cjt_atom_structural")
    if atoms is None or (not atoms and ar.requested_endpoint_count(rec)):
        return None, "unknown_request"
    atoms = frozenset(atoms) - set(evidence)
    if len(atoms) * 2 != ar.requested_endpoint_count(rec):
        return None, "unknown_request"
    # Keep the source model identifier as well as its signature: alpha-renamed
    # copies can use the same atom names with a different name correspondence.
    # Pairing them would require translating evidence and queries explicitly.
    identity = (rec.get("benchmark"), os.path.normpath(rec.get("instance", "")),
                ar.model_identity(rec.get("instance", "")),
                ar.evidence_level(rec),
                json.dumps(evidence, sort_keys=True, separators=(",", ":")),
                tuple(sorted(atoms)))
    return identity, None


def _cut_task_records(recs):
    """Final archived record per actual query, preserving unpairable attempts.

    Repeated records of one query use the same last-record convention as the
    rest of this analysis. Different evidence assignments under one level
    remain separate. Normalization rejects incomplete successful outputs but
    never removes their attempted tasks from a matched denominator.
    """
    by = {REF: {}, CUT_RUN: {}}
    for original in recs:
        run = original.get("run")
        if run not in by:
            continue
        rec = dict(original)
        ar._normalize_status(rec)
        identity, reason = _cut_task_identity(rec)
        key = identity if identity is not None else (
            "unpairable", run, ar._instance_key(rec),
            json.dumps(rec.get("evidence"), sort_keys=True), reason)
        by[run][key] = rec
    return by


def paired_cut_comparison(recs, meta):
    """One shared matched-task summary for the table, prose and audit CSV.

    Intersection is formed before looking at statuses. Unknown requests and
    evidence, mismatched assignments/requests, and missing counterpart runs
    stay unmatched. No absent record is counted as a failed attempt.
    """
    indexed = collections.defaultdict(list)
    for rec in recs:
        if rec.get("run") in (REF, CUT_RUN):
            indexed[ar._instance_key(rec)].append(rec)
    rows = []
    for cls, variant, keys in _layout_f_columns(meta, "evid"):
        by = _cut_task_records(r for k in keys for r in indexed[k])
        matched = set(by[REF]) & set(by[CUT_RUN])
        row = dict(cls=cls, variant=variant, evidence="evid", matched_n=len(matched))
        for label, run, other in (("uncut", REF, CUT_RUN), ("cut", CUT_RUN, REF)):
            records = by[run]
            unmatched = set(records) - matched
            def status(rec):
                value = rec.get("status")
                return value if value in ("ok", "timeout", "memory", "error") else "unknown"
            statuses = collections.Counter(status(records[k]) for k in matched)
            unmatched_statuses = collections.Counter(
                status(records[k]) for k in unmatched)
            row.update({f"{label}_attempted": len(records),
                        f"{label}_complete": sum(r.get("status") == "ok" for r in records.values()),
                        f"{label}_paired_complete": statuses["ok"],
                        f"{label}_paired_rate": statuses["ok"] / len(matched) if matched else float("nan"),
                        f"{label}_unmatched": len(unmatched),
                        f"{label}_unmatched_complete": unmatched_statuses["ok"]})
            other_keys = {ar._instance_key(r) for r in by[other].values()}
            row[f"{label}_unmatched_missing_counterpart"] = sum(
                ar._instance_key(records[k]) not in other_keys for k in unmatched)
            row[f"{label}_unmatched_query_mismatch_or_unknown"] = sum(
                ar._instance_key(records[k]) in other_keys for k in unmatched)
            for status in ("timeout", "memory", "error", "unknown"):
                row[f"{label}_paired_{status}"] = statuses[status]
                row[f"{label}_unmatched_{status}"] = unmatched_statuses[status]
        rows.append(row)
    return rows


cut_provenance = ar.cut_provenance


def _selected_solves(rec):
    """Unique endpoint summaries; duplicate summaries have unknown provenance."""
    out = {}
    for solve in rec.get("cjt_solves") or []:
        key = (solve.get("atom"), solve.get("sense"))
        out[key] = solve if key not in out else None
    return out


def cut_sensitivity(recs, meta):
    """Certified endpoint counts with application and binding kept separate."""
    indexed = collections.defaultdict(list)
    for rec in recs:
        if rec.get("run") in (REF, CUT_RUN):
            indexed[ar._instance_key(rec)].append(rec)
    rows = []
    for ev in ("ev0", "evid"):
        for cls, variant, keys in _layout_f_columns(meta, ev):
            by = _cut_task_records(r for k in keys for r in indexed[k])
            for run in (REF, CUT_RUN):
                counts = collections.Counter()
                for identity, rec in by[run].items():
                    counts["attempted"] += 1
                    counts["expected_endpoints"] += ar.requested_endpoint_count(rec)
                    selected = _selected_solves(rec)
                    other = by[REF].get(identity) if run == CUT_RUN else None
                    other_cert = (ar.certified_endpoints(other) or {}) if other else {}
                    other_solves = _selected_solves(other) if other else {}
                    for atom, pair in (ar.certified_endpoints(rec) or {}).items():
                        if atom in (rec.get("evidence") or {}):
                            continue
                        for i, sense in enumerate(("min", "max")):
                            if not pair[i]:
                                continue
                            counts["numerically_certified"] += 1
                            provenance = cut_provenance(rec, selected.get((atom, sense)))
                            application = provenance["application"]
                            counts[application] += 1
                            if application == "applied":
                                counts["applied_" + provenance["binding"]] += 1
                                counts["applied_validation_" + provenance["validation"]] += 1
                            independent_uncut = (other_cert.get(atom, (False, False))[i]
                                and cut_provenance(other, other_solves.get((atom, sense)))["application"] == "no_cut")
                            counts["with_independently_certified_uncut"] += int(independent_uncut)
                row = dict(cls=cls, variant=variant, evidence=ev, run=run)
                for name in ("attempted", "expected_endpoints", "numerically_certified",
                             "applied", "no_cut", "unknown", "applied_binding",
                             "applied_nonbinding", "applied_unknown",
                             "applied_validation_validated", "applied_validation_unvalidated",
                             "applied_validation_unknown", "with_independently_certified_uncut"):
                    row[name] = counts[name]
                row["cut_dependent"] = counts["applied"]
                row["independent_of_cve_cut"] = counts["no_cut"]
                rows.append(row)
    return rows


def analysis_audits(E, meta, solved, recs, runs=None):
    """Population accounting, common-support comparisons, and cut dependence.

    Counts concern attempted tasks in the supplied snapshot, or a larger
    manifest population supplied to collect(). They never infer that missing
    records were attempted. Common-support MAEs use identical atom endpoints.
    """
    population_runs = list(runs or dict.fromkeys(AUDIT_RUNS + ["exact_ipopt"] + mk.GLOBAL))
    runs = list(runs or AUDIT_RUNS)
    indexed = {(ar._instance_key(r), r["run"]): r for r in recs}
    population_rows, common_rows = [], []
    for ev in ("ev0", "evid"):
        for cls, sub, keys in _layout_f_columns(meta, ev):
            expected = sum(ar.requested_endpoint_count(POPULATION[k]) for k in keys)
            no_ref = sum(not indexed.get((k, REF), {}).get("marginals")
                         or indexed.get((k, REF), {}).get("status") not in ("ok", "timeout")
                         for k in keys)
            for run in population_runs:
                statuses = [solved.get((k, run)) for k in keys]
                valid = sum(len(ar.requested_atoms(POPULATION[k]) & {
                    a for a, m in (indexed.get((k, run), {}).get("marginals") or {}).items()
                    if ar.valid_interval(m)}) * 2 for k in keys)
                population_rows.append(dict(
                    cls=cls, variant=sub, evidence=ev, run=run,
                    population_tasks=len(keys), expected_endpoints=expected,
                    attempted=sum(s is not None for s in statuses),
                    not_recorded=sum(s is None for s in statuses),
                    complete=sum(s == "ok" for s in statuses),
                    timeout=sum(s == "timeout" for s in statuses),
                    memory=sum(s == "memory" for s in statuses),
                    error=sum(s == "error" for s in statuses),
                    missing_reference_tasks=no_ref, valid_returned_endpoints=valid,
                    scored_lower=sum(len(E.get((k, run), {}).get("lb", [])) for k in keys),
                    scored_upper=sum(len(E.get((k, run), {}).get("ub", [])) for k in keys)))
            for side in ("lb", "ub"):
                matched = []
                for k in keys:
                    maps = [E.get((k, run), {}).get(f"{side}_by_atom", {}) for run in runs]
                    atoms = set.intersection(*(set(m) for m in maps)) if maps else set()
                    matched.extend((k, a) for a in sorted(atoms))
                for run in runs:
                    values = [E[(k, run)][f"{side}_by_atom"][a] for k, a in matched]
                    common_rows.append(dict(cls=cls, variant=sub, evidence=ev,
                        side=side, run=run, matched_endpoints=len(values),
                        matched_base_models=len({ar.bootstrap_cluster_key(k) for k, _a in matched}),
                        mae=st.mean(values) if values else float("nan")))
    return population_rows, common_rows, cut_sensitivity(recs, meta)


def fixed_evidence_support(E, meta, runs=None):
    """Sensitivity on common methods and identical unobserved atom queries
    across evidence levels; report the surviving intersection explicitly."""
    runs = list(runs or AUDIT_RUNS)
    rows = []
    for variant, panel in evidence_panels(meta).items():
        levels = list(panel)
        by_file = collections.defaultdict(dict)
        for level, keys in panel.items():
            for k in keys:
                by_file[(k[0], k[2])][level] = k
        for side in ("lb", "ub"):
            support = []
            for levels_by_file in by_file.values():
                maps = [E.get((levels_by_file[level], run), {}).get(f"{side}_by_atom", {})
                        for level in levels for run in runs]
                common = set.intersection(*(set(m) for m in maps)) if maps else set()
                support.extend((levels_by_file, atom) for atom in sorted(common))
            for level in levels:
                for run in runs:
                    values = [E[(ks[level], run)][f"{side}_by_atom"][a] for ks, a in support]
                    rows.append(dict(variant=variant, evidence=level, side=side, run=run,
                        original_model_files=len(by_file), matched_endpoints=len(values),
                        matched_base_models=len({ar.bootstrap_cluster_key(ks[level]) for ks, _a in support}),
                        mae=st.mean(values) if values else float("nan")))
    return rows


# ----------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------

SHORT = {"cjt_ipopt": "CJT$_\\mathrm{ip}$", "exact_ipopt": "Exact$_\\mathrm{ip}$",
         "ariel": "ARIEL", "cve": "CVE", "cve_eps_0.1": "CVE$_\\varepsilon$",
         "ivbp": "IVBP", "cdve": "CDVE",
         ar.VACUOUS: "vacuous $[0,1]$", "cjt_couenne": "CJT$_\\mathrm{Cou}$",
         "cjt_scip": "CJT$_\\mathrm{SCIP}$"}
MAIN_RUNS = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]
AUDIT_RUNS = ["cve", "cve_eps_0.1", "cdve", "ivbp", "ariel", "cjt_ipopt"]
ALL_RUNS = ["cjt_ipopt", "exact_ipopt", "ariel", "cve", "cve_eps_0.1", "ivbp",
            "cdve", ar.VACUOUS]


def fmt(mean, ci, solved=None, runs=None):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    s = f"{mean:.3f}"
    if runs and solved is not None and solved < 0.995 * runs:
        s += f"$^{{{100 * solved / runs:.0f}}}$"
    if ci is not None and all(math.isfinite(x) for x in ci):
        # A second line keeps eight endpoint columns legible at page width.
        s = (r"\shortstack[r]{" + s + r"\\[-1pt]{\scriptsize $"
             + f"[{ci[0]:.3f},{ci[1]:.3f}]" + r"$}}")
    return s


def pct(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) \
        else f"{100 * x:.0f}"


def tt(s):
    return s.replace("_", "\\_").replace("&", "\\&")


def note(k, v):
    NUMBERS.append((k, v))


def write_numbers():
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven",
             "eight", "nine"]
    with open(os.path.join(OUT, "numbers_class.tex"), "w") as f:
        f.write("% generated by make_class_artifacts.py -- do not edit\n")
        for k, v in NUMBERS:
            key = re.sub(r"\d", lambda m: words[int(m.group())], k)
            key = re.sub(r"[^A-Za-z]", "", key)
            f.write(f"\\newcommand{{\\cls{key}}}{{{v}}}\n")


# ----------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------

def main_class_keys(meta, cls, ev="ev0"):
    """Instance keys of a main-text class: without evidence (ev="ev0") or
    pooled over every evidence level (ev="evid")."""
    out = []
    for k, m in meta.items():
        if ((k[1] == "ev0") != (ev == "ev0")) or m.get("cls") != cls:
            continue
        if cls in TOPO.values() and m["sub"] != "dense":
            continue
        if cls in ("Emergency response", "Healthcare", "Operations") \
                and m["sub"] == "DAG reading":
            continue
        out.append(k)
    return dedupe(out, meta)


def _solved(keys, run, solved):
    st_ = [solved.get((k, run)) for k in keys]
    st_ = [s for s in st_ if s is not None]
    return sum(s == "ok" for s in st_), len(st_)


def variant_columns(meta, variant, ev):
    """Classes of one appendix variant table, as [(label, keys)]:
    R (one sentence per family), D (dense), NR (almost-realizable) per
    synthetic topology, or the realistic classes of Table 2. ``ev`` is
    "ev0" or "evid" (every evidence level pooled); empty classes dropped."""
    def pick(pred):
        return dedupe([k for k, m in meta.items() if m.get("cls")
                       and ((k[1] == "ev0") == (ev == "ev0")) and pred(m)],
                      meta)
    topos = ["Trees", "Polytrees", "$k$-Trees", "DAGs"]
    if variant == "R":
        cols = [(t, pick(lambda m, t=t: m["cls"] == t and m["sub"] == "sparse"))
                for t in topos]
    elif variant == "D":
        cols = [(t, pick(lambda m, t=t: m["cls"] == t and m["sub"] == "dense"))
                for t in topos]
    elif variant == "NR":
        cols = [(t, pick(lambda m, t=t: m["cls"] == "Almost-realizable"
                         and m["sub"] == t)) for t in topos]
    else:
        cols = [(c.split(" (")[0], main_class_keys(meta, c, ev))
                for c in F_REALISTIC]
    return [(lab, k) for lab, k in cols if k]


def table_variant(E, meta, solved, ref_by_key, variant, ev, path):
    """Appendix support of Table 2: methods on rows, per class the MAE of the
    lower and of the upper bound with 95% instance-bootstrap CIs; instances
    and the share of certified reference bounds at the bottom."""
    cols = variant_columns(meta, variant, ev)
    hdr = [""] + ["lower", "upper"] * len(cols)
    body, csvrows = [], []
    for run in F_MAE_RUNS:
        line = [SHORT[run]]
        for lab, keys in cols:
            c = cell_stats(E, solved, keys, run)
            sv = (c["solved"], c["runs"]) if run != ar.VACUOUS else (None, None)
            line += [fmt(c["mae_lb"], c["ci_lb"], *sv),
                     fmt(c["mae_ub"], c["ci_ub"])]
            csvrows.append(dict(variant=variant, ev=ev, cls=lab, run=run, **c))
        if run != ar.VACUOUS:
            body.append(line)
    body.append("MID")
    count = "instances" if ev == "ev0" else "instances $\\times$ evidence"
    body.append([count] + [f"\\multicolumn{{2}}{{c}}{{{len(k)}}}"
                           for _l, k in cols])
    body.append(["certified bounds (\\%)"]
                + [f"\\multicolumn{{2}}{{c}}{{{pct(coverage(ref_by_key, k))}}}"
                   for _l, k in cols])
    ar.write_csv(csvrows, path.replace(OUT, CSV).replace(".tex", ".csv")
                 .replace("class-", "class_"))
    _tabular(path, "l" + "rr" * len(cols), hdr, body,
             [("", 1)] + [(lab, 2) for lab, _k in cols])


def _layout_f_columns(meta, ev="ev0"):
    """Column groups of layout F: per synthetic topology its realizable
    (sparse), dense and almost-realizable subclasses, then the realistic
    classes, without evidence (ev="ev0") or pooled over every evidence level
    (ev="evid"); empty subclasses dropped. Returns [(group, sublabel, keys)]."""
    def ev0(pred):
        return dedupe([k for k, m in meta.items()
                       if ((k[1] == "ev0") == (ev == "ev0")) and m.get("cls")
                       and pred(m)], meta)
    cols = []
    for topo in ("Trees", "Polytrees", "$k$-Trees", "DAGs"):
        for lab, pred in (
                ("R", lambda m, t=topo: m["cls"] == t and m["sub"] == "sparse"),
                ("D", lambda m, t=topo: m["cls"] == t and m["sub"] == "dense"),
                ("NR", lambda m, t=topo: m["cls"] == "Almost-realizable"
                 and m["sub"] == t)):
            keys = ev0(pred)
            if keys:
                cols.append((topo, lab, keys))
    sub = {"BN-based (IJCAI 2023)": "BN", "Emergency response": "Emer.",
           "Healthcare": "Health.", "Operations": "Oper."}
    for cls in F_REALISTIC:
        keys = main_class_keys(meta, cls, ev)
        if keys:
            cols.append(("Realistic", sub[cls], keys))
    return cols


# Supreme Court left out for now: the compiled methods solve 3 of its 51
# instances and the reference certifies no bound beyond 6 voters.
F_REALISTIC = [c for c in REALISTIC_PAPER if c != "Supreme Court"]
F_MAE_RUNS = ["cjt_ipopt", "ariel", "cve", "cve_eps_0.1", "ivbp", "cdve",
              ar.VACUOUS]
F_TIME_RUNS = [REF] + F_MAE_RUNS[:-1]


def _f_header(cols):
    groups = []
    for g, _s, _k in cols:
        if groups and groups[-1][0] == g:
            groups[-1] = (g, groups[-1][1] + 1)
        else:
            groups.append((g, 1))
    return [""] + [c[1] for c in cols], [("", 1)] + groups


def mean_sd_time(keys, run, solved):
    """Mean and standard deviation of the wall-clock time over the runs that
    finished (status ok; for the reference: every endpoint certified)."""
    ts = [TIMES[(k, run)] for k in keys
          if solved.get((k, run)) == "ok" and (k, run) in TIMES]
    if not ts:
        return float("nan"), float("nan")
    return st.mean(ts), (st.stdev(ts) if len(ts) > 1 else 0.0)


def _num(x):
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def fmt_mean_sd(m, sd=None, solved=None, runs=None):
    """Mean time (+- standard deviation when ``sd`` is given), superscript =
    % of runs finished when below 100."""
    if m != m:
        return "--"
    s = _num(m) if sd is None else f"{_num(m)}$\\pm${_num(sd)}"
    if runs and solved is not None and solved < 0.995 * runs:
        s += f"$^{{{100 * solved / runs:.0f}}}$"
    return s


def _n_sentences(path):
    """Number of probabilistic sentences of an .lcn file (one per line)."""
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    with open(p) as f:
        return sum(1 for ln in f if ln.strip() and not ln.lstrip()
                   .startswith("#") and "P(" in ln)


def table_instances(meta, ref_by_key, path):
    """Instance statistics per (sub)class of Table 2: atoms, sentences and
    the width of the tree CJT builds (largest cluster - 1), as mean and
    [min, max]."""
    cols = _layout_f_columns(meta)
    body, prev = [], None

    def cell(xs):
        if not xs:
            return ["--", "--"]
        m = st.mean(xs)
        return [f"{m:.0f}" if m >= 10 else f"{m:.1f}",
                f"{min(xs)}--{max(xs)}"]
    for g, sub, keys in cols:
        if g != prev:
            body.append([f"\\multicolumn{{8}}{{l}}{{\\emph{{{g}}}}}"])
            prev = g
        recs = [POPULATION.get(k) or ref_by_key[k] for k in keys
                if k in POPULATION or k in ref_by_key]
        n = [r["num_vars"] for r in recs if r.get("num_vars") is not None]
        # Constructed widths belong to CJT, not the method selected as the
        # generic population exemplar (which may have no cluster statistics).
        width_recs = [ref_by_key[k] for k in keys if k in ref_by_key]
        w = [r["nlp_stats"]["max_cluster_atoms"] - 1 for r in width_recs
             if (r.get("nlp_stats") or {}).get("max_cluster_atoms")]
        sent = [_n_sentences(k[2]) for k in keys]
        name = {"BN": "BN-based", "Emer.": "Emergency", "Health.": "Healthcare",
                "Oper.": "Operations"}.get(sub, sub)
        body.append(["\\quad " + name, str(len(keys))] + cell(n) + cell(sent)
                    + cell(w))
    _tabular(path, "lrrrrrrr",
             ["", "inst.", "mean", "range", "mean", "range", "mean", "range"],
             body, [("", 2), ("atoms $n$", 2), ("sentences", 2),
                    ("width $w$", 2)])


def table_by_method_mae(E, meta, solved, ref_by_key, path):
    """Layout F, accuracy: methods on rows, problem (sub)classes on columns,
    no evidence; overall MAE, then instances and the share of reference
    bounds certified."""
    cols = _layout_f_columns(meta)
    hdr, groups = _f_header(cols)
    body = []
    for run in SUMMARY_RUNS:
        line = [SHORT[run]]
        for _g, _s, keys in cols:
            c = cell_stats(E, solved, keys, run)
            line.append(fmt(c["mae_all"], None, c["solved"], c["runs"]))
        body.append(line)
    body.append("MID")
    body.append(["instances"] + [str(len(k)) for _g, _s, k in cols])
    body.append(["certified bounds (\\%)"]
                + [pct(coverage(ref_by_key, k)) for _g, _s, k in cols])
    _tabular(path, "l" + "r" * len(cols), hdr, body, groups)


SUMMARY_RUNS = [r for r in F_MAE_RUNS if r != ar.VACUOUS]


SUMMARY_TOPOS = ("Trees", "Polytrees", "$k$-Trees", "DAGs")


def _summary_columns(meta):
    """Main-text summary (Table summary): [(group, label, keys)] for the
    realizable synthetic classes (R and D pooled: both are family-
    realizable) and the almost-realizable ones, per topology, and every
    realistic class pooled; no evidence."""
    def pick(pred):
        return dedupe([k for k, m in meta.items()
                       if k[1] == "ev0" and m.get("cls") and pred(m)], meta)
    cols = []
    for topo in SUMMARY_TOPOS:
        cols.append(("Realizable (\\emph{R}, \\emph{D})", topo, pick(
            lambda m, t=topo: m["cls"] == t
            and m["sub"] in ("sparse", "dense"))))
    for topo in SUMMARY_TOPOS:
        cols.append(("Almost-realizable (\\emph{NR})", topo, pick(
            lambda m, t=topo: m["cls"] == "Almost-realizable"
            and m["sub"] == t)))
    real = dedupe([k for c in F_REALISTIC
                   for k in main_class_keys(meta, c, "ev0")], meta)
    cols.append(("Realistic", "all", real))
    return [c for c in cols if c[2]]


def table_summary(E, meta, solved, ref_by_key, path):
    """Main-text summary in the layout of the ICLR 2027 Table 2: methods on
    rows; per class the overall MAE (superscript: % of instances solved when
    below 100) and the mean time in seconds over the finished runs. The
    reference row gives the share of bounds it certifies and its mean time
    over the runs that certified every bound. Two header levels (group,
    class); a tabular* that fills \\textwidth."""
    cols = _summary_columns(meta)
    body = []
    line = [SHORT[REF] + " (ref.)"]
    for _g, _l, keys in cols:
        m, _d = mean_sd_time(keys, REF, solved)
        line += [f"({_pct_cov(coverage(ref_by_key, keys))}\\%)",
                 fmt_mean_sd(m)]
    body.append(line)
    for run in SUMMARY_RUNS:
        line = [SHORT[run]]
        for _g, _l, keys in cols:
            c = cell_stats(E, solved, keys, run)
            m, _d = mean_sd_time(keys, run, solved)
            line += [fmt(c["mae_all"], None, c["solved"], c["runs"]),
                     fmt_mean_sd(m)]
        body.append(line)
    # header: group spans, then classes, then MAE/time
    spans, c0 = [], 2
    for g, _l, _k in cols:
        if spans and spans[-1][0] == g:
            spans[-1][2] += 2
        else:
            spans.append([g, c0, 2])
        c0 += 2
    with open(path, "w") as f:
        f.write("% generated by make_class_artifacts.py -- do not edit\n")
        f.write("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l"
                + "rr" * len(cols) + "@{}}\n\\toprule\n")
        f.write(" & ".join([""] + [f"\\multicolumn{{{n}}}{{c}}{{{g}}}"
                                   for g, _c, n in spans]) + " \\\\\n")
        f.write(" ".join(f"\\cmidrule(lr){{{c}-{c + n - 1}}}"
                         for _g, c, n in spans) + "\n")
        f.write(" & ".join([""] + [f"\\multicolumn{{2}}{{c}}{{{lab}}}"
                                   if lab != "all" else
                                   "\\multicolumn{2}{c}{all}"
                                   for _g, lab, _k in cols]) + " \\\\\n")
        f.write(" ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}"
                         for i in range(len(cols))) + "\n")
        f.write(" & ".join(["method"] + ["MAE", "time"] * len(cols))
                + " \\\\\n\\midrule\n")
        for r in body:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\midrule\n")
        f.write(" & ".join(["instances"]
                           + [f"\\multicolumn{{2}}{{c}}{{{len(k)}}}"
                              for _g, _l, k in cols]) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular*}\n")


_SUM_TOPO_TAG = {"Trees": "tree", "Polytrees": "poly", "$k$-Trees": "ktree",
                 "DAGs": "dag", "all": "real"}
_SUM_COMPILED = ("cve", "cve_eps_0.1", "ivbp", "cdve")


def summary_numbers(E, meta, solved, ref_by_key):
    """Macros \\clssum... for the Section 5 prose, from the same columns and
    statistics as table_summary (Table summary), so text and table agree.
    Column tags: R<topo> (realizable, R and D pooled), NR<topo>, real."""
    cols = {}
    for g, lab, keys in _summary_columns(meta):
        tag = ("" if lab == "all" else "NR" if g.startswith("Almost")
               else "R") + _SUM_TOPO_TAG[lab]
        cols[tag] = keys

    def mae(tag, run):
        return cell_stats(E, solved, cols[tag], run)["mae_all"]

    def solved_pct(tag, run):
        c = cell_stats(E, solved, cols[tag], run)
        return 100 * c["solved"] / c["runs"] if c["runs"] else float("nan")

    def tmean(tag, run):
        return mean_sd_time(cols[tag], run, solved)[0]

    def trng(xs):
        return rng(xs, f=_num)

    rtags = [t for t in cols if t.startswith("R")]
    nrtags = [t for t in cols if t.startswith("NR")]
    for t, ks in cols.items():         # reference: coverage and time
        note(f"sumcov{t}", _pct_cov(coverage(ref_by_key, ks)))
        note(f"sumreftime{t}", fmt_mean_sd(tmean(t, REF)))
    # realizable: reference coverage on the tree-like classes, times
    note("sumcovRtpk", rng([100 * coverage(ref_by_key, cols[t]) for t in
                            ("Rtree", "Rpoly", "Rktree")], f=lambda x:
                           f"{x:.0f}"))
    note("sumreftimeR", trng([tmean(t, REF) for t in rtags]))
    note("sumexactRmax", m2(max(mae(t, r) for t in rtags
                               for r in ("cve", "cdve"))))
    note("sumcdvetimeR", trng([tmean(t, "cdve") for t in rtags]))
    note("sumcvetimeRtp", trng([tmean(t, "cve") for t in ("Rtree", "Rpoly")]))
    for t in ("Rktree", "Rdag"):
        note(f"sumcvesolved{t}", f"{solved_pct(t, 'cve'):.0f}")
    note("sumloopyR", rng([mae(t, r) for t in ("Rktree", "Rdag")
                           for r in ("ivbp",)]))
    note("sumarielRloopy", rng([mae(t, "ariel") for t in ("Rktree", "Rdag")]))
    # almost-realizable: every compiled method loose
    note("sumcompNR", rng([mae(t, r) for t in nrtags for r in _SUM_COMPILED]))
    note("sumcdveNR", rng([mae(t, "cdve") for t in nrtags]))
    note("sumarielNR", rng([mae(t, "ariel") for t in nrtags]))
    # realistic (pooled)
    if "real" in cols:
        for r in SUMMARY_RUNS:
            note(f"sumreal{re.sub('[^a-z]', '', r)}", m2(mae("real", r)))
            note(f"sumrealsolved{re.sub('[^a-z]', '', r)}",
                 f"{solved_pct('real', r):.0f}")
        note("sumrealcomp", rng([mae("real", r) for r in _SUM_COMPILED]))


def table_by_method_time(meta, solved, path, sd=False, groups=None):
    """Layout F, time: mean (+- standard deviation if ``sd``) over the
    finished runs, superscript = % of runs finished (reference: fully
    certified); ``groups`` keeps only those column groups (one panel)."""
    cols = [c for c in _layout_f_columns(meta)
            if groups is None or c[0] in groups]
    hdr, groups = _f_header(cols)
    body = []
    for run in F_TIME_RUNS:
        line = [SHORT[run]]
        for _g, _s, keys in cols:
            ok, n = _solved(keys, run, solved)
            timed_out = any(solved.get((k, run)) == "timeout" for k in keys)
            m, d = mean_sd_time(keys, run, solved)
            line.append(fmt_mean_sd(m, d if sd else None, ok, n)
                        if ok else ("t/o" if timed_out else "--"))
        body.append(line)
    _tabular(path, "l" + "r" * len(cols), hdr, body, groups)


def _tabular(path, cols, header, rows, groups=None):
    with open(path, "w") as f:
        f.write("% generated by make_class_artifacts.py -- do not edit\n")
        f.write("\\begin{tabular}{" + cols + "}\n\\toprule\n")
        if groups:
            f.write(" & ".join(f"\\multicolumn{{{n}}}{{c}}{{{t}}}" if n > 1
                               else t for t, n in groups) + " \\\\\n")
            c, parts = 1, []
            for t, n in groups:
                if t:
                    parts.append(f"\\cmidrule(lr){{{c}-{c + n - 1}}}")
                c += n
            f.write(" ".join(parts) + "\n")
        f.write(" & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write("\\midrule\n" if r == "MID" else " & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def table_support_sensitivity(common_rows, fixed_rows, path):
    """Publish the existing six-method intersections without re-pairing data.

    The CSV summaries remain the source of the displayed counts and MAEs.
    Common-method support may change with evidence; fixed-evidence support
    holds across all four displayed levels. Lower/upper supports are separate.
    """
    common = {(r["variant"], r["evidence"], r["side"], r["run"]): r
              for r in common_rows if r["cls"] == "Realistic"}
    fixed = {(r["variant"], r["evidence"], r["side"], r["run"]): r
             for r in fixed_rows}

    def cells(index, variant, evidence):
        result = []
        for side in ("lb", "ub"):
            rows = [index[(variant, evidence, side, run)] for run in AUDIT_RUNS]
            counts = {(r["matched_endpoints"], r["matched_base_models"]) for r in rows}
            if len(counts) != 1:
                raise ValueError("Sensitivity summaries do not share method support")
            endpoints, bases = counts.pop()
            result.append(f"{endpoints:,} ({bases:,})")
            for run in ("cve", "ariel"):
                value = index[(variant, evidence, side, run)]["mae"]
                result.append(f"{value:.5f}" if math.isfinite(value) else "--")
        return result

    body = [[r"\multicolumn{8}{l}{\emph{(a) Common query endpoints across methods}}"]]
    for variant, label in (("BN", "BN-based"), ("Emer.", "Emergency"),
                           ("Health.", "Healthcare"), ("Oper.", "Operations")):
        for evidence, evlabel in (("ev0", "none"), ("evid", "pooled")):
            body.append([label, evlabel] + cells(common, variant, evidence))
    body += ["MID", [r"\multicolumn{8}{l}{\emph{(b) Fixed query endpoints across methods and evidence levels}}"]]
    levels = (("ev0", "$0$"), ("ev1", "$1$"), ("ev3", "$3$"),
              ("evp10", r"$\lceil0.1n\rceil$"))
    for variant, label in (("D", "Dense synthetic"), ("real", "Realistic")):
        # A fixed-support claim must not silently mix different populations.
        for side in ("lb", "ub"):
            counts = {(fixed[(variant, ev, side, run)]["matched_endpoints"],
                       fixed[(variant, ev, side, run)]["matched_base_models"])
                      for ev, _ in levels for run in AUDIT_RUNS}
            if len(counts) != 1:
                raise ValueError("Fixed-evidence support changes across displayed levels")
        for evidence, evlabel in levels:
            body.append([label, evlabel] + cells(fixed, variant, evidence))
        files = {fixed[(variant, ev, side, run)]["original_model_files"]
                 for ev, _ in levels for side in ("lb", "ub") for run in AUDIT_RUNS}
        if len(files) != 1:
            raise ValueError("Fixed-evidence summaries disagree on original model files")
        note("support" + ("dense" if variant == "D" else "real") + "files",
             f"{files.pop():,}")
    bases = [fixed[("real", "ev0", side, "cve")]["matched_base_models"]
             for side in ("lb", "ub")]
    note("supportrealmodels", str(min(bases)) if min(bases) == max(bases)
         else f"{min(bases)}\\mbox{{--}}{max(bases)}")
    _tabular(path, "llrrrrrr",
             ["Population", "Evidence", "$N$ ($B$)", "CVE", "ARIEL",
              "$N$ ($B$)", "CVE", "ARIEL"], body,
             [("", 2), ("Lower endpoint", 3), ("Upper endpoint", 3)])


def table_cert(recs, meta, solved):
    """Completed/attempted, with a shared matched evidence denominator."""
    def fraction(keys, run):
        st_ = [solved.get((k, run)) for k in keys]
        st_ = [x for x in st_ if x is not None]
        return f"{sum(x == 'ok' for x in st_)}/{len(st_)}" if st_ else "--"
    comparisons = {(r["cls"], r["variant"]): r for r in paired_cut_comparison(recs, meta)}
    name = {"BN": "BN-based", "Emer.": "Emergency", "Health.": "Healthcare",
            "Oper.": "Operations"}
    body, prev = [], None
    for g, sub, k0 in _layout_f_columns(meta, "ev0"):
        if g != prev:
            body.append([f"\\multicolumn{{6}}{{l}}{{\\emph{{{g}}}}}"])
            prev = g
        comparison = comparisons.get((g, sub), {})
        n = comparison.get("matched_n", 0)
        body.append(["\\quad " + name.get(sub, sub), fraction(k0, REF),
                     str(n),
                     f"{comparison['uncut_paired_complete']}/{n}" if n else "--",
                     f"{comparison['cut_paired_complete']}/{n}" if n else "--",
                     fraction(k0, "exact_scip")])

    def two(a, b):              # two-line column header
        return f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{a}\\\\{b}\\end{{tabular}}"
    _tabular(os.path.join(OUT, "class-cert.tex"), "lccccc",
             ["", two("no", "evidence"), "$N$", "uncut", "CVE cut",
              two("no", "evidence")],
             body, [("", 1), ("CJT (SCIP)", 1),
                    ("CJT (SCIP), paired evidence", 3), ("Exact (SCIP)", 1)])


def _pct_cov(cv):
    """Certified share in percent; never rounds a partial share up to 100."""
    if math.isnan(cv):
        return "--"
    v = 100 * cv
    return f"{v:.1f}" if 99.5 <= v < 100 else f"{v:.0f}"


def table_full(E, meta, solved, rows, path, ref_by_key,
               runs=tuple(r for r in ALL_RUNS if r != ar.VACUOUS)):
    """Appendix accuracy table: rows = [(row label, keys)], one block of
    methods per row label. Each block's header gives the reference CJT
    (SCIP): the share of its bounds certified and its time (mean +- sd over
    the finished runs)."""
    body, csvrows = [], []
    for label, keys in rows:
        if not keys:
            continue
        if body:
            body.append("MID")          # rule between instance groups
        ref = ""
        if _solved(keys, REF, solved)[1]:
            ref = (f"; {SHORT[REF]}: {_pct_cov(coverage(ref_by_key, keys))}"
                   f"\\% of bounds certified, "
                   f"{fmt_mean_sd(*mean_sd_time(keys, REF, solved))}\\,s")
        body.append([f"\\multicolumn{{8}}{{l}}{{\\emph{{{label}}} "
                     f"({len(keys)} inst.){ref}}}"])
        for run in runs:
            c = cell_stats(E, solved, keys, run)
            if c["n_inst"] == 0 and c["runs"] == 0:
                continue
            body.append([SHORT.get(run, run),
                         fmt(c["mae_lb"], c["ci_lb"]),
                         fmt(c["mae_ub"], c["ci_ub"]),
                         "--" if math.isnan(c["max"]) else f"{c['max']:.3f}",
                         pct(c["outer"]), pct(c["inner"]),
                         f"{c['solved']}/{c['runs']}" if run != ar.VACUOUS
                         else "--",
                         fmt_mean_sd(*mean_sd_time(keys, run, solved))
                         if run != ar.VACUOUS else "--"])
            csvrows.append(dict(row=label, run=run, **c))
    ar.write_csv(csvrows, path.replace(OUT, CSV).replace(".tex", ".csv")
                 .replace("class-", "class_"))
    _tabular(path, "lrrrrrrr",
             ["method", "MAE lower", "MAE upper", "max", "outer\\%",
              "inner\\%", "solved", "time [s]"], body)


def table_matrix(E, meta, solved, rows, path, runs=MAIN_RUNS):
    """Appendix: rows = instance groups, columns = methods x {lower, upper}."""
    body = []
    for label, keys in rows:
        if not keys:
            continue
        line = [label, str(len(keys))]
        for run in runs:
            c = cell_stats(E, solved, keys, run)
            line += [fmt(c["mae_lb"], c["ci_lb"], c["solved"], c["runs"]),
                     fmt(c["mae_ub"], c["ci_ub"])]
        body.append(line)
    hdr = ["", "inst."] + ["lower", "upper"] * len(runs)
    _tabular(path, "lr" + "rr" * len(runs), hdr, body,
             [("", 2)] + [(SHORT[r], 2) for r in runs])


BN_RUNS = ["cjt_ipopt", "ariel", "cve", "cdve", "ivbp"]


def table_bn(E, meta, solved, ref_by_key, bn, path_stem):
    """BN-based LCNs, one row per network, methods on columns, two panels:
    (a) MAE of the lower and the upper bound per method; (b) wall-clock time
    per method, the reference CJT_SCIP first, plus atoms and the share of
    reference bounds certified. Each network is one instance, so a time is
    that run's ('t/o' = did not finish within the hour)."""
    rows = [(nm, ks) for nm, ks in bn if ks]
    body = []
    for nm, ks in rows:
        line = [nm]
        for run in BN_RUNS:
            c = cell_stats(E, solved, ks, run)
            line += [fmt(c["mae_lb"], None), fmt(c["mae_ub"], None)]
        body.append(line)
    _tabular(f"{path_stem}-mae.tex", "l" + "rr" * len(BN_RUNS),
             ["network"] + ["lower", "upper"] * len(BN_RUNS), body,
             [("", 1)] + [(SHORT[r], 2) for r in BN_RUNS])
    body = []
    for nm, ks in rows:
        line = [nm, str((POPULATION.get(ks[0]) or ref_by_key.get(ks[0], {}))
                       .get("num_vars", "--")),
                pct(coverage(ref_by_key, ks))]
        for run in [REF] + BN_RUNS:
            st_ = solved.get((ks[0], run))
            line.append(_num(TIMES[(ks[0], run)]) if st_ == "ok" else
                        {"timeout": "t/o", "memory": "mem"}.get(st_, "--"))
        body.append(line)
    # (c)/(d): range of the MAE over all bounds where the reference timed out
    partial = [(nm, ks) for nm, ks in rows
               if solved.get((ks[0], REF)) != "ok"]
    for side, tag in (("lb", "lo"), ("ub", "hi")):
        rng = []
        for nm, ks in partial:
            line = [nm]
            for run in BN_RUNS:
                e = E.get((ks[0], run))
                lo_, hi_ = (e or {}).get(f"{side}_all_lo"), \
                    (e or {}).get(f"{side}_all_hi")
                line.append(f"{st.mean(lo_):.3f}--{st.mean(hi_):.3f}"
                            if lo_ else "--")
            rng.append(line)
        _tabular(f"{path_stem}-all-{tag}.tex", "l" + "c" * len(BN_RUNS),
                 ["network"] + [SHORT[r] for r in BN_RUNS], rng)
    _tabular(f"{path_stem}-time.tex", "lrr" + "r" * (1 + len(BN_RUNS)),
             ["network", "atoms $n$", "cert.\\%"]
             + [SHORT[r] for r in [REF] + BN_RUNS], body,
             [("", 3), ("time [s]", 1 + len(BN_RUNS))])


ENGINES = {"ev0": ["cjt_scip", "cjt_couenne", "exact_scip", "exact_scip_ord",
                   "exact_couenne"],
           # Under evidence the 2^n program is not run, and Couenne never
           # certifies a conditional query (global_solvers).
           "evid": ["cjt_scip", "cjt_scip_cut"]}
ENGINE_NAME = {"cjt_scip": "CJT (SCIP)", "cjt_couenne": "CJT (Couenne)",
               "cjt_scip_cut": "CJT (SCIP, CVE cut)",
               "exact_scip": "Exact (SCIP)",
               "exact_scip_ord": "Exact (SCIP, ordered rows)",
               "exact_couenne": "Exact (Couenne)"}


def table_engines(recs, meta, solved, path_stem):
    """Global engines per problem (sub)class of Table 3, engines on rows:
    runs, instances fully certified (%), bounds certified (%) and mean time
    (an unfinished run counted at the limit). One panel per evidence
    setting; an engine not run on a class shows '--'."""
    by = {(ar._instance_key(r), r["run"]): r for r in recs}
    for ev, tag in (("ev0", "ev0"), ("evid", "ev")):
        cols = _layout_f_columns(meta, ev)
        hdr, groups = _f_header(cols)
        stats = {}
        for e in ENGINES[ev]:
            for g, sub, keys in cols:
                rs = [by[(k, e)] for k in keys if (k, e) in by]
                if not rs:
                    continue
                ce = ne = 0
                for r in rs:
                    evs = set(r.get("evidence") or {})
                    ne += ar.requested_endpoint_count(r)
                    for a, (lo, hi) in (ar.certified_endpoints(r) or
                                        {}).items():
                        if a not in evs:
                            ce += int(lo) + int(hi)
                stats[(e, g, sub)] = (
                    len(rs), sum(r["status"] == "ok" for r in rs) / len(rs),
                    ce / ne if ne else float("nan"),
                    st.mean(_eff_time(r) for r in rs))
        body = []
        for bi, (title, j, f) in enumerate((
                ("runs", 0, str),
                ("instances fully certified (\\%)", 1, pct),
                ("bounds certified (\\%)", 2, pct),
                ("mean time [s]", 3, _num))):
            if bi:
                body.append("MID")
            body.append([f"\\multicolumn{{{len(cols) + 1}}}{{l}}"
                         f"{{\\emph{{{title}}}}}"])
            for e in ENGINES[ev]:
                line = [ENGINE_NAME[e]]
                for g, sub, _k in cols:
                    x = stats.get((e, g, sub))
                    line.append("--" if x is None else f(x[j]))
                body.append(line)
        body.append("MID")
        body.append(["instances"] + [str(len(k)) for _g, _s, k in cols])
        _tabular(f"{path_stem}-{tag}.tex", "l" + "r" * len(cols), hdr, body,
                 groups)


def table_apps(E, meta, solved, keys, path, runs=MAIN_RUNS):
    """Application domains, grouped under the main paper's domain names:
    one row per family and reading (chain-graph / DAG), methods x {lower,
    upper} MAE, no CIs (many DAG-reading groups have 2-5 instances)."""
    ncol = 3 + 2 * len(runs)
    body = []
    for dom in ("Emergency response", "Healthcare", "Operations"):
        if body:
            body.append("MID")
        body.append([f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{dom}}}}}"])
        seen = []
        for fam_key, fam in FAMILY_NAME.items():
            if DOMAIN[fam_key] == dom and fam not in seen:
                seen.append(fam)
        for fam in seen:
            first = True
            for reading, tag in (("chain-graph reading", "CG"),
                                 ("DAG reading", "DAG")):
                ks = keys(lambda m, k, fam=fam, reading=reading, dom=dom:
                          m["cls"] == dom and m["label"] == fam
                          and m["sub"] == reading)
                if not ks:
                    continue
                line = ["\\quad " + fam if first else "", tag, str(len(ks))]
                first = False
                for run in runs:
                    c = cell_stats(E, solved, ks, run)
                    line += [fmt(c["mae_lb"], None, c["solved"], c["runs"]),
                             fmt(c["mae_ub"], None)]
                body.append(line)
    _tabular(path, "llr" + "rr" * len(runs),
             ["family", "reading", "inst."] + ["lower", "upper"] * len(runs),
             body, [("", 3)] + [(SHORT[r], 2) for r in runs])


TIE_TOL = 1e-4


def table_stats(E, meta, solved, ev="ev0"):
    """Paired Wilcoxon of per-instance MAE, ARIEL against CVE, lower and
    upper bound separately (instances both solved), for the problem
    (sub)classes of Table 3. With evidence (ev="evid") the evidence levels of
    one base model are not independent, so its differences are averaged
    over them and each base model is one pair."""
    from scipy.stats import wilcoxon
    body, prev = [], None
    name = {"BN": "BN-based", "Emer.": "Emergency", "Health.": "Healthcare",
            "Oper.": "Operations"}
    for g, sub, keys in _layout_f_columns(meta, ev):
        if g != prev:
            body.append([f"\\multicolumn{{7}}{{l}}{{\\emph{{{g}}}}}"])
            prev = g
        line = ["\\quad " + name.get(sub, sub)]
        for side in ("lb", "ub"):
            per_file = collections.defaultdict(list)
            for k in keys:
                a, c = E.get((k, "ariel")), E.get((k, "cve"))
                if a and c and a[side] and c[side]:
                    per_file[ar.bootstrap_cluster_key(k)].append(
                        sum(a[side]) / len(a[side])
                        - sum(c[side]) / len(c[side]))
            d = [sum(v) / len(v) for v in per_file.values()]
            # differences within the 1e-4 solver tolerance are ties
            nz = [x for x in d if abs(x) > TIE_TOL]
            p = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
            med = st.median(nz) if nz else float("nan")
            line += [str(len(d)), "--" if not nz else
                     ("0.000" if abs(med) < 5e-4 else f"{med:+.3f}"),
                     "--" if p != p else (f"{p:.0e}" if p < 1e-3
                                          else f"{p:.3f}")]
        body.append(line)
    _tabular(os.path.join(OUT, "class-stats.tex" if ev == "ev0"
                          else "class-stats-ev.tex"), "lrrrrrr",
             ["", "inst.", "$\\Delta$", "$p$", "inst.", "$\\Delta$",
              "$p$"], body, [("", 1), ("lower bound", 3),
                             ("upper bound", 3)])


EV_LEVELS = [("ev0", "0"), ("ev1", "1"), ("ev3", "3"),
             ("evp10", "$\\lceil 0.1n\\rceil$")]
EV_RUNS = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]
EV_VARIANTS = [("R", "Realizable (R)"), ("D", "Dense (D)"),
               ("NR", "Almost-realizable (NR)"), ("real", "Realistic")]


def _variant_of(m):
    """R / D / NR / real of a classified instance, None if not plotted."""
    cls = m.get("cls")
    if cls in TOPO.values() and m.get("sub") in ("sparse", "dense"):
        return "R" if m["sub"] == "sparse" else "D"
    if cls == "Almost-realizable":
        return "NR"
    if cls in F_REALISTIC and m.get("sub") != "DAG reading":
        return "real"
    return None


def evidence_panels(meta):
    """Per variant: {level: keys} on the instance files run at EVERY level
    the variant has (a balanced design: each point averages the same
    instances), plus the plotted levels."""
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for k, m in meta.items():
        v = _variant_of(m)
        if v is not None:
            by[v][k[1]][(k[0], k[2])] = k
    out = {}
    for v, _t in EV_VARIANTS:
        levels = [lv for lv, _x in EV_LEVELS if by[v].get(lv)]
        if len(levels) < 2:
            continue
        common = set.intersection(*(set(by[v][lv]) for lv in levels))
        out[v] = {lv: [by[v][lv][f] for f in sorted(common)] for lv in levels}
    return out


def _ev_panel(ax, E, solved, ref_by_key, panel, side, ticks=True,
              fontsize=6.5, vacuous=True):
    """One evidence panel: MAE of one bound against the evidence level, one
    curve per method plus the vacuous answer; tick labels carry the share of
    reference bounds certified at each level."""
    xlab = dict(EV_LEVELS)
    levels = list(panel)
    xs = list(range(len(levels)))
    top = 0.0
    if vacuous:
        vac = [cell_stats(E, solved, panel[lv], ar.VACUOUS)[f"mae_{side}"]
               for lv in levels]
        ax.plot(xs, vac, color=mk.INK2, lw=1.0, ls="--", zorder=2,
                label="vacuous $[0,1]$")
    for run in EV_RUNS:
        col, mark, ls = mk.STYLE[run]
        ys = [cell_stats(E, solved, panel[lv], run)[f"mae_{side}"]
              for lv in levels]
        ax.plot(xs, ys, color=col, marker=mark, linestyle=ls, lw=1.4, ms=4.5,
                mec="white", mew=0.6, zorder=3, label=mk.lab(run))
        top = max([top] + [y for y in ys if y == y])
    ax.set_xticks(xs)
    ax.set_xlim(-0.25, len(xs) - 0.75)
    if ticks:
        cov = [coverage(ref_by_key, panel[lv], side=side) for lv in levels]
        ax.set_xticklabels([f"{xlab[lv]}\n{100 * cv:.0f}%"
                            for lv, cv in zip(levels, cov)], fontsize=fontsize)
    else:
        ax.set_xticklabels([])
    mk._style_axes(ax)
    ax.tick_params(labelsize=fontsize)
    return top


def fig_evidence(E, meta, solved, ref_by_key):
    """Appendix: MAE of the lower (top) and upper (bottom) bound against the
    number of evidence atoms, one panel per variant, one curve per method
    (no vacuous baseline)."""
    import matplotlib.pyplot as plt
    panels = evidence_panels(meta)
    vs = [(v, t) for v, t in EV_VARIANTS if v in panels]
    fig, axes = plt.subplots(2, len(vs), figsize=(6.8, 3.6), squeeze=False)
    for c, (v, title) in enumerate(vs):
        for r, side in enumerate(("lb", "ub")):
            top = _ev_panel(axes[r][c], E, solved, ref_by_key, panels[v],
                            side, ticks=(r == 1), vacuous=False)
            # each panel its own scale, at least 0.01 so exact panels read
            # as zero, not as solver noise
            top = max(1.08 * top, 0.01)
            axes[r][c].set_ylim(-0.03 * top, top)
        axes[0][c].set_title(f"{title}\n{len(next(iter(panels[v].values())))}"
                             " inst.", fontsize=7.5, color=mk.INK)
        axes[1][c].set_xlabel("evidence atoms\n(ref. certified)", fontsize=7,
                              color=mk.INK)
    axes[0][0].set_ylabel("MAE, lower bound", fontsize=7.5, color=mk.INK)
    axes[1][0].set_ylabel("MAE, upper bound", fontsize=7.5, color=mk.INK)
    h, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=6.5, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=len(h))
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    mk._save(fig, FIG, "class-evidence")
    plt.close(fig)
    for v, _t in vs:
        print("evidence panel", v, {lv: len(k) for lv, k in panels[v].items()})


def fig_evidence_main(E, meta, solved, ref_by_key):
    """Main text, column width: the Dense and Realistic panels of
    fig_evidence, lower | upper bound side by side."""
    import matplotlib.pyplot as plt
    panels = evidence_panels(meta)
    rows = [("D", "Dense"), ("real", "Realistic")]
    # each row its own scale (shared by its lower | upper panels): the dense
    # errors stay below ~0.15, the realistic ones reach ~0.6
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.1), sharey="row")
    for r, (v, title) in enumerate(rows):
        top = max(_ev_panel(axes[r][c], E, solved, ref_by_key, panels[v],
                            side, fontsize=6, vacuous=False)
                  for c, side in enumerate(("lb", "ub")))
        top = max(1.1 * top, 0.01)
        axes[r][0].set_ylim(-0.04 * top, top)
        axes[r][0].set_ylabel(f"MAE ({title.lower()})", fontsize=7,
                              color=mk.INK)
    axes[0][0].set_title("lower bound", fontsize=7.5, color=mk.INK)
    axes[0][1].set_title("upper bound", fontsize=7.5, color=mk.INK)
    h, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=5.6, frameon=False, loc="upper center",
               bbox_to_anchor=(0.52, 1.04), ncol=len(h), columnspacing=0.7,
               handlelength=1.6, handletextpad=0.3)
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    # shared x label just below the bottom tick labels (supxlabel sits at the
    # figure edge and leaves a gap)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    low = min(inv.transform((0, ax.get_tightbbox(
        fig.canvas.get_renderer()).y0))[1] for ax in axes[1])
    left = axes[1][0].get_position().x0
    right = axes[1][1].get_position().x1
    fig.text((left + right) / 2, low - 0.01, "evidence atoms (below: share "
             "of reference bounds certified)", ha="center", va="top",
             fontsize=6.5, color=mk.INK)
    mk._save(fig, FIG, "class-evidence-main")
    plt.close(fig)


CACTUS_RUNS = ("cjt_scip", "exact_scip_ord", "exact_scip")


def matched_realistic_keys(meta, solved):
    """Identical attempted population for all three Figure 2 methods."""
    return [k for c in F_REALISTIC for k in main_class_keys(meta, c, "ev0")
            if all((k, run) in solved for run in CACTUS_RUNS)]


def fig_cactus(keep, meta, solved, ref_by_key):
    """Figure 2, column width: instances with every bound certified within t
    seconds, no evidence, CJT (SCIP) against the 2^n joint program with the
    full LMC and with CJT's ordered rows. Left: synthetic realizable and
    dense sets with n <= 10; right: the realistic classes of Table 3 (the
    joint program is run only for n <= 15). One legend for both panels."""
    import matplotlib.pyplot as plt
    small = [b for b in mk.FR + mk.DENSE if "small" in b]
    sub = mk.subset(keep, ev="ev0", benches=small)
    syn = {run: [r.get("total_time") or 0.0 for r in sub
                 if r["run"] == run and r["status"] == "ok"]
           for run in CACTUS_RUNS}
    n_syn = len({r["instance"] for r in sub if r["run"] == REF})
    keys = matched_realistic_keys(meta, solved)
    real = {run: [TIMES[(k, run)] for k in keys
                  if solved.get((k, run)) == "ok"] for run in CACTUS_RUNS}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95))
    for ax, times, total, title, extra in (
            (axes[0], syn, n_syn, "Synthetic LCNs", None),
            (axes[1], real, len(keys), "Realistic LCNs", None)):
        for run in CACTUS_RUNS:
            col, mark, ls = mk.STYLE[run]
            ts = sorted(times[run])
            ax.plot(ts, range(1, len(ts) + 1), color=col, marker=mark,
                    linestyle=ls, lw=1.3, ms=3.5, mec="white", mew=0.5,
                    markevery=max(1, len(ts) // 8), label=mk.lab(run))
        ax.set_xscale("log")
        ax.set_xlim(0.3, LIMIT * 1.3)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_ylim(0, total * 1.13)
        ax.axhline(total, color=mk.INK2, lw=0.7, ls="--", zorder=1)
        ax.text(0.36, total, f"all {total}", fontsize=5.5, color=mk.INK2,
                va="bottom")
        if extra:
            ax.axhline(extra[0], color=mk.INK2, lw=0.7, ls=":", zorder=1)
            ax.text(LIMIT, extra[0], f"{extra[1]}: {extra[0]}", fontsize=5.5,
                    color=mk.INK2, va="bottom", ha="right")
        ax.set_title(title, fontsize=7.5, color=mk.INK)
        ax.set_xlabel("time per instance [s]", fontsize=6.5, color=mk.INK)
        mk._style_axes(ax)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("instances fully certified", fontsize=6.5,
                       color=mk.INK)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=5.8, frameon=False, loc="upper center",
               bbox_to_anchor=(0.53, 1.07), ncol=len(h), columnspacing=0.8,
               handlelength=2.0, handletextpad=0.3)
    fig.tight_layout(w_pad=0.6)
    mk._save(fig, FIG, "cactus")
    plt.close(fig)


# Figure cactus-cjt: CJT (SCIP) coverage on R, D, NR and the realistic LCNs
# (BN-based and the three application domains)
CJT_COVER_GROUPS = (
    ("Synthetic LCNs", (
        ("R", lambda m: m["cls"] in TOPO.values() and m["sub"] == "sparse"),
        ("D", lambda m: m["cls"] in TOPO.values() and m["sub"] == "dense"),
        ("NR", lambda m: m["cls"] == "Almost-realizable"))),
    ("Realistic LCNs", (
        ("BN-based", lambda m: m["cls"] == "BN-based (IJCAI 2023)"),
        ("Emergency response", lambda m: m["cls"] == "Emergency response"
         and m["sub"] == "chain-graph reading"),
        ("Healthcare", lambda m: m["cls"] == "Healthcare"
         and m["sub"] == "chain-graph reading"),
        ("Operations", lambda m: m["cls"] == "Operations"
         and m["sub"] == "chain-graph reading"))),
)


def fig_cactus_cjt(meta, solved):
    """Column width, no evidence: share of instances on which CJT (SCIP)
    certifies every bound within t seconds, inconsistent ones excluded; one
    panel for the synthetic (R, D, NR) and one for the realistic LCNs
    (BN-based, Emergency response, Healthcare, Operations); one curve per class
    (each distinct LCN once per class) and a black curve for the whole panel
    (each distinct LCN once). Writes
    the cactuscjt... macros (counts per panel)."""
    import matplotlib.pyplot as plt
    ev0 = [k for k, m in meta.items() if k[1] == "ev0" and m.get("cls")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.65), sharey=True)
    for ax, (title, groups), tag in zip(axes, CJT_COVER_GROUPS,
                                        ("syn", "real")):
        curves, union = [], {}
        for lab, pred in groups:
            ks = dedupe([k for k in ev0 if pred(meta[k])], meta)
            for k in ks:
                union.setdefault(fingerprint(k[2]), k)
            curves.append((lab, ks))
        curves.append(("all", list(union.values())))
        for i, (lab, ks) in enumerate(curves):
            ts = sorted(TIMES[(k, REF)] for k in ks
                        if solved.get((k, REF)) == "ok")
            n = len(ks)
            is_all = lab == "all"
            col = mk.INK if is_all else mk.PAL[i]
            ys = [100 * j / n for j in range(1, len(ts) + 1)]
            ax.step(ts, ys, where="post", color=col,
                    lw=1.6 if is_all else 1.0,
                    ls="-" if is_all else ("-", "--", "-.", ":", "-")[i],
                    label=f"{lab} ({n:,})", zorder=3 if is_all else 2)
            if is_all:
                note(f"cactuscjt{tag}n", f"{n:,}")
                note(f"cactuscjt{tag}cert", f"{len(ts):,}")
                note(f"cactuscjt{tag}pct", pc(len(ts) / n))
                within = sum(t <= 60 for t in ts)
                note(f"cactuscjt{tag}minute", pc(within / n))
        ax.set_xscale("log")
        ax.set_xlim(0.3, LIMIT * 1.3)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_ylim(0, 104)
        ax.axhline(100, color=mk.INK2, lw=0.6, ls="--", zorder=1)
        ax.set_title(title, fontsize=7.5, color=mk.INK)
        ax.set_xlabel("time per instance [s]", fontsize=6.5, color=mk.INK)
        mk._style_axes(ax)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=5.2, frameon=False, loc="upper left",
                  bbox_to_anchor=(-0.02, -0.25), ncol=1, handlelength=2.2,
                  handletextpad=0.4, labelspacing=0.2, borderaxespad=0)
    axes[0].set_ylabel("instances fully certified [%]", fontsize=6.5,
                       color=mk.INK)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.915, bottom=0.40,
                        wspace=0.1)
    mk._save(fig, FIG, "cactus-cjt")
    plt.close(fig)


NR_RUNS = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]


def fig_nr(E, meta, solved):
    """Almost-realizable LCNs: MAE of the lower and upper bound against the
    number m of added non-realizable sentences. One column per base topology;
    two blocks of rows, R bases (top) and D bases (bottom), each with the
    lower and the upper bound. One curve per method with 95%
    instance-bootstrap CI bands; the two rows of a panel pair (same topology
    and base) share their scale."""
    import matplotlib.pyplot as plt
    topos = [t for t in TOPO.values()
             if any(m.get("cls") == "Almost-realizable" and m["sub"] == t
                    and not m["ablation"] for m in meta.values())]
    bases = [d for d in (False, True)
             if any(m.get("cls") == "Almost-realizable" and m["dense"] == d
                    and not m["ablation"] for m in meta.values())]
    # rows: lower, upper per base, with a spacer row between the blocks for
    # the x labels of the block above
    fig = plt.figure(figsize=(6.8, 0.4 + 2.9 * len(bases)))
    ratios = []
    for b in range(len(bases)):
        ratios += ([0.42] if b else []) + [1, 1]
    gs = fig.add_gridspec(len(ratios), len(topos), height_ratios=ratios,
                          hspace=0.12, wspace=0.38, left=0.1, right=0.99,
                          top=0.93, bottom=0.07)
    rowidx = [i for i, h in enumerate(ratios) if h == 1]
    axes = [[fig.add_subplot(gs[i, c]) for c in range(len(topos))]
            for i in rowidx]
    for b, dense in enumerate(bases):
        counts = set()
        for c, base in enumerate(topos):
            sel = {k: m for k, m in meta.items() if k[1] == "ev0"
                   and m.get("cls") == "Almost-realizable"
                   and m["sub"] == base and m["dense"] == dense
                   and not m["ablation"]}
            if not sel:
                for r in (0, 1):
                    axes[2 * b + r][c].set_visible(False)
                continue
            ms = sorted({m["m"] for m in sel.values()})
            groups = {mm: dedupe([k for k, m in sel.items() if m["m"] == mm],
                                 meta) for mm in ms}
            counts |= {len(g) for g in groups.values()}
            top = 0.0
            for r, side in enumerate(("lb", "ub")):
                ax = axes[2 * b + r][c]
                for run in NR_RUNS:
                    col, mark, ls = mk.STYLE[run]
                    cs = [cell_stats(E, solved, groups[mm], run) for mm in ms]
                    y = np.array([x[f"mae_{side}"] for x in cs])
                    lo, hi = _ci_band(cs, side)
                    ok = ~np.isnan(y)
                    if not ok.any():
                        continue
                    xs = np.array(ms)[ok]
                    top = max(top, float(np.max(hi[ok])))
                    ax.plot(xs, y[ok], color=col, marker=mark, linestyle=ls,
                            lw=1.4, ms=4, mec="white", mew=0.6, zorder=3,
                            label=mk.lab(run))
                    ax.fill_between(xs, lo[ok], hi[ok], color=col, alpha=0.12,
                                    lw=0)
                ax.set_xticks(ms)
                mk._style_axes(ax)
                ax.tick_params(labelsize=6.5)
                if b == 0 and r == 0:
                    ax.set_title(base, fontsize=7.5, color=mk.INK)
                if r == 0:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("added sentences $m$", fontsize=7,
                                  color=mk.INK)
            # the lower and upper bound of one topology and base share a
            # scale, at least 0.01 so exact panels read as zero
            top = max(1.08 * top, 0.01)
            for r in (0, 1):
                axes[2 * b + r][c].set_ylim(-0.03 * top, top)
        tag = "D" if dense else "R"
        per = "/".join(str(x) for x in sorted(counts))
        for r, side in enumerate(("lower", "upper")):
            axes[2 * b + r][0].set_ylabel(
                f"{tag} base ({per} per $m$)\nMAE, {side} bound",
                fontsize=7, color=mk.INK)
    h, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=6.5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(h))
    mk._save(fig, FIG, "class-nr")
    plt.close(fig)


SIZE_RUNS = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]


def fig_size(E, meta, solved, sub="dense", name="class-size"):
    """Appendix: MAE of the lower (top) and upper (bottom) bound against n,
    one column per synthetic topology of one subclass (``sub``: "dense" = D,
    "sparse" = R), one curve per method with 95% instance-bootstrap CI
    bands; each column its own scale. Written to figs_v2/<name>.pdf."""
    import matplotlib.pyplot as plt
    topos = list(TOPO.values())
    fig, axes = plt.subplots(2, len(topos), figsize=(6.8, 3.5), sharey="col")
    for c, cls in enumerate(topos):
        pts = collections.defaultdict(list)
        for k, m in meta.items():
            if k[1] == "ev0" and m.get("cls") == cls and m["sub"] == sub:
                pts[int(re.search(r"_n(\d+)_", os.path.basename(k[2]))
                        .group(1))].append(k)
        ns = sorted(pts)
        top = 0.0
        for r, side in enumerate(("lb", "ub")):
            ax = axes[r][c]
            for run in SIZE_RUNS:
                col, mark, ls = mk.STYLE[run]
                vals = [cell_stats(E, solved, pts[n], run) for n in ns]
                y = np.array([v[f"mae_{side}"] for v in vals])
                lo, hi = _ci_band(vals, side)
                ok = ~np.isnan(y)
                if not ok.any():
                    continue
                xs = np.array(ns)[ok]
                top = max(top, float(np.max(hi[ok])))
                ax.plot(xs, y[ok], color=col, marker=mark, linestyle=ls,
                        lw=1.4, ms=4, mec="white", mew=0.6, zorder=3,
                        label=mk.lab(run))
                ax.fill_between(xs, lo[ok], hi[ok], color=col, alpha=0.12, lw=0)
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 20, 50, 100])
            ax.set_xticklabels(["5", "10", "20", "50", "100"])
            ax.minorticks_off()
            mk._style_axes(ax)
            ax.tick_params(labelsize=6.5)
            if r == 0:
                ax.set_title(cls, fontsize=7.5, color=mk.INK)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("propositions $n$", fontsize=7, color=mk.INK)
        # at least 0.01 of range, so exact columns (trees: round-off at
        # 1e-7) read as zero instead of zooming into solver noise
        top = max(1.08 * top, 0.01)
        axes[0][c].set_ylim(-0.03 * top, top)
    axes[0][0].set_ylabel("MAE, lower bound", fontsize=7.5, color=mk.INK)
    axes[1][0].set_ylabel("MAE, upper bound", fontsize=7.5, color=mk.INK)
    h, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=6.5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.04), ncol=len(h))
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    mk._save(fig, FIG, name)
    plt.close(fig)


# ----------------------------------------------------------------------
# numbers quoted in the text (numbers_class.tex, prefix \cls)
# ----------------------------------------------------------------------
# Every result number of Section 5 and of Appendix sec-full-results is a
# macro written here, on the same instance keys as the tables, so the text
# follows the archive. Keys are letters only (write_numbers maps digits).

COMPILED = ["cve", "cve_eps_0.1", "ivbp", "cdve"]


def m2(x):
    """An MAE in prose: two decimals, three below 0.01."""
    if x != x:
        return "--"
    return f"{x:.3f}" if x < 0.0095 else f"{x:.2f}"


def rng(xs, f=m2):
    """'a--b' (or 'a' when both print alike) over the finite values. The
    dash is an \\mbox so the macro prints an en dash in text and in math
    mode alike (a bare -- in $...$ is two minus signs)."""
    xs = [x for x in xs if x == x]
    if not xs:
        return "\\mbox{--}"
    lo, hi = f(min(xs)), f(max(xs))
    return lo if lo == hi else f"{lo}\\mbox{{--}}{hi}"


def pc(x):
    return "--" if x != x else f"{100 * x:.0f}"


def _cols(meta, ev="ev0"):
    """{(group, sub): keys} of layout F."""
    return {(g, s): k for g, s, k in _layout_f_columns(meta, ev)}


def _rate(keys, run, solved):
    st_ = [solved.get((k, run)) for k in keys]
    st_ = [x for x in st_ if x is not None]
    return sum(x == "ok" for x in st_) / len(st_) if st_ else float("nan")


def _ref_widths(meta, ref_by_key, pred):
    """Widths of the certified reference intervals (both endpoints), no
    evidence, instances with ``pred(meta)``."""
    ws = []
    keys = dedupe([k for k, m in meta.items() if k[1] == "ev0"
                   and m.get("cls") and pred(m)], meta)
    for k in keys:
        r = ref_by_key.get(k)
        for a, (lo, hi) in (ar.certified_endpoints(r) or {}).items():
            iv = ar._interval(r, a)
            if lo and hi and iv:
                ws.append(iv[1] - iv[0])
    return ws


def cut_comparison_numbers(recs, meta):
    """Numerical prose from exactly the summaries used by the table/CSVs."""
    paired = {(r["cls"], r["variant"]): r for r in paired_cut_comparison(recs, meta)}
    dense = [(t, "D") for t in ("Trees", "Polytrees", "$k$-Trees", "DAGs")]
    apps = [("Realistic", s) for s in ("Emer.", "Health.", "Oper.")]
    real = [("Realistic", "BN")] + apps

    def rates(keys, method):
        return [paired[k][f"{method}_paired_rate"] for k in keys if k in paired]

    for tag, keys, method in (
            ("certevD", dense, "uncut"), ("certevDcut", dense, "cut"),
            ("certevDcutnok", [k for k in dense if k[0] != "$k$-Trees"], "cut"),
            ("certevkD", [("$k$-Trees", "D")], "uncut"),
            ("certevkDcut", [("$k$-Trees", "D")], "cut"),
            ("certevreal", real, "uncut"),
            ("certevBN", [("Realistic", "BN")], "uncut"),
            ("certevBNcut", [("Realistic", "BN")], "cut"),
            ("certevappscut", apps, "cut")):
        values = rates(keys, method)
        note(tag, rng(values, pc) if values else "--")
    for cls, tag in (("Trees", "tree"), ("Polytrees", "polytree")):
        row = paired.get((cls, "D"))
        if row:
            for field, suffix in (("matched_n", "n"), ("uncut_paired_complete", "uncut"),
                                  ("cut_paired_complete", "cut"),
                                  ("cut_unmatched", "cutonly")):
                note(f"paired{tag}{suffix}", f"{row[field]:,}")
    counts = collections.Counter()
    for row in cut_sensitivity(recs, meta):
        if row["evidence"] == "evid" and row["run"] == CUT_RUN:
            counts.update({k: v for k, v in row.items() if isinstance(v, int)})
    for tag, field in (("cutcertified", "numerically_certified"),
                       ("cutapplied", "applied"), ("cutnocut", "no_cut"),
                       ("cutunknown", "unknown"), ("cutbinding", "applied_binding"),
                       ("cutnonbinding", "applied_nonbinding"),
                       ("cutunknownbinding", "applied_unknown"),
                       ("cutindependentuncut", "with_independently_certified_uncut")):
        note(tag, f"{counts[field]:,}")
    total = counts["numerically_certified"]
    note("cutbindingpct", pc(counts["applied_binding"] / total) if total else "--")
    note("cutappliedpct", pc(counts["applied"] / total) if total else "--")


def prose_numbers(keep, E, meta, solved, ref_by_key):
    topo = ("Trees", "Polytrees", "$k$-Trees", "DAGs")
    c0, c1 = _cols(meta, "ev0"), _cols(meta, "evid")
    apps = ("Emer.", "Health.", "Oper.")
    real = ("BN",) + apps

    def cs(keys, run):
        return cell_stats(E, solved, keys, run)

    # --- instances: reference widths (R nearly vacuous, D informative)
    for tag, sub in (("R", "sparse"), ("D", "dense"), ("Dwide", "dense-wide")):
        ws = _ref_widths(meta, ref_by_key, lambda m, s=sub: m["cls"] in topo
                         and m.get("sub") == s)
        if ws:
            note(f"width{tag}med", f"{st.median(ws):.2f}")
            note(f"width{tag}geeight", pc(sum(w >= 0.8 for w in ws) / len(ws)))
    # --- consistency
    incons = {(b, i) for (b, i), v in ar.load_consistency(
        RESULTS_DIR).items() if v == "inconsistent"
        and b in ("chain_graph_tau", "cg_lp", "cg_nonconvex")}
    note("inconsapp", str(len({fingerprint(i) for _b, i in incons})))
    # --- CJT structure and SCIP numerics (every CJT (SCIP) run scored)
    cj = [r for r in keep if r["run"] == REF]
    for ev, tag in (("ev0", "evzero"), ("evid", "ev")):
        rs = [r for r in cj if (ar.evidence_level(r) == "ev0") == (ev == "ev0")]
        mode = collections.Counter((r.get("cjt_h3") or {}).get("mode")
                                   for r in rs)
        note(f"cjtruns{tag}", f"{len(rs):,}")
        note(f"cjtordered{tag}", f"{mode['ordered']:,}")
        note(f"cjtminfill{tag}", str(mode["min-fill"]))
        note(f"cjtrelaxed{tag}", str(sum(bool((r.get("cjt_h3") or {})
                                             .get("relaxed")) for r in rs)))
        note(f"cjtnotstruct{tag}", str(sum(not r.get("cjt_structurally_exact")
                                           for r in rs)))
        allst = sum(1 for r in rs if (r.get("cjt_atom_structural") or {})
                    and all(r["cjt_atom_structural"].values()))
        note(f"cjtallstructpct{tag}", pc(allst / len(rs)))
        sol = [s for r in rs for s in r.get("cjt_solves") or []]
        exc = sum(s.get("termination") == "exception" for s in sol)
        note(f"scipabort{tag}", f"{100 * exc / len(sol):.{1 if ev == 'evid' else 2}f}")
    # --- certification (Table cert)
    note("certDdag", pc(_rate(c0[("DAGs", "D")], REF, solved)))
    note("certBN", pc(_rate(c0[("Realistic", "BN")], REF, solved)))
    note("certapps", rng([_rate(c0[("Realistic", s)], REF, solved)
                          for s in apps], pc))
    note("certDall", "every" if all(_rate(c0[(t, "D")], REF, solved) == 1
                                    for t in topo[:3]) else "not every")
    cut_comparison_numbers(keep, meta)
    # --- cactus (Figure main)
    small = [b for b in mk.FR + mk.DENSE if "small" in b]
    sub = mk.subset(keep, ev="ev0", benches=small)
    note("cactussyn", str(len({r["instance"] for r in sub if r["run"] == REF})))
    for run, tag in ((REF, "cjt"), ("exact_scip", "exact"),
                     ("exact_scip_ord", "ord")):
        note(f"cactussyn{tag}", str(sum(r["run"] == run and r["status"] == "ok"
                                        for r in sub)))
    rk = matched_realistic_keys(meta, solved)
    note("cactusreal", str(len(rk)))
    for run, tag in ((REF, "cjt"), ("exact_scip", "exact"),
                     ("exact_scip_ord", "ord")):
        ran = [k for k in rk if (k, run) in solved]
        note(f"cactusreal{tag}", str(sum(solved[(k, run)] == "ok"
                                         for k in ran)))
        note(f"cactusreal{tag}ran", str(len(ran)))
    # --- treewidth sweeps and nonconvex chain graphs
    for b, pat, tag in (("ktree_sweep_fr_ar", r"_k(\d+)_", "ktree"),
                        ("dag_tw_sweep_fr_ar", r"_tw(\d+)_", "dag")):
        rs = [r for r in cj if r["benchmark"] == b
              and ar.evidence_level(r) == "ev0"]
        g = collections.defaultdict(list)
        for r in rs:
            g[int(re.search(pat, r["instance"]).group(1))].append(r)
        ok = [r for r in rs if r["status"] == "ok"]
        note(f"sweep{tag}n", str(len(rs)))
        note(f"sweep{tag}cert", str(len(ok)))
        # prose: "none", "all" or the count
        note(f"sweep{tag}certword", "none" if not ok else "all"
             if len(ok) == len(rs) else str(len(ok)))
        note(f"sweep{tag}per", str(len(next(iter(g.values())))))
        nl = [(r.get("nlp_stats") or {}).get("n_nonlinear") for r in rs]
        nl = [x for x in nl if x is not None]
        note(f"sweep{tag}nlmin", f"{min(nl):,}")
        note(f"sweep{tag}nlmax", f"{max(nl):,}")
        ks = sorted(g)
        note(f"sweep{tag}kmax", str(ks[-1]))
        for k_, t_ in ((ks[0], "first"), (ks[-1], "last")):
            okk = [r["total_time"] for r in g[k_] if r["status"] == "ok"]
            note(f"sweep{tag}time{t_}", _num(st.mean(okk)) if okk else "--")
    incons_all = {(b, i) for (b, i), v in ar.load_consistency(
        RESULTS_DIR).items() if v == "inconsistent"}
    nc = [r for r in cj if r["benchmark"] == "cg_nonconvex"
          and ar.evidence_level(r) == "ev0"
          and (r["benchmark"], r["instance"]) not in incons_all]
    ncok = [r for r in nc if r["status"] == "ok"]
    note("nonconvexn", str(len(nc)))
    note("nonconvexcert", str(len(ncok)))
    note("nonconvexnmax", str(max(r["num_vars"] for r in ncok)))
    note("nonconvexnlmax", f"{max(r['nlp_stats']['n_nonlinear'] for r in ncok):,}")
    rc = [r for r in cj if r["benchmark"] == "cg_random"
          and ar.evidence_level(r) == "ev0"]
    note("randomcgn", str(len(rc)))
    note("randomcgcert", pc(sum(r["status"] == "ok" for r in rc) / len(rc)))
    # --- accuracy without evidence (Table summary / var-*-ev0)
    def mae(g, s, run, side="all", cols=c0):
        return cs(cols[(g, s)], run)[f"mae_{side}"]
    note("ivbpkD", m2(mae("$k$-Trees", "D", "ivbp")))
    note("ivbpdagD", m2(mae("DAGs", "D", "ivbp")))
    note("arielkD", m2(mae("$k$-Trees", "D", "ariel")))
    note("arieldagD", m2(mae("DAGs", "D", "ariel")))
    note("compnrtp", rng([mae(t, "NR", r) for t in topo[:2]
                          for r in COMPILED]))
    note("compnrkd", rng([mae(t, "NR", r) for t in topo[2:]
                          for r in COMPILED]))
    lb = [mae("Realistic", s, r, "lb") for s in real for r in COMPILED]
    ub = [mae("Realistic", s, r, "ub") for s in apps for r in COMPILED]
    note("realcomplb", rng(lb))
    note("appcompub", rng(ub))
    ratio = [mae("Realistic", s, r, "ub") / mae("Realistic", s, r, "lb")
             for s in apps for r in COMPILED
             if mae("Realistic", s, r, "lb") == mae("Realistic", s, r, "lb")
             and mae("Realistic", s, r, "lb") > 0]
    note("appratio", rng(ratio, lambda x: f"{x:.1f}"))
    note("arielreal", rng([mae("Realistic", s, "ariel", side)
                           for s in real for side in ("lb", "ub")]))
    # --- accuracy under evidence
    def maev(g, s, run, side):
        return cs(c1[(g, s)], run)[f"mae_{side}"]
    note("evcompappslb", rng([maev("Realistic", s, r, "lb") for s in apps
                              for r in COMPILED]))
    note("evcompappsub", rng([maev("Realistic", s, r, "ub") for s in apps
                              for r in COMPILED]))
    note("evcomprealub", rng([maev("Realistic", "BN", r, "ub")
                              for r in COMPILED]))
    note("evcomprealalllb", rng([maev("Realistic", s, r, "lb") for s in real
                                 for r in COMPILED]))
    note("evarielappslb", rng([maev("Realistic", s, "ariel", "lb")
                               for s in apps]))
    note("evarielappsub", rng([maev("Realistic", s, "ariel", "ub")
                               for s in apps]))
    note("evarielreallb", rng([maev("Realistic", s, "ariel", "lb")
                               for s in real]))
    note("evarielrealub", rng([maev("Realistic", s, "ariel", "ub")
                               for s in real]))
    syn = [(t, v) for t in topo for v in ("R", "D", "NR")]
    note("evcvecdvesynRD", m2(max(maev(t, v, r, side) for t in topo
                                  for v in ("R", "D") for r in ("cve", "cdve")
                                  for side in ("lb", "ub"))))
    note("evcvecdvesynNR", m2(max(maev(t, "NR", r, side) for t in topo
                                  for r in ("cve", "cdve")
                                  for side in ("lb", "ub"))))
    note("evivbpdag", m2(max(maev("DAGs", v, "ivbp", side)
                             for v in ("R", "D", "NR")
                             for side in ("lb", "ub"))))
    note("evivbpkD", m2(max(maev("$k$-Trees", "D", "ivbp", side)
                            for side in ("lb", "ub"))))
    note("evarielsynlb", rng([maev(t, v, "ariel", "lb") for t, v in syn
                              if v != "R"]))
    note("evarielsynub", rng([maev(t, v, "ariel", "ub") for t, v in syn
                              if v != "R"]))
    note("evarielsynRlb", rng([maev(t, "R", "ariel", "lb") for t in topo]))
    # realistic panel of Figure evidence-main: upper bounds certified at K=3
    panels = evidence_panels(meta)
    if "real" in panels and "ev3" in panels["real"]:
        note("evrealthreeub", pc(coverage(
            ref_by_key, panels["real"]["ev3"], side="ub")))
    # --- Wilcoxon, ARIEL vs CVE, application domains (largest p)
    from scipy.stats import wilcoxon
    ps = []
    for s in apps:
        for side in ("lb", "ub"):
            d = []
            for k in c0[("Realistic", s)]:
                a, c = E.get((k, "ariel")), E.get((k, "cve"))
                if a and c and a[side] and c[side]:
                    d.append(sum(a[side]) / len(a[side])
                             - sum(c[side]) / len(c[side]))
            nz = [x for x in d if abs(x) > TIE_TOL]
            ps.append(wilcoxon(nz).pvalue)
    note("wilcoxappmaxp", _pexp(max(ps)))
    # --- CVE outer for D_LCN, by factorization
    out = collections.Counter()
    worst = collections.defaultdict(float)
    for k, ref in ref_by_key.items():
        rec = _REC.get((k, "cve"))
        if rec is None:
            continue
        fac = rec.get("cn_factorizing") is True
        ev = "evzero" if k[1] == "ev0" else "ev"
        evs = set(ref.get("evidence") or {})
        for a, (lo_ok, hi_ok) in (ar.certified_endpoints(ref) or {}).items():
            r_, c_ = ar._interval(ref, a), ar._interval(rec, a)
            if a in evs or r_ is None or c_ is None:
                continue
            for ok_, miss in ((lo_ok, c_[0] - r_[0]), (hi_ok, r_[1] - c_[1])):
                if not ok_:
                    continue
                out[(fac, ev, "n")] += 1
                if miss > 1e-4:
                    out[(fac, ev, "miss")] += 1
                    worst[fac] = max(worst[fac], miss)
    for fac, tag in ((True, "fac"), (False, "nonfac")):
        for ev in ("evzero", "ev"):
            note(f"cve{tag}{ev}n", f"{out[(fac, ev, 'n')]:,}")
            note(f"cve{tag}{ev}miss", f"{out[(fac, ev, 'miss')]:,}")
        note(f"cve{tag}worst", mk._sci(worst[fac]))
    note("cvenonfacevpct", pc(out[(False, "ev", "miss")]
                              / max(1, out[(False, "ev", "n")])))
    note("cvefacn", f"{out[(True, 'evzero', 'n')] + out[(True, 'ev', 'n')]:,}")
    note("cvefacmiss", f"{out[(True, 'evzero', 'miss')] + out[(True, 'ev', 'miss')]:,}")
    # --- synthetic per-topology findings (Tables class-*)
    def solved_frac(pred, run):
        ks = dedupe([k for k, m in meta.items() if k[1] == "ev0"
                     and m.get("cls") and pred(m)], meta)
        return _rate(ks, run, solved)
    note("cvektreesolved", pc(solved_frac(lambda m: m["cls"] == "$k$-Trees"
                                          and m["sub"] in ("sparse", "dense"),
                                          "cve")))
    note("cvedaglargesolved", pc(solved_frac(
        lambda m: m["cls"] == "DAGs" and m["sub"] in ("sparse", "dense")
        and m["size"] == "large", "cve")))
    note("cdvesyntheticsolved", pc(solved_frac(
        lambda m: m["cls"] in topo and m["sub"] in ("sparse", "dense"),
        "cdve")))
    # --- parameter sweeps (R + small D sets, no evidence)
    sw = dedupe([k for k, m in meta.items() if k[1] == "ev0"
                 and m.get("cls") in topo and (m["sub"] == "sparse" or (
                     m["sub"] == "dense" and m["size"] == "small"))], meta)
    note("sweepinst", str(len(sw)))
    for run, tag in (("cve", "cve"), ("cve_eps_0.01", "epsa"),
                     ("cve_eps_0.1", "epsb"), ("cve_eps_1", "epsc"),
                     ("cdve", "cdve"), ("cdve_r0", "cdverzero"),
                     ("ariel", "ariel"), ("ariel_it20", "arieltw"),
                     ("ariel_it50", "arielfi")):
        c = cs(sw, run)
        note(f"sw{tag}solved", str(c["solved"]))
        note(f"sw{tag}mae", f"{c['mae_all']:.3f}")
        note(f"sw{tag}outer", pc(c["outer"]))
        inner_strict = [ins and not out_ for k in sw if (k, run) in E
                        for ins, out_ in zip(E[(k, run)]["inner"],
                                             E[(k, run)]["outer"])]
        note(f"sw{tag}strict", pc(sum(inner_strict) / len(inner_strict))
             if inner_strict else "--")
        m_, _sd = mean_sd_time(sw, run, solved)
        note(f"sw{tag}time", _num(m_) if m_ == m_ else "--")
    # --- almost-realizable: ablation by kind and the m-curves
    abl = [k for k, m in meta.items() if k[1] == "ev0"
           and m.get("cls") == "Almost-realizable" and m.get("ablation")]
    kinds = collections.defaultdict(list)
    for k in abl:
        kinds[re.search(r"_(nr\d)_", os.path.basename(k[2])).group(1)].append(k)
    for kind, ks in kinds.items():
        c = cs(ks, "cve")
        note(f"abl{kind}mae", f"{c['mae_all']:.3f}")
        ratios = []
        for k in ks:
            ref, rec = ref_by_key.get(k), _REC.get((k, "cve"))
            if not ref or not rec:
                continue
            for a, (lo, hi) in (ar.certified_endpoints(ref) or {}).items():
                r_, c_ = ar._interval(ref, a), ar._interval(rec, a)
                if lo and hi and r_ and c_ and r_[1] - r_[0] > 1e-3:
                    ratios.append((c_[1] - c_[0]) / (r_[1] - r_[0]))
        note(f"abl{kind}width", f"{st.mean(ratios):.2f}")
    nr = _nr_curves(E, meta, solved)
    note("nrRcompmeight", rng([nr[(t, False, r, 8, s)] for t in topo
                               for r in ("cve", "cdve", "ivbp")
                               for s in ("lb", "ub")
                               if (t, False, r, 8, s) in nr]))
    note("nrDcompmsixteen", m2(max(nr[(t, True, r, 16, s)] for t in topo
                                   for r in ("cve", "cdve", "ivbp")
                                   for s in ("lb", "ub")
                                   if (t, True, r, 16, s) in nr
                                   and not (r == "ivbp"
                                            and t in ("$k$-Trees", "DAGs")))))
    for t, tag in (("$k$-Trees", "k"), ("DAGs", "dag")):
        note(f"nrDivbp{tag}zero", m2(max(nr.get((t, True, "ivbp", 0, s),
                                                float("nan"))
                                         for s in ("lb", "ub"))))
        note(f"nrDivbp{tag}sixteen", m2(max(nr.get((t, True, "ivbp", 16, s),
                                                   float("nan"))
                                            for s in ("lb", "ub"))))
    ar_all = [v for (t, d, r, mm, s), v in nr.items() if r == "ariel"
              and not (t == "$k$-Trees" and d)]
    note("nrarielmax", m2(max(ar_all)))
    note("nrarielkD", rng([v for (t, d, r, mm, s), v in nr.items()
                           if r == "ariel" and t == "$k$-Trees" and d]))
    ip_all = [v for (t, d, r, mm, s), v in nr.items() if r == "cjt_ipopt"
              and not (t == "Trees" and not d)]
    note("nripoptmax", m2(max(ip_all)))
    note("nripopttreeR", m2(max(v for (t, d, r, mm, s), v in nr.items()
                                if r == "cjt_ipopt" and t == "Trees"
                                and not d and mm == 8)))
    # --- BN-based networks and application families
    bn = {nm: dedupe([k for k, m in meta.items() if k[1] == "ev0"
                      and m.get("cls") == "BN-based (IJCAI 2023)"
                      and m["label"] == nm], meta) for nm in BN_ORDER}
    worst_bn = max(((max(cs(ks, r)["mae_lb"], cs(ks, r)["mae_ub"]), nm)
                    for nm, ks in bn.items() if ks for r in COMPILED),
                   key=lambda x: x[0])
    note("bncompmax", m2(worst_bn[0]))
    note("bncompmaxnet", worst_bn[1])
    note("bnarielmax", m2(max(max(cs(ks, "ariel")["mae_lb"],
                                  cs(ks, "ariel")["mae_ub"])
                              for ks in bn.values() if ks)))
    note("bntimeout", ", ".join(nm for nm, ks in bn.items() if ks
                                and solved.get((ks[0], REF)) != "ok"))
    fam = [k for k, m in meta.items() if k[1] == "ev0" and m.get("cls") in
           ("Emergency response", "Healthcare", "Operations")]
    groups = collections.defaultdict(list)
    for k in fam:
        groups[(meta[k]["label"], meta[k]["sub"])].append(k)
    groups = {g: dedupe(ks, meta) for g, ks in groups.items()}
    note("famcompub", rng([cs(ks, r)["mae_ub"] for ks in groups.values()
                           for r in ("cve", "cdve", "ivbp")]))
    note("famcomplb", rng([cs(ks, r)["mae_lb"] for ks in groups.values()
                           for r in ("cve", "cdve", "ivbp")]))
    fr = [cs(ks, r)["mae_ub"] / cs(ks, r)["mae_lb"] for ks in groups.values()
          for r in ("cve", "cdve", "ivbp") if cs(ks, r)["mae_lb"] > 0]
    note("famratio", rng(fr, lambda x: f"{x:.1f}"))
    note("famexactmax", m2(max(cs(ks, r)[f"mae_{s}"] for ks in groups.values()
                               for r in ("ariel", "cjt_ipopt")
                               for s in ("lb", "ub"))))
    # --- aligned (strong) evidence: CVE and IVBP are both exact there
    al = collections.defaultdict(dict)
    for r in keep:
        if ar.evidence_level(r).startswith("eva") and r["status"] == "ok":
            al[ar._instance_key(r)][r["run"]] = r
    diffs = collections.defaultdict(list)
    for k, d in al.items():
        if "cve" not in d:
            continue
        for a, mg in d["cve"]["marginals"].items():
            if a in (d["cve"].get("evidence") or {}):
                continue
            for run in ("ivbp", "cdve", "ariel"):
                o = (d.get(run) or {}).get("marginals", {}).get(a)
                if o:
                    diffs[run].append(max(abs(mg["lower"][1] - o["lower"][1]),
                                          abs(mg["upper"][1] - o["upper"][1])))
    note("alignedinst", str(sum("cve" in d for d in al.values())))
    note("alignedatoms", f"{len(diffs['ivbp']):,}")
    note("alignedivbp", mk._sci(max(diffs["ivbp"])))
    note("alignedcdven", f"{sum(x > 1e-4 for x in diffs['cdve']):,}")
    note("alignedcdvemax", m2(max(diffs["cdve"])))
    note("alignedarielmax", m2(max(diffs["ariel"])))


def _pexp(p):
    """A p-value as LaTeX: 10^{-k} rounded up to the next power of ten."""
    return f"10^{{{math.floor(math.log10(p)) + 1}}}" if p < 1e-3 \
        else f"{p:.3f}"


def _nr_curves(E, meta, solved):
    """{(base topology, dense, run, m, side): MAE} of Figure class-nr."""
    out = {}
    for base in TOPO.values():
        for dense in (False, True):
            sel = {k: m for k, m in meta.items() if k[1] == "ev0"
                   and m.get("cls") == "Almost-realizable"
                   and m["sub"] == base and m["dense"] == dense
                   and not m["ablation"]}
            for mm in sorted({m["m"] for m in sel.values()}):
                ks = dedupe([k for k, m in sel.items() if m["m"] == mm], meta)
                for run in NR_RUNS:
                    c = cell_stats(E, solved, ks, run)
                    for s in ("lb", "ub"):
                        if c[f"mae_{s}"] == c[f"mae_{s}"]:
                            out[(base, dense, run, mm, s)] = c[f"mae_{s}"]
    return out


_REC = {}


def paper_scope_numbers(keep, meta):
    """Diagnostics for exactly the class keys used in the paper's tables.

    Wider artifact diagnostics remain available, but must not supply aggregate
    counts for the paper's narrower experimental population.
    """
    keys = {k for ev in ("ev0", "evid")
            for _group, _sub, group_keys in _layout_f_columns(meta, ev)
            for k in group_keys}
    records = [r for r in keep if ar._instance_key(r) in keys]
    refs = {ar._instance_key(r): r for r in records if r["run"] == REF}
    cve = {ar._instance_key(r): r for r in records
           if r["run"] == "cve" and r["status"] == "ok"}
    audit = []
    for k, r in refs.items():
        audit.append(dict(benchmark=k[0], evidence_level=k[1], instance=k[2],
                          structural=r.get("cjt_structurally_exact"),
                          excluded_endpoints=len(r.get("reference_audit_excluded") or {})))
    ar.write_csv(audit, os.path.join(CSV, "paper_scope_audit.csv"))
    note("paperreferenceauditexcluded", str(sum(r["excluded_endpoints"] for r in audit)))
    note("paperreferenceauditinstances", str(sum(bool(r["excluded_endpoints"]) for r in audit)))
    for ev, tag in (("ev0", "evzero"), ("evid", "ev")):
        selected = [r for k, r in refs.items() if (k[1] == "ev0") == (ev == "ev0")]
        note(f"papercjtruns{tag}", f"{len(selected):,}")
        note(f"papercjtnotstruct{tag}", str(sum(
            not r.get("cjt_structurally_exact") for r in selected)))
        all_structural = sum(bool(r.get("cjt_atom_structural")) and
                             all(r["cjt_atom_structural"].values()) for r in selected)
        note(f"papercjtallstructpct{tag}", pc(all_structural / len(selected))
             if selected else "--")

    counts = collections.Counter()
    worst = collections.defaultdict(float)
    for k, ref in refs.items():
        rec = cve.get(k)
        if rec is None:
            continue
        factorizing = rec.get("cn_factorizing") is True
        ev = "evzero" if k[1] == "ev0" else "ev"
        observed = set(ref.get("evidence") or {})
        for atom, certified in (ar.certified_endpoints(ref) or {}).items():
            ri, ci = ar._interval(ref, atom), ar._interval(rec, atom)
            if atom in observed or ri is None or ci is None:
                continue
            for valid, miss in zip(certified, (ci[0] - ri[0], ri[1] - ci[1])):
                if valid:
                    counts[(factorizing, ev, "n")] += 1
                    if miss > 1e-4:
                        counts[(factorizing, ev, "miss")] += 1
                        worst[factorizing] = max(worst[factorizing], miss)
    for fac, tag in ((True, "fac"), (False, "nonfac")):
        for ev in ("evzero", "ev"):
            for stat in ("n", "miss"):
                note(f"papercve{tag}{ev}{stat}", f"{counts[(fac, ev, stat)]:,}")
        note(f"papercve{tag}worst", mk._sci(worst[fac]))
    note("papercvenonfacevpct", pc(counts[(False, "ev", "miss")] /
                                  max(1, counts[(False, "ev", "n")])))
    for stat in ("n", "miss"):
        note(f"papercvefac{stat}", f"{sum(counts[(True, ev, stat)] for ev in ('evzero', 'ev')):,}")

    # Reuse the independent joint comparison on this same population.
    start = len(mk.NUMBERS)
    try:
        mk.exact_agreement(records)
        for name, value in mk.NUMBERS[start:]:
            note("paper" + name, value)
    finally:
        del mk.NUMBERS[start:]


def main(argv=None):
    global OUT, FIG, CSV, RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=os.path.join(REPO, "results"))
    parser.add_argument("--output-dir", default=HERE)
    args = parser.parse_args(argv)
    RESULTS_DIR = os.path.abspath(args.results_dir)
    output_dir = os.path.abspath(args.output_dir)
    OUT, FIG = os.path.join(output_dir, "outputs_v2"), os.path.join(output_dir, "figs_v2")
    CSV = os.path.join(OUT, "csv")
    NUMBERS.clear()
    import matplotlib
    matplotlib.use("Agg")
    for d in (OUT, FIG, CSV):
        os.makedirs(d, exist_ok=True)
    _recs, keep, _cons = mk.load(RESULTS_DIR)
    E, meta, solved = collect(keep)
    ref_by_key = {}
    for r in keep:
        if r["run"] == REF:
            ref_by_key[ar._instance_key(r)] = r
    print(f"{len(meta)} attempted/planned instance-levels")
    _REC.clear()
    _REC.update({(ar._instance_key(r), r["run"]): r for r in keep
                 if r["status"] == "ok"})
    population_rows, common_rows, cut_rows = analysis_audits(E, meta, solved, keep)
    fixed_rows = fixed_evidence_support(E, meta)
    for name, rows in (("population_audit", population_rows),
                       ("common_support", common_rows), ("cut_sensitivity", cut_rows)):
        ar.write_csv(rows, os.path.join(CSV, name + ".csv"))
    ar.write_csv(fixed_rows, os.path.join(CSV, "fixed_evidence_support.csv"))
    table_support_sensitivity(common_rows, fixed_rows,
                              os.path.join(OUT, "class-support-sensitivity.tex"))
    ar.write_csv(paired_cut_comparison(keep, meta),
                 os.path.join(CSV, "paired_cut_comparison.csv"))

    # appendix: one table per variant (R, D, NR, realistic) and evidence
    for ev, tag in (("ev0", "ev0"), ("evid", "ev")):
        for variant in ("R", "D", "NR", "real"):
            table_variant(E, meta, solved, ref_by_key, variant, ev,
                          os.path.join(OUT, f"class-var-{variant.lower()}-{tag}.tex"))
    # main text (layout F): overall MAE; appendix: time +- sd
    table_summary(E, meta, solved, ref_by_key,
                  os.path.join(OUT, "class-summary.tex"))
    summary_numbers(E, meta, solved, ref_by_key)
    table_by_method_mae(E, meta, solved, ref_by_key,
                        os.path.join(OUT, "class-bymethod-mae.tex"))
    table_instances(meta, ref_by_key, os.path.join(OUT, "class-instances.tex"))
    # appendix, portrait: one panel per pair of column groups
    for tag, groups in (("a", ("Trees", "Polytrees")),
                        ("b", ("$k$-Trees", "DAGs")), ("c", ("Realistic",))):
        table_by_method_time(meta, solved,
                             os.path.join(OUT, f"class-time-sd-{tag}.tex"),
                             sd=True, groups=groups)
    table_cert(keep, meta, solved)
    table_engines(keep, meta, solved, os.path.join(OUT, "class-engines"))

    def keys(pred, ev="ev0"):
        return dedupe([k for k, m in meta.items()
                       if m.get("cls") and ((k[1] == "ev0") == (ev == "ev0"))
                       and pred(m, k)], meta)

    # synthetic classes: one table each, density x size sub-blocks
    for topo, cls in TOPO.items():
        rows = []
        for dens, dname in (("sparse", "R"), ("dense", "D")):
            for size in ("small", "large"):
                rows.append((f"{dname}, {size} ($n\\le10$)" if size == "small"
                             else f"{dname}, {size} ($n\\le100$)",
                             keys(lambda m, k: m["cls"] == cls and
                                  m["sub"] == dens and m["size"] == size)))
        table_full(E, meta, solved, rows,
                   os.path.join(OUT, f"class-{topo}.tex"), ref_by_key)
    fig_size(E, meta, solved)                      # D (Figure class-size)
    fig_size(E, meta, solved, "sparse", "class-size-r")   # R counterpart
    # almost-realizable: MAE against m (replaces the former table)
    fig_nr(E, meta, solved)
    # realistic per-instance-group tables
    bn = [(nm, keys(lambda m, k, nm=nm: m["cls"] == "BN-based (IJCAI 2023)"
                    and m["label"] == nm)) for nm in BN_ORDER]
    table_bn(E, meta, solved, ref_by_key, bn, os.path.join(OUT, "class-bn"))
    table_apps(E, meta, solved, keys, os.path.join(OUT, "class-apps.tex"))
    table_stats(E, meta, solved)
    table_stats(E, meta, solved, ev="evid")
    fig_cactus(keep, meta, solved, ref_by_key)
    fig_cactus_cjt(meta, solved)
    fig_evidence(E, meta, solved, ref_by_key)
    fig_evidence_main(E, meta, solved, ref_by_key)
    prose_numbers(keep, E, meta, solved, ref_by_key)
    paper_scope_numbers(keep, meta)
    write_numbers()
    print("class tables ->", OUT)


if __name__ == "__main__":
    main()
