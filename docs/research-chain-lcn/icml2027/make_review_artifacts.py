"""Audit-filtered task counts and paired conditional interval informativeness.

Uses the same validated frozen records and population functions as the paper.
No inference is run. Reproduce after make_class_artifacts.py.
"""
import collections
import json
import math
from pathlib import Path
import re
import statistics as st

import make_class_artifacts as mc

ar, mk = mc.ar, mc.mk
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_v2"
CSV = OUT / "csv"


def model_dimensions(instance):
    """Read dimensions from the filename, never k78/k910 directory labels."""
    name = Path(instance).name
    return int(re.search(r"_k(\d+)_", name)[1]), int(re.search(r"_n(\d+)_", name)[1])


def full_reference(rec):
    """Every requested endpoint is a surviving uncut numerical reference."""
    if not rec or rec.get("status") != "ok" or ar.output_validation_errors(rec):
        return False
    atoms = ar.requested_atoms(rec)
    cert = ar.certified_endpoints(rec)
    return bool(atoms) and cert is not None and all(
        ar._interval(rec, a) is not None and all(cert.get(a, (False, False)))
        for a in atoms)


def audit_counts(keep, meta, solved):
    refs = {ar._instance_key(r): r for r in keep if r["run"] == mc.REF}
    small = [b for b in mk.FR + mk.DENSE if "small" in b]
    populations = [("Small synthetic (Fig. 2)", [k for k in meta
                    if k[0] in small and k[1] == "ev0"]),
                   ("Small realistic (Fig. 2)", mc.matched_realistic_keys(meta, solved))]
    for title, groups in mc.CJT_COVER_GROUPS:
        union = {}
        for _lab, pred in groups:
            keys = mc.dedupe([k for k, m in meta.items() if k[1] == "ev0" and pred(m)], meta)
            for k in keys:
                union.setdefault(mc.fingerprint(k[2]), k)
        populations.append((title + " (Fig. 3)", list(union.values())))
    populations.append(("All conditional class tasks", sorted({k
        for _group, _sub, ks in mc._layout_f_columns(meta, "evid") for k in ks})))
    rows = []
    for label, keys in populations:
        completed = [refs[k] for k in keys if k in refs and refs[k]["status"] == "ok"]
        retained = [r for r in completed if full_reference(r)]
        before_audit = [r for r in completed if full_reference(dict(r, reference_audit_excluded={}))]
        rows.append(dict(population=label, attempted=len(keys), solver_completed=len(completed),
                         eligible_before_audit=len(before_audit), reference_eligible=len(retained),
                         audit_removed_tasks=len(before_audit)-len(retained)))
    return rows


def interval_support(keep, keys, runs):
    """Same complete query intervals for every method; both reference ends survive."""
    records = {(ar._instance_key(r), r["run"]): r for r in keep}
    values = []
    for k in keys:
        ref = records.get((k, mc.REF))
        if ref is None:
            continue
        cert = ar.certified_endpoints(ref) or {}
        candidates = [records.get((k, run)) for run in runs]
        if any(r is None or r.get("status") != "ok" or ar.output_validation_errors(r)
               for r in candidates):
            continue
        for atom in sorted(ar.requested_atoms(ref)):
            rv = ar._interval(ref, atom)
            av = [ar._interval(r, atom) for r in candidates]
            if not all(cert.get(atom, (False, False))) or rv is None or any(v is None for v in av):
                continue
            values.append((k, atom, rv, dict(zip(runs, av))))
    return values


def informativeness(keep, meta):
    rows = []
    groups = [("Dense synthetic", [k for k, m in meta.items() if k[1] != "ev0"
                    and m.get("cls") in mc.TOPO.values() and m.get("sub") == "dense"]),
              ("Almost-realizable", mc.main_class_keys(meta, "Almost-realizable", "evid"))]
    groups += [(label, mc.main_class_keys(meta, label, "evid")) for label in mc.F_REALISTIC]
    for label, keys in groups:
        values = interval_support(keep, keys, mc.AUDIT_RUNS)
        nbase = len({ar.bootstrap_cluster_key(k) for k, _a, _r, _v in values})
        for run in mc.AUDIT_RUNS:
            widths = [v[run][1]-v[run][0] for _k, _a, _r, v in values]
            rows.append(dict(population=label, run=run, population_tasks=len(keys),
                matched_queries=len(values), matched_tasks=len({k for k, *_ in values}),
                matched_base_models=nbase,
                reference_mean_width=st.mean(r[1]-r[0] for _k, _a, r, _v in values) if values else math.nan,
                mean_width=st.mean(widths) if widths else math.nan,
                width_ge_09=sum(w >= .9 for w in widths)/len(widths) if widths else math.nan,
                mae_lower=st.mean(abs(v[run][0]-r[0]) for _k, _a, r, v in values) if values else math.nan,
                mae_upper=st.mean(abs(v[run][1]-r[1]) for _k, _a, r, v in values) if values else math.nan))
    return rows


def tables(audit, widths):
    numbers = {}
    for tag, row in zip(("smallsyn", "smallreal", "allsyn", "allreal", "conditional"), audit):
        numbers[tag] = f"{row['reference_eligible']}/{row['attempted']}"
    emergency = next(r for r in widths if r["population"] == "Emergency response" and r["run"] == "cve")
    for key, field in (("emergencywidth", "mean_width"), ("emergencyreferencewidth", "reference_mean_width"),
                       ("emergencyupper", "mae_upper")):
        numbers[key] = f"{emergency[field]:.3f}"
    for population, tag in (("Dense synthetic", "dense"), ("Almost-realizable", "nr")):
        row = next(r for r in widths if r["population"] == population and r["run"] == "cve")
        numbers[tag + "referencewidth"] = f"{row['reference_mean_width']:.3f}"
        numbers[tag + "widepct"] = f"{100*row['width_ge_09']:.1f}"
    (OUT / "numbers_review.tex").write_text("% generated by make_review_artifacts.py\n" + "".join(
        f"\\newcommand{{\\review{key}}}{{{value}}}\n" for key, value in numbers.items()))
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Population & Tasks & Completed & Eligible & Removed \\", r"\midrule"]
    for r in audit:
        lines.append(f"{r['population']} & {r['attempted']} & {r['solver_completed']} & "
                     f"{r['reference_eligible']} & {r['audit_removed_tasks']}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "class-audited-completion.tex").write_text("\n".join(lines)+"\n")
    for tag, selected in (("all", widths),):
        lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
                 r"Method & Lower MAE & Upper MAE & Mean width & Width $\ge0.9$ (\%) \\"]
        for r in selected:
            if r["run"] == mc.AUDIT_RUNS[0]:
                label = r["population"].replace("BN-based (IJCAI 2023)", "BN-derived")
                lines += [r"\midrule", r"\multicolumn{5}{@{}l}{" + label +
                          f": {r['matched_queries']} queries, {r['matched_base_models']} base models; "
                          f"reference mean width {r['reference_mean_width']:.3f}" + r"} \\"]
            lines.append(mc.SHORT[r["run"]] + " & " + " & ".join(
                f"{r[f]:.3f}" for f in ("mae_lower", "mae_upper", "mean_width")) +
                         f" & {100*r['width_ge_09']:.1f}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / f"class-interval-width-{tag}.tex").write_text("\n".join(lines)+"\n")


def current_tables():
    records = [json.loads(p.read_text()) for p in (HERE / "data/current_checks").glob("*.json")
               if p.name != "environment.json"]
    by = {(r["instance"], r["mode"]): r for r in records if r["kind"] == "compile"}
    rows = []
    for (instance, mode), direct in sorted(by.items()):
        if mode != "direct":
            continue
        generic = by.get((instance, "generic"), {})
        k, n = model_dimensions(instance)
        diff = None
        if direct.get("bounds") and generic.get("bounds"):
            d, g = direct["bounds"], generic["bounds"]
            if [v[:2] for v in d] != [v[:2] for v in g]:
                raise ValueError("compiler row identities differ")
            diff = max(abs(a-b) for x, y in zip(d, g) for a, b in zip(x[2:], y[2:]))
        rows.append(dict(n=n, k=k, parse=direct.get("parse_time"),
            direct=direct.get("compile_time"), generic=generic.get("compile_time"),
            direct_status=direct.get("status"), generic_status=generic.get("status"), max_difference=diff))
    rows.sort(key=lambda r: (r["k"], r["n"]))
    ar.write_csv(rows, str(CSV / "current_compilation.csv"))
    lines = [r"\begin{tabular}{@{}rrrrrl@{}}", r"\toprule",
             r"$w$ & $n$ & Parsing (s) & Direct (s) & LP (s) & Max. row difference \\", r"\midrule"]
    for r in rows:
        def f(key):
            return f"{r[key]:.3f}" if r[key] is not None else "--"
        lp = f("generic") if r["generic_status"] == "ok" else "Timeout" if r["generic_status"] == "timeout" else "error"
        lines.append(f"{r['k']} & {r['n']} & {f('parse')} & {f('direct')} & {lp} & " +
                     (f"{r['max_difference']:.1e}" if r['max_difference'] is not None else "--") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "current-compilation.tex").write_text("\n".join(lines)+"\n")
    inf = [r for r in records if r["kind"] == "inference"]
    fields = ("instance", "mode", "evidence_level", "run", "status", "compilation_method",
              "build_time", "compile_time", "enumeration_time", "run_time", "total_time",
              "error", "input_sha256")
    ar.write_csv([{k: r.get(k) for k in fields} for r in inf],
                 str(CSV / "current_inference.csv"))
    width_records = [r for r in inf if "sweep" in r["instance"]]
    lines = [r"\begin{tabular}{@{}rrlrrlrr@{}}", r"\toprule",
             r"& & \multicolumn{3}{c}{IVBP} & \multicolumn{3}{c}{CDVE} \\",
             r"$w$ & $n$ & Status & Build (s) & Infer (s) & Status & Build (s) & Infer (s) \\", r"\midrule"]
    indexed = {(r["instance"], r["mode"]): r for r in width_records}
    instances = sorted({r["instance"] for r in width_records}, key=model_dimensions)
    for instance in instances:
        parts = [str(v) for v in model_dimensions(instance)]
        for mode in ("ivbp", "cdve"):
            r = indexed.get((instance, mode), {})
            parts += [r.get("status", "pending")]
            parts += [f"{r[f]:.3f}" if r.get("status") == "ok" and r.get(f) is not None else "--"
                      for f in ("build_time", "run_time")]
        lines.append(" & ".join(parts) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "current-width-inference.tex").write_text("\n".join(lines)+"\n")
    core = [r for r in inf if "sweep" not in r["instance"]]
    refs = {(r["instance"], r["evidence_level"]): r for r in core if r["mode"] == "cjt"}
    summary = []
    for level in ("ev0", "ev1"):
        for mode in ("cjt", "cve", "ivbp", "cdve"):
            rs = [r for r in core if r["mode"] == mode and r["evidence_level"] == level]
            ok = [r for r in rs if r.get("status") == "ok" and not ar.output_validation_errors(r)]
            errors = []
            for r in ok:
                ref = refs.get((r["instance"], level), {})
                cert = ar.certified_endpoints(ref) or {}
                for atom in ar.requested_atoms(ref):
                    rv, av = ar._interval(ref, atom), ar._interval(r, atom)
                    if rv is not None and av is not None:
                        errors += [abs(a-b) for a,b,c in zip(av, rv, cert.get(atom, (False, False))) if c]
            summary.append(dict(evidence=level, method=mode, attempted=len(rs), completed=len(ok),
                build=st.median(r["build_time"] for r in ok) if ok else None,
                inference=st.median(r["run_time"] for r in ok) if ok else None,
                scored_endpoints=len(errors), mae=st.mean(errors) if errors else None))
    ar.write_csv(summary, str(CSV / "current_inference_summary.csv"))
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Evidence & Method & Done & Build (s) & Infer (s) & Endpoints & MAE \\", r"\midrule"]
    for r in summary:
        parts = [r["evidence"].replace("ev", ""), "CJT (SCIP)" if r["method"] == "cjt" else r["method"].upper(),
                 f"{r['completed']}/{r['attempted']}"]
        parts += [f"{r[f]:.3f}" if r[f] is not None else "--" for f in ("build", "inference")]
        parts += [str(r["scored_endpoints"]) if r["method"] != "cjt" else "--",
                  f"{r['mae']:.3g}" if r["mae"] is not None and r["method"] != "cjt" else "--"]
        lines.append(" & ".join(parts) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "current-inference.tex").write_text("\n".join(lines)+"\n")


def main():
    _all, keep, _cons = mk.load(mc.RESULTS_DIR)
    _errors, meta, solved = mc.collect(keep)
    audit, widths = audit_counts(keep, meta, solved), informativeness(keep, meta)
    ar.write_csv(audit, str(CSV / "audited_completion.csv"))
    ar.write_csv(widths, str(CSV / "interval_informativeness.csv"))
    tables(audit, widths)
    current_tables()
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
