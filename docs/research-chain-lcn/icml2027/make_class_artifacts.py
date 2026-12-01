"""Class-based tables and figures of the revision experiments (PRESENTATION_PLAN.md).

    /proj/guardian/radu/envs/lcn/bin/python \
        docs/research-chain-lcn/icml2027/make_class_artifacts.py

Writes outputs_v2/class-*.tex, figs_v2/class-*.pdf (+ png/ previews) and
outputs_v2/csv/class_*.csv, plus outputs_v2/numbers_class.tex (macros).

Per (problem class, method) it reports the MAE of the LOWER and of the UPPER
bound separately, each with a 95% confidence interval by instance-level
bootstrap (atoms of one instance are correlated, so instances are
resampled), on the certified, structurally exact endpoints of the CJT (SCIP)
reference -- also from reference runs that timed out. Scored runs need an ok
record; inconsistent instances are dropped (as in make_artifacts.py).
"""
import collections
import math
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

# ----------------------------------------------------------------------
# problem classes
# ----------------------------------------------------------------------

TOPO = {"tree": "Trees", "polytree": "Polytrees", "ktree": "3-Trees",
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
SYNTH_MAIN = ["Trees", "Polytrees", "3-Trees", "DAGs", "Almost-realizable"]

_header_cache = {}
_fp_cache = {}
# Preference when the same LCN appears in several sets (kept representative).
SET_PREF = ["chain_graph_tau", "cg_lp", "cg_nonconvex", "chain_graph", "real",
            "prior_work", "cg_court", "cg_random", "compound_examples"]


def fingerprint(path):
    """Numeric fingerprint of an instance (its sentence bounds, atom names
    stripped). Equal fingerprints = the same LCN up to renaming: the
    generator's Wildfire Evacuation instances are isomorphic copies of its
    Alarm Cascade ones, and many cg_lp instances also appear in
    chain_graph_tau; such duplicates are counted once (dedupe)."""
    if path not in _fp_cache:
        import hashlib
        p = path if os.path.isabs(path) else os.path.join(REPO, path)
        try:
            lines = [ln for ln in open(p) if ln.strip()
                     and not ln.startswith("#")]
        except OSError:
            lines = [path]
        sk = ";".join(" ".join(re.findall(
            r"(?<![A-Za-z_])\d+\.\d+|(?<![A-Za-z_\d])[01](?![\d.])",
            ln.split(":", 1)[-1])) for ln in lines)
        _fp_cache[path] = hashlib.md5(sk.encode()).hexdigest()
    return _fp_cache[path]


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
        base_topo = "Trees" if b.startswith("nr_tree") else "DAGs"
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

def collect(recs):
    """Per (instance key, run): lists of lower / upper errors on certified
    reference endpoints, plus outer/inner flags; and solved counters.
    Returns (E, meta, solved): E[(key, run)] = dict(lb, ub, outer, inner,
    time); meta[key] = classify() of the instance; solved[(key, run)] =
    status."""
    by = collections.defaultdict(dict)
    for r in recs:
        k = ar._instance_key(r)
        if r["run"] == REF:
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
        ref = d.get(REF)
        if ref is None:
            continue
        meta[k] = classify(ref)
        ev = set(ref.get("evidence") or {})
        cand = {n: x for n, x in d.items() if n not in (REF, "_all")}
        cand[ar.VACUOUS] = {"run": ar.VACUOUS, "marginals": {
            a: {"lower": [0.0, 0.0], "upper": [1.0, 1.0]}
            for a in ref.get("marginals", {})}}
        for run, rec in cand.items():
            e = {"lb": [], "ub": [], "outer": [], "inner": [],
                 "time": rec.get("total_time")}
            for a in ref.get("marginals", {}):
                if a in ev:
                    continue
                r_, a_ = ar._interval(ref, a), ar._interval(rec, a)
                if r_ is None or a_ is None:
                    continue
                lo_ok, hi_ok = ar._cert(ref, a)
                if lo_ok:
                    e["lb"].append(abs(r_[0] - a_[0]))
                if hi_ok:
                    e["ub"].append(abs(a_[1] - r_[1]))
                if lo_ok and hi_ok:
                    e["outer"].append(a_[0] <= r_[0] + 1e-4 and
                                      a_[1] >= r_[1] - 1e-4)
                    e["inner"].append(a_[0] >= r_[0] - 1e-4 and
                                      a_[1] <= r_[1] + 1e-4)
            E[(k, run)] = e
            if run == ar.VACUOUS:
                solved[(k, run)] = "ok"
    return E, meta, solved


def _boot(groups, seed=0):
    """Pooled mean of a list of per-instance error lists and the half-width
    of its 95% instance-bootstrap CI; (nan, nan) if empty."""
    groups = [g for g in groups if g]
    if not groups:
        return float("nan"), float("nan"), float("nan")
    s = np.array([sum(g) for g in groups], dtype=float)
    c = np.array([len(g) for g in groups], dtype=float)
    mean = s.sum() / c.sum()
    sd = float(np.std(np.concatenate([np.asarray(g, float) for g in groups])))
    if len(groups) < 2:
        return mean, float("nan"), sd
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    bm = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return mean, 0.5 * (hi - lo), sd


def cell_stats(E, solved, keys, run):
    """Aggregate of one (set of instances, method)."""
    lbs = [E[(k, run)]["lb"] for k in keys if (k, run) in E]
    ubs = [E[(k, run)]["ub"] for k in keys if (k, run) in E]
    outs = [x for k in keys if (k, run) in E for x in E[(k, run)]["outer"]]
    ins = [x for k in keys if (k, run) in E for x in E[(k, run)]["inner"]]
    st_ = [solved.get((k, run)) for k in keys]
    st_ = [s for s in st_ if s is not None]
    ml, cl, sl = _boot(lbs)
    mu, cu, su = _boot(ubs)
    allerr = [x for g in lbs + ubs for x in g]
    times = [E[(k, run)]["time"] for k in keys if (k, run) in E
             and E[(k, run)]["time"] is not None]
    return {"mae_lb": ml, "ci_lb": cl, "sd_lb": sl, "mae_ub": mu,
            "ci_ub": cu, "sd_ub": su,
            "max": max(allerr) if allerr else float("nan"),
            "outer": (sum(outs) / len(outs)) if outs else float("nan"),
            "inner": (sum(ins) / len(ins)) if ins else float("nan"),
            "solved": sum(s == "ok" for s in st_), "runs": len(st_),
            "n_inst": sum(1 for k in keys if (k, run) in E),
            "time": st.median(times) if times else float("nan")}


def coverage(recs_ref, keys):
    ce = ne = 0
    for k in keys:
        r = recs_ref.get(k)
        if r is None:
            continue
        ev = set(r.get("evidence") or {})
        for a, (lo, hi) in (ar.certified_endpoints(r) or {}).items():
            if a not in ev:
                ce += int(lo) + int(hi)
                ne += 2
    return ce / ne if ne else float("nan")


# ----------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------

SHORT = {"cjt_ipopt": "CJT$_\\mathrm{ip}$", "exact_ipopt": "Joint$_\\mathrm{ip}$",
         "ariel": "ARIEL", "cve": "CVE", "cve_eps_0.1": "CVE$_\\varepsilon$",
         "ivbp": "IVBP", "cdve": "CDVE", "l2u": "L2U", "cnmc": "CN-MC",
         ar.VACUOUS: "vacuous $[0,1]$", "cjt_couenne": "CJT$_\\mathrm{Cou}$"}
MAIN_RUNS = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]
ALL_RUNS = ["cjt_ipopt", "exact_ipopt", "ariel", "cve", "cve_eps_0.1", "ivbp",
            "cdve", "l2u", "cnmc", ar.VACUOUS]


def fmt(mean, ci, solved=None, runs=None):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    s = f"{mean:.3f}"
    if ci is not None and not math.isnan(ci):
        s += f"$_{{\\pm{ci:.3f}}}$"
    if runs and solved is not None and solved < 0.995 * runs:
        s += f"$^{{{100 * solved / runs:.0f}}}$"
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

def main_class_keys(meta, cls):
    """Instance keys of a main-text class (no evidence)."""
    out = []
    for k, m in meta.items():
        if k[1] != "ev0" or m.get("cls") != cls:
            continue
        if cls in TOPO.values() and m["sub"] != "dense":
            continue
        if cls in ("Emergency response", "Healthcare", "Operations") \
                and m["sub"] == "DAG reading":
            continue
        out.append(k)
    return dedupe(out, meta)


def table_main(E, meta, solved, ref_by_key):
    """Main Table 1: MAE lower / upper (+-95% CI) per class and method."""
    hdr = ["class", "inst.", "ref.\\%"]
    groups = [("", 0)]
    for run in MAIN_RUNS + [ar.VACUOUS]:
        hdr += ["lower", "upper"]
    body, csvrows = [], []
    sections = [("Synthetic, dense", SYNTH_MAIN), ("Realistic", REALISTIC_MAIN)]
    for title, classes in sections:
        body.append([f"\\multicolumn{{{len(hdr)}}}{{l}}{{\\emph{{{title}}}}}"])
        for cls in classes:
            keys = main_class_keys(meta, cls)
            if not keys:
                continue
            line = [cls, str(len(keys)), pct(coverage(ref_by_key, keys))]
            for run in MAIN_RUNS + [ar.VACUOUS]:
                c = cell_stats(E, solved, keys, run)
                line += [fmt(c["mae_lb"], c["ci_lb"], c["solved"], c["runs"]),
                         fmt(c["mae_ub"], c["ci_ub"])]
                csvrows.append(dict(cls=cls, run=run, **c))
                tag = re.sub(r"[^a-z]", "", cls.lower())[:12]
                note(f"main{tag}{run.replace('_', '')}lb", f"{c['mae_lb']:.3f}"
                     if not math.isnan(c["mae_lb"]) else "--")
                note(f"main{tag}{run.replace('_', '')}ub", f"{c['mae_ub']:.3f}"
                     if not math.isnan(c["mae_ub"]) else "--")
            body.append(line)
    ar.write_csv(csvrows, os.path.join(CSV, "class_main.csv"))
    _tabular(os.path.join(OUT, "class-main.tex"), "lrr" + "rr" * 6, hdr, body,
             [("", 3)] + [(SHORT[r], 2) for r in MAIN_RUNS + [ar.VACUOUS]])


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


def table_cert(recs, meta):
    """Main Table 2: certification per class."""
    by_key = collections.defaultdict(dict)
    for r in recs:
        by_key[ar._instance_key(r)][r["run"]] = r

    def rate(keys, run):
        rs = [by_key[k][run] for k in keys if run in by_key[k]]
        if not rs:
            return float("nan"), 0
        return sum(r["status"] == "ok" for r in rs) / len(rs), len(rs)

    allmeta = {}
    for k, d in by_key.items():
        r = next(iter(d.values()))
        allmeta[k] = classify(r)
    body = []
    for title, classes in (("Synthetic, dense", SYNTH_MAIN),
                           ("Realistic", REALISTIC_MAIN)):
        body.append([f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}"])
        for cls in classes:
            def keys_of(ev):
                return dedupe([k for k, m in allmeta.items()
                               if m.get("cls") == cls
                               and ((k[1] == "ev0") == (ev == "ev0"))
                               and not (cls in TOPO.values()
                                        and m["sub"] != "dense")
                               and not (cls in DOMAIN.values()
                                        and m["sub"] == "DAG reading")],
                              allmeta)
            k0, k1 = keys_of("ev0"), keys_of("evid")
            a, n0 = rate(k0, REF)
            b, n1 = rate(k1, REF)
            c, _ = rate(k1, "cjt_scip_cut")
            j, nj = rate(k0, "exact_scip")
            body.append([cls, f"{pct(a)}" if n0 else "--",
                         f"{pct(b)}" if n1 else "--",
                         f"{pct(c)}" if n1 else "--",
                         f"{pct(j)}" if nj else "--", str(n0)])
            tag = re.sub(r"[^a-z]", "", cls.lower())[:12]
            note(f"cert{tag}", pct(a))
            note(f"certev{tag}", pct(b))
            note(f"certcut{tag}", pct(c))
    _tabular(os.path.join(OUT, "class-cert.tex"), "lrrrrr",
             ["class", "no ev.", "evidence", "ev.+cut", "joint", "inst."],
             body, [("", 1), ("CJT (SCIP)", 3), ("$2^n$", 1), ("", 1)])


def table_full(E, meta, solved, rows, path, runs=ALL_RUNS):
    """Appendix accuracy table: rows = [(row label, keys)], one block of
    methods per row label."""
    body, csvrows = [], []
    for label, keys in rows:
        if not keys:
            continue
        body.append([f"\\multicolumn{{8}}{{l}}{{\\emph{{{label}}} "
                     f"({len(keys)} inst.)}}"])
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
                         mk.ftime(c["time"]) if run != ar.VACUOUS else "--"])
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


def table_stats(E, meta, solved):
    """Per realistic class: paired Wilcoxon of per-instance MAE, ARIEL
    against CVE, lower and upper separately (instances both solved)."""
    from scipy.stats import wilcoxon
    body = []
    for cls in REALISTIC_MAIN + SYNTH_MAIN:
        keys = main_class_keys(meta, cls)
        line = [cls]
        for side in ("lb", "ub"):
            d = []
            for k in keys:
                a, c = E.get((k, "ariel")), E.get((k, "cve"))
                if a and c and a[side] and c[side]:
                    d.append(sum(a[side]) / len(a[side])
                             - sum(c[side]) / len(c[side]))
            nz = [x for x in d if abs(x) > 1e-12]
            p = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
            line += [str(len(d)), "--" if not d else f"{st.median(d):+.3f}",
                     "--" if p != p else (f"{p:.0e}" if p < 1e-3
                                          else f"{p:.3f}")]
        body.append(line)
    _tabular(os.path.join(OUT, "class-stats.tex"), "lrrrrrr",
             ["class", "inst.", "$\\Delta$", "$p$", "inst.", "$\\Delta$",
              "$p$"], body, [("", 1), ("lower bound", 3),
                             ("upper bound", 3)])


def table_consistency(cons, recs):
    """Consistency (one CJT solve) per realistic class, each distinct LCN
    counted once."""
    rec_of = {}
    for r in recs:
        if r["run"].startswith("consistency"):
            rec_of[(r.get("benchmark"), r.get("instance"))] = r
    seen = {}
    for (b, inst), stt in cons.items():
        r = rec_of.get((b, inst)) or {"benchmark": b, "instance": inst}
        m = classify(r)
        if not m.get("cls"):
            continue
        g = (m["cls"], m.get("sub"), fingerprint(inst))
        seen.setdefault(g, stt)
    cnt = collections.defaultdict(collections.Counter)
    for (cls, sub, _fp), stt in seen.items():
        name = cls + (" (DAG reading)" if sub == "DAG reading" else "")
        cnt[name][stt] += 1
    order = REALISTIC_MAIN + [c + " (DAG reading)" for c in
                              ("Emergency response", "Healthcare",
                               "Operations")] + ["LCN examples (NeurIPS 2022)",
                                                 "Compound examples"]
    body = [[c, str(cnt[c]["consistent"]), str(cnt[c]["inconsistent"]),
             str(cnt[c]["unknown"])] for c in order if cnt.get(c)]
    for c in order:
        if cnt.get(c):
            note("incons" + re.sub(r"[^a-z]", "", c.lower())[:14],
                 str(cnt[c]["inconsistent"]))
    _tabular(os.path.join(OUT, "class-consistency.tex"), "lrrr",
             ["class", "consistent", "inconsistent", "unknown"], body)


# ----------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------

def fig_realistic(E, meta, solved):
    """Main Figure 1(c): MAE lower | upper per realistic class, per method,
    with 95% CI whiskers."""
    import matplotlib.pyplot as plt
    runs = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]
    classes = [c for c in REALISTIC_MAIN if main_class_keys(meta, c)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, side in zip(axes, ("lb", "ub")):
        for j, run in enumerate(runs):
            col, mark, _ = mk.STYLE.get(run, (mk.INK2, "o", "-"))
            xs, ys, es = [], [], []
            for i, cls in enumerate(classes):
                c = cell_stats(E, solved, main_class_keys(meta, cls), run)
                m_, ci = c[f"mae_{side}"], c[f"ci_{side}"]
                if math.isnan(m_):
                    continue
                xs.append(i + (j - 2) * 0.13)
                ys.append(m_)
                es.append(0 if math.isnan(ci) else ci)
            ax.errorbar(xs, ys, yerr=es, fmt=mark, color=col, ms=4.5,
                        mec="white", mew=0.6, elinewidth=1.0, capsize=2,
                        label=mk.lab(run))
        ax.set_xticks(range(len(classes)))
        short = {"BN-based (IJCAI 2023)": "BN-\nbased",
                 "Emergency response": "Emer-\ngency",
                 "Healthcare": "Health-\ncare", "Operations": "Oper-\nations",
                 "Supreme Court": "Supreme\nCourt",
                 "Random chain graphs": "Random\nCG"}
        ax.set_xticklabels([short.get(c, c) for c in classes], fontsize=6.5)
        ax.set_title("lower bound" if side == "lb" else "upper bound",
                     fontsize=8, color=mk.INK)
        mk._style_axes(ax)
    axes[0].set_ylabel("MAE vs certified reference", fontsize=8,
                       color=mk.INK)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper center",
                   bbox_to_anchor=(1.05, -0.32), ncol=5)
    mk._save(fig, FIG, "class-realistic")
    plt.close(fig)


def fig_size(E, meta, solved, cls):
    """Appendix: MAE lower | upper against n for one synthetic class (dense
    and sparse), one line per method, 95% CI bands."""
    import matplotlib.pyplot as plt
    runs = ["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for ax, side in zip(axes, ("lb", "ub")):
        for run in runs:
            col, mark, ls = mk.STYLE.get(run, (mk.INK2, "o", "-"))
            pts = collections.defaultdict(list)
            for k, m in meta.items():
                if k[1] == "ev0" and m.get("cls") == cls and m["sub"] == "dense":
                    n = int(re.search(r"_n(\d+)_", os.path.basename(k[2]))
                            .group(1))
                    pts[n].append(k)
            ns = sorted(pts)
            vals = [cell_stats(E, solved, pts[n], run) for n in ns]
            ys = [v[f"mae_{side}"] for v in vals]
            ci = [v[f"ci_{side}"] for v in vals]
            ok = [i for i, y in enumerate(ys) if not math.isnan(y)]
            if not ok:
                continue
            x = [ns[i] for i in ok]
            y = np.array([ys[i] for i in ok])
            e = np.array([0 if math.isnan(ci[i]) else ci[i] for i in ok])
            ax.plot(x, y, color=col, marker=mark, linestyle=ls, lw=1.5,
                    ms=4, mec="white", mew=0.6, label=mk.lab(run))
            ax.fill_between(x, np.maximum(0, y - e), y + e, color=col,
                            alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("propositions $n$", fontsize=8, color=mk.INK)
        ax.set_title("lower bound" if side == "lb" else "upper bound",
                     fontsize=8, color=mk.INK)
        mk._style_axes(ax)
    axes[0].set_ylabel("MAE vs certified reference", fontsize=8,
                       color=mk.INK)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper center",
                   bbox_to_anchor=(1.05, -0.3), ncol=5)
    tag = re.sub(r"[^a-z0-9]", "", cls.lower())
    mk._save(fig, FIG, f"class-size-{tag}")
    plt.close(fig)


def fig_court(E, meta, solved):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    for ax, side in zip(axes, ("lb", "ub")):
        for run in ("ariel", "cjt_ipopt"):
            col, mark, ls = mk.STYLE[run]
            pts = collections.defaultdict(list)
            for k, m in meta.items():
                if k[1] == "ev0" and m.get("cls") == "Supreme Court":
                    pts[int(re.search(r"\d+", m["label"]).group())].append(k)
            ks = sorted(pts)
            vals = [cell_stats(E, solved, pts[k], run) for k in ks]
            ys = [v[f"mae_{side}"] for v in vals]
            ok = [i for i, y in enumerate(ys) if not math.isnan(y)]
            if ok:
                ax.plot([ks[i] for i in ok], [ys[i] for i in ok], color=col,
                        marker=mark, linestyle=ls, lw=1.5, ms=4, mec="white",
                        mew=0.6, label=mk.lab(run))
        ax.set_xlabel("voters $k$", fontsize=8, color=mk.INK)
        ax.set_title("lower bound" if side == "lb" else "upper bound",
                     fontsize=8, color=mk.INK)
        mk._style_axes(ax)
    axes[0].set_ylabel("MAE vs certified reference", fontsize=8, color=mk.INK)
    axes[0].legend(fontsize=7, frameon=False)
    mk._save(fig, FIG, "class-court")
    plt.close(fig)


# ----------------------------------------------------------------------

def main():
    import matplotlib
    matplotlib.use("Agg")
    for d in (OUT, FIG, CSV):
        os.makedirs(d, exist_ok=True)
    _recs, keep, _cons = mk.load(os.path.join(REPO, "results"))
    table_consistency(_cons, _recs)
    E, meta, solved = collect(keep)
    ref_by_key = {}
    for r in keep:
        if r["run"] == REF and r["status"] in ("ok", "timeout"):
            ref_by_key[ar._instance_key(r)] = r
    print(f"{len(meta)} scored instance-levels")

    table_main(E, meta, solved, ref_by_key)
    table_cert(keep, meta)

    def keys(pred, ev="ev0"):
        return dedupe([k for k, m in meta.items()
                       if m.get("cls") and ((k[1] == "ev0") == (ev == "ev0"))
                       and pred(m, k)], meta)

    # synthetic classes: one table each, density x size sub-blocks
    for topo, cls in TOPO.items():
        rows = []
        for dens, dname in (("sparse", "sparse"), ("dense", "dense"),
                            ("dense-wide", "dense, wide")):
            for size in ("small", "large"):
                rows.append((f"{dname}, {size} ($n\\le10$)" if size == "small"
                             else f"{dname}, {size} ($n\\le100$)",
                             keys(lambda m, k: m["cls"] == cls and
                                  m["sub"] == dens and m["size"] == size)))
        table_full(E, meta, solved, rows,
                   os.path.join(OUT, f"class-{topo}.tex"))
        fig_size(E, meta, solved, cls)
    # almost-realizable: by base and m; ablation by kind
    rows = []
    for base in ("Trees", "DAGs"):
        for dense in (False, True):
            ms = sorted({m["m"] for m in meta.values()
                         if m.get("cls") == "Almost-realizable"
                         and m["sub"] == base and m["dense"] == dense
                         and not m["ablation"]})
            for mm in ms:
                rows.append((f"{base}, {'dense, ' if dense else ''}$m={mm}$",
                             keys(lambda m, k: m["cls"] == "Almost-realizable"
                                  and m["sub"] == base and m["dense"] == dense
                                  and m["m"] == mm and not m["ablation"])))
    table_matrix(E, meta, solved, rows,
                 os.path.join(OUT, "class-nr.tex"),
                 runs=["cve", "cdve", "ivbp", "ariel", "cjt_ipopt"])
    # realistic per-instance-group tables
    bn = [(nm, keys(lambda m, k, nm=nm: m["cls"] == "BN-based (IJCAI 2023)"
                    and m["label"] == nm)) for nm in BN_ORDER]
    table_matrix(E, meta, solved, bn, os.path.join(OUT, "class-bn.tex"))
    fams = []
    for dom in ("Emergency response", "Healthcare", "Operations"):
        seen = set()
        for fam_key, fam in FAMILY_NAME.items():
            if DOMAIN[fam_key] != dom or fam in seen:
                continue
            seen.add(fam)
            for reading in ("chain-graph reading", "DAG reading"):
                fams.append((f"{fam} ({'CG' if reading.startswith('chain') else 'DAG'})",
                             keys(lambda m, k, fam=fam, reading=reading:
                                  m["cls"] == dom and m["label"] == fam
                                  and m["sub"] == reading)))
    table_matrix(E, meta, solved, fams, os.path.join(OUT, "class-apps.tex"))
    court = sorted({m["label"] for m in meta.values()
                    if m.get("cls") == "Supreme Court"},
                   key=lambda s: int(re.search(r"\d+", s).group()))
    table_matrix(E, meta, solved,
                 [(c, keys(lambda m, k, c=c: m["cls"] == "Supreme Court"
                           and m["label"] == c)) for c in court],
                 os.path.join(OUT, "class-court.tex"),
                 runs=["ariel", "cjt_ipopt"])
    other = []
    for cls in ("Random chain graphs", "LCN examples (NeurIPS 2022)",
                "Compound examples"):
        labs = sorted({m["label"] for m in meta.values() if m.get("cls") == cls},
                      key=lambda s: (len(s), s))
        if cls == "Compound examples":
            other.append((cls, keys(lambda m, k, cls=cls: m["cls"] == cls)))
            continue
        for lb in labs:
            other.append((f"{cls.split(' (')[0]}: {tt(lb)}",
                          keys(lambda m, k, cls=cls, lb=lb: m["cls"] == cls
                               and m["label"] == lb)))
    table_matrix(E, meta, solved, other, os.path.join(OUT, "class-other.tex"))
    # evidence: per class group x level, lower / upper
    for name, pred in (("synthetic", lambda m: m.get("cls") in TOPO.values()
                        and m["sub"] != "sparse" or m.get("cls") ==
                        "Almost-realizable"),
                       ("realistic", lambda m: m.get("cls") in REALISTIC_MAIN)):
        rows = []
        for lv, lname in (("ev1", "1 atom"), ("ev3", "3 atoms"),
                          ("evp10", "10\\% of the atoms"),
                          ("evq", "query variables")):
            rows.append((lname, dedupe([k for k, m in meta.items()
                                        if k[1] == lv and pred(m)], meta)))
        table_matrix(E, meta, solved, rows,
                     os.path.join(OUT, f"class-evidence-{name}.tex"))
    table_stats(E, meta, solved)
    fig_realistic(E, meta, solved)
    fig_court(E, meta, solved)
    write_numbers()
    print("class tables ->", OUT)


if __name__ == "__main__":
    main()
