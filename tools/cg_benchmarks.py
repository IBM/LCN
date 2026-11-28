"""Generate, gate and import realistic chain-graph LCN benchmarks from the
lcn_chain_graph generator (ICML revision, FIXES.md Phase 2b).

    python tools/cg_benchmarks.py --sets cg_lp cg_nonconvex cg_random \
        [--generator-root /Users/radu/git/IBM/lcn_chain_graph] [--probe 60]

For every candidate instance of a set:

1. generate it with the generator's CLI (``generate-family`` / ``generate``);
2. gate it:
   (a) this repository parses it, and its chain components equal the
       generator's (no tau mismatch);
   (b) CJT is structurally exact on it: H1-H4 on the tree CJT builds, no
       relaxed assertion, no fallback, largest cluster <= --max-width atoms;
   (c, optional, --probe S) consistency and certification: CJT (SCIP) with S
       seconds per endpoint. An infeasible program means the LCN is
       inconsistent (dropped, logged). Instances with an uncertified endpoint
       go to the companion set <set>_hard, not dropped, so the main sets are
       not selected by solver success alone;
3. write ``<set>/<name>.lcn``, ``<set>/<name>.evidence.json`` (the evidence
   of the family's first query with a single-atom target, for
   run_experiment.py --evidence-sidecar) and ``<set>/MANIFEST.json``
   (generator commit, family, parameters, seed, width, nonlinear rows if
   probed, realizability counts, factorizing, gate outcome; plus the rejected
   candidates and the reason).
"""
import argparse
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PY = sys.executable


def _fam(family, seeds, **params):
    return [("family", family, dict(params), s) for s in seeds]


# The sets of FIXES.md Phase 2b, item 7. Structure knobs are paired with the
# families on which CJT stays exact (compound components that are sinks:
# alarm_cascade, wildfire); exogenous_every works for every family.
def _specs():
    seeds = (1, 2, 3)
    lp = []
    for k in (4, 8, 16, 32):
        lp += _fam("maintenance_escalation", seeds, num_stages=k)
    for k in (4, 8, 16, 25):
        lp += _fam("alarm_cascade", seeds, num_sites=k)
        lp += _fam("wildfire_evacuation_chain", seeds, num_zones=k)
    for st in (3, 6, 12):
        for t in (2, 3, 4):
            lp += _fam("clinic_referral_chain", seeds, num_stages=st, team_size=t)
    for st in (3, 6):
        for b in (3, 4, 5):
            lp += _fam("specialist_board_chain", seeds, num_stages=st, board_size=b)
    for fam in ("alarm_response", "clinic_triage"):
        lp += _fam(fam, seeds)
    nc = []
    for every in (2, 3):
        nc += _fam("maintenance_escalation", seeds, num_stages=8, exogenous_every=every)
        nc += _fam("clinic_referral_chain", seeds, num_stages=6, team_size=3, exogenous_every=every)
        nc += _fam("specialist_board_chain", seeds, num_stages=4, board_size=3, exogenous_every=every)
    for fam, size in (("alarm_cascade", "num_sites"), ("wildfire_evacuation_chain", "num_zones")):
        for k in (6, 12):
            nc += _fam(fam, seeds, **{size: k, "exogenous_every": 2})
            for stride in (2, 4):
                nc += _fam(fam, seeds, **{size: k, "shared_cause_stride": stride})
            for p in (0.3, 0.6):
                nc += _fam(fam, seeds, **{size: k, "cross_link_prob": p})
    rnd = []
    for n in (20, 50, 100):
        for comp in (1, 2, 3):
            for s in range(1, 6):
                rnd.append(("random", f"rnd_n{n}_c{comp}", {
                    "num_nodes": n, "max_component_size": comp,
                    "component_edge_prob": 0.45, "max_parent_components": 2,
                    "parent_window": 4}, s))
    # The synthetic court (no court data needed): consistent by construction,
    # nonconvexity grows with the number of voters and the degree.
    court = []
    for k in range(3, 10):
        for degree in (2, 4):
            court += _fam("synthetic_court", seeds, num_voters=k, max_degree=degree,
                          variant="credal")
    for k in range(3, 7):
        court += _fam("synthetic_court", seeds, num_voters=k, max_degree=4, variant="point")
    scotus = []                     # needs the Supreme Court data (not shipped)
    for k in range(3, 10):
        for variant in ("point", "bootstrap", "credal"):
            scotus += _fam("supreme_court_judicial_power", (1,), num_justices=k, variant=variant)
    return {"cg_lp": lp, "cg_nonconvex": nc, "cg_random": rnd, "cg_court": court,
            "cg_scotus": scotus}


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _generate(root, job, tmp):
    """Run the generator; return (lcn path, metadata dict or None, graph json
    or None, name)."""
    kind, fam, params, seed = job
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    if kind == "family":
        cmd = [PY, "-m", "lcn_chain_graph", "generate-family", fam,
               "--output-dir", tmp, "--seed", str(seed)]
        for k, v in params.items():
            cmd += ["--instance-parameter", f"{k}={v}"]
        before = set(os.listdir(tmp))
        p = subprocess.run(cmd, cwd=root, env=env, capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, check=False)
        if p.returncode != 0:
            raise RuntimeError((p.stderr.strip().splitlines() or ["?"])[-1])
        new = sorted(set(os.listdir(tmp)) - before)
        if len(new) != 1:
            raise RuntimeError(f"expected one instance directory, got {new}")
        d = os.path.join(tmp, new[0])
        with open(os.path.join(d, "metadata.json")) as f:
            meta = json.load(f)
        with open(os.path.join(d, "graph.json")) as f:
            graph = json.load(f)
        return os.path.join(d, "model.lcn"), meta, graph, new[0]
    name = f"{fam}_s{seed}"
    d = os.path.join(tmp, name)
    os.makedirs(d)
    cmd = [PY, "-m", "lcn_chain_graph", "generate", "--name", name,
           "--seed", str(seed), "--output-lcn", os.path.join(d, "model.lcn"),
           "--output-graph-json", os.path.join(d, "graph.json")]
    for k, v in params.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, check=False)
    if p.returncode != 0:
        raise RuntimeError((p.stderr.strip().splitlines() or ["?"])[-1])
    with open(os.path.join(d, "graph.json")) as f:
        graph = json.load(f)
    return os.path.join(d, "model.lcn"), None, graph, name


_ATOM = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _literal(text):
    text = text.strip()
    for neg in ("not ", "!"):
        if text.startswith(neg):
            return text[len(neg):].strip(), 0
    return text, 1


def query_evidence(meta):
    """The evidence of the first generator query whose target is one atom and
    whose evidence is a conjunction of literals, as ({atom: 0/1}, query)."""
    for q in (meta or {}).get("queries", []):
        if not _ATOM.match(q.get("target", "").strip()):
            continue
        ev = {}
        ok = True
        for part in [p for p in q.get("evidence", "").split(" and ") if p.strip()]:
            atom, val = _literal(part)
            if not _ATOM.match(atom):
                ok = False
                break
            ev[atom] = val
        if ok:
            return ev, q
    return None, None


def _components_of_graph(graph):
    """Chain components of the generator's graph.json."""
    if graph.get("chain_components"):
        return sorted(sorted(c) for c in graph["chain_components"])
    nodes = graph.get("nodes") or []
    nodes = [n if isinstance(n, str) else n.get("id") or n.get("name") for n in nodes]
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in graph.get("undirected_edges", []):
        a, b = list(e)[:2]
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[find(a)] = find(b)
    comps = {}
    for n in parent:
        comps.setdefault(find(n), set()).add(n)
    return sorted(sorted(c) for c in comps.values())


def gate(lcn_file, graph, max_width):
    """Structural gates (a) and (b); returns (ok, info dict)."""
    from lcn.core.model import LCN
    from lcn.inference.marginal.cn import cjt as C
    from lcn.inference.marginal.cn.realizability import (
        factorizing_certified,
        families_of,
        realizable_in_family,
    )
    from lcn.inference.marginal.cn.vertices import CredalNetworkVertices
    lcn = LCN()
    _quiet(lcn.from_lcn, file_name=lcn_file)
    cnv = _quiet(CredalNetworkVertices.from_lcn, lcn, method="linear",
                 solve_families=False, verbosity=0)
    ours = sorted(sorted(a) for a in cnv.cn.node_atoms.values())
    info = {"n": len(lcn.atoms), "sentences": len(lcn.sentences),
            "max_component": max(len(c) for c in ours)}
    if graph is not None and ours != _components_of_graph(graph):
        return False, {**info, "reason": "structure_mismatch"}
    jt, _, lbh, _, over, fb = _quiet(C._build_jt_and_hosts, cnv, None, {}, 16)
    fams = families_of(cnv)
    info.update({
        "cjt_mode": jt.h3.get("mode"), "h3": bool(jt.h3.get("holds")),
        "rip": bool(jt.rip_holds()), "width": jt.max_cluster_size(),
        "imposed_rows": sum(len(v) for v in lbh.values()),
        "relaxed": jt.h3.get("relaxed"), "over_budget": bool(over),
        "fallback": bool(fb),
        "factorizing": factorizing_certified(lcn, cnv),
        "non_realizable": sum(
            not any(realizable_in_family(s, f["child"], f["parents"])
                    for f in fams) for s in lcn.sentences.values())})
    if over or fb:
        return False, {**info, "reason": "cjt_fallback"}
    if not (info["h3"] and info["rip"]):
        return False, {**info, "reason": "cjt_not_structurally_exact"}
    if info["width"] > max_width:
        return False, {**info, "reason": f"width>{max_width}"}
    return True, info


def probe(lcn_file, per_solve, n_atoms):
    """CJT (SCIP) with ``per_solve`` seconds per endpoint: 'certified',
    'hard' or 'inconsistent', plus the nonlinear-row count."""
    limit = 2 * n_atoms * per_solve + 120
    p = subprocess.run(
        [PY, os.path.join(ROOT, "experiments", "run_algorithm.py"),
         "--instance", lcn_file, "--run", "cjt_scip",
         "--per-solve-limit", str(per_solve), "--time-limit", str(limit),
         "--verbosity", "0"], capture_output=True, text=True,
        stdin=subprocess.DEVNULL, check=False)
    try:
        rec = json.loads(p.stdout)
    except json.JSONDecodeError:
        return "hard", {"probe_status": "no-record"}
    solves = rec.get("cjt_solves") or []
    out = {"probe_status": rec.get("status"),
           "probe_time": rec.get("total_time"),
           "nonlinear_rows": (rec.get("nlp_stats") or {}).get("n_nonlinear"),
           "certified_endpoints": sum(bool(s.get("certified")) for s in solves),
           "endpoints": len(solves)}
    if solves and all(str(s.get("termination")) == "infeasible" for s in solves):
        return "inconsistent", out
    if rec.get("status") == "ok" and solves and \
            all(s.get("certified") for s in solves):
        return "certified", out
    return "hard", out


def build_set(name, jobs, root, out_root, max_width, per_solve, commit):
    out = os.path.join(out_root, name)
    hard = os.path.join(out_root, f"{name}_hard")
    for d in (out, hard):
        if os.path.isdir(d):
            shutil.rmtree(d)
    os.makedirs(out)
    manifest = {"set": name, "generator": "lcn_chain_graph",
                "generator_commit": commit, "max_width": max_width,
                "probe_per_solve": per_solve, "instances": [], "rejected": []}
    hard_manifest = dict(manifest, set=f"{name}_hard", instances=[], rejected=[])
    with tempfile.TemporaryDirectory(prefix=f"cg_{name}_") as tmp:
        for job in jobs:
            _kind, fam, params, seed = job
            entry = {"family": fam, "parameters": params, "seed": seed}
            try:
                lcn_file, meta, graph, inst = _generate(root, job, tmp)
            except Exception as e:  # noqa: BLE001 -- recorded, not fatal
                manifest["rejected"].append({**entry, "reason": f"generate: {e}"[:200]})
                continue
            entry["instance"] = inst
            ok, info = gate(lcn_file, graph, max_width)
            entry.update(info)
            if not ok:
                manifest["rejected"].append(entry)
                continue
            target, target_manifest = out, manifest
            if per_solve:
                verdict, pinfo = probe(lcn_file, per_solve, info["n"])
                entry.update(pinfo, probe=verdict)
                if verdict == "inconsistent":
                    manifest["rejected"].append({**entry, "reason": "inconsistent"})
                    continue
                if verdict == "hard":
                    target, target_manifest = hard, hard_manifest
            os.makedirs(target, exist_ok=True)
            dst = os.path.join(target, f"{inst}.lcn")
            shutil.copy(lcn_file, dst)
            ev, q = query_evidence(meta)
            if ev is not None:
                with open(os.path.join(target, f"{inst}.evidence.json"), "w") as f:
                    json.dump({"evidence": ev, "query": q}, f, indent=1)
                entry["query_evidence"] = ev
            target_manifest["instances"].append(entry)
    for d, m in ((out, manifest), (hard, hard_manifest)):
        if m["instances"] or d == out:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "MANIFEST.json"), "w") as f:
                json.dump(m, f, indent=1)
    return manifest, hard_manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", required=True,
                    help="any of: " + ", ".join(_specs()))
    ap.add_argument("--generator-root",
                    default=os.path.join(os.path.dirname(ROOT), "lcn_chain_graph"))
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "benchmarks"))
    ap.add_argument("--max-width", type=int, default=12)
    ap.add_argument("--probe", type=float, default=0.0, metavar="S",
                    help="CJT (SCIP) probe with S seconds per endpoint "
                         "(0 = structural gates only)")
    args = ap.parse_args()
    specs = _specs()
    commit = subprocess.run(["git", "-C", args.generator_root, "rev-parse",
                             "--short", "HEAD"], capture_output=True,
                            text=True, check=False).stdout.strip()
    for name in args.sets:
        if name not in specs:
            ap.error(f"unknown set {name!r}")
        m, h = build_set(name, specs[name], args.generator_root,
                         args.output_dir, args.max_width, args.probe, commit)
        reasons = {}
        for r in m["rejected"]:
            key = r.get("reason", "?").split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
        print(f"{name}: {len(m['instances'])} kept, {len(h['instances'])} "
              f"hard, {len(m['rejected'])} rejected {reasons}", flush=True)


if __name__ == "__main__":
    main()
