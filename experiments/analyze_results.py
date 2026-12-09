"""Analyze inference results against a reference run.

Loads every record under the results directory
(``results/{benchmark}/ev{K}/{run}.jsonl``, any depth), groups the records by
(benchmark, evidence level, instance), and scores every run against the
reference run on the same instance.

Runs are the canonical names of experiments/runs.py (``exact_scip``,
``exact_ipopt``, ``ariel``, ``cjt_scip``, ``cjt_ipopt``, ``cve``,
``cve_eps_0.1``, ``ivbp``, ``cdve``, ...), read from each record's ``run``
field. Records without one (the pre-revision logs in results_legacy/) are
skipped and counted.

Reference
---------
``--reference RUN`` (default ``cjt_scip``). For the certified engines
(``cjt_scip``, ``exact_scip``) only **certified** endpoints are compared
(for CJT: certified solve AND structurally exact route, ``cjt_atom_structural``): an
endpoint the solver did not certify (its value is a sound dual bound, not the
optimum) is left out of the lower- or upper-bound statistics. Every other run
is scored, including the ipopt runs (local solvers, no guarantee) and the other
certified engine, which then serves as a cross-check. Atoms observed in the
evidence are not scored.

Metrics, on P(atom = 1), per atom, aggregated over the group
-------------------------------------------------------------------------
  * ``mae_lb`` / ``mae_ub`` (with ``std_*``, ``max_*``) -- absolute error of
        the lower / upper endpoint vs the reference (certified endpoints only).
  * ``outer`` -- fraction of atoms whose interval contains the reference
        interval; ``inner`` -- fraction contained in it (both within --tol).
  * ``wr`` -- mean width ratio (run width / reference width, reference width
        > 1e-12).
  * ``viol`` -- number of atoms violating the run's declared guarantee (see
        runs.GUARANTEES). This is checked against the reference for
        ``certified`` / ``exact_se`` / ``exact_poly`` (when the record reports
        ``ivbp_exact``) and for ``inner``; ``inner_eps`` runs are checked against
        the ``cve`` run of the same instance when present (inner, within a
        factor 1+eps), else against the reference (inner). Strong-extension
        guarantees equal LCN guarantees only on family-realizable instances,
        so a violation on a non-family-realizable instance is expected, not a
        bug. The first violations are printed; ``--violations FILE`` writes all
        of them.
  * ``solved`` -- ok / timeout / memory / error counts of the run in the group
        (over all its records, not only the scored ones).
  * times: mean build / run / total time, ``ref_t`` (reference total time),
        mean induced width.

Grouping: ``--group-by`` is a comma list of benchmark, evidence, type, size,
instance (default ``benchmark,evidence,size``), and for the perturbed
(almost-realizable) instances of ``lcn/benchmarks/gen_nonrealizable.py`` also
nr_kind, nr_m, nr_delta (read from the file name; ``type`` is then the base
topology), e.g. ``--group-by type,size,nr_m``.

Usage:
    python experiments/analyze_results.py --results-dir results
    python experiments/analyze_results.py --results-dir results \\
        --reference exact_scip --group-by evidence,size \\
        --output analysis.csv --latex analysis.tex
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
from functools import lru_cache
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import RUNS, VACUOUS, guarantee, label, order_key, parse_run  # noqa: E402

DEFAULT_REFERENCE = "cjt_scip"
# Tolerance of containment / guarantee tests vs a certified reference
# (CJT's default certification tolerance).
DEFAULT_TOL = 1e-4
# Tolerance of the CVE_eps vs CVE check (same engine, exact arithmetic).
_EPS_TOL = 1e-9
_GROUP_FIELDS = ("benchmark", "evidence", "type", "size", "instance",
                 "nr_kind", "nr_m", "nr_delta", "tw")

# Exact moral treewidth per instance (treewidth sweep): the TREEWIDTH.csv
# that tools/gen_tw_sweep.py writes next to the instances; -1 if unknown.
_TW_CACHE = {}


@lru_cache(maxsize=None)
def instance_atoms(path):
    """Read requested atom names from an LCN, without invoking any solver.

    The identifier lexer matches the propositional syntax used by the archived
    benchmarks. Missing files leave the identity unknown; output keys must not
    be mistaken for a complete query manifest in that case.
    """
    if not path:
        return frozenset()
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), path)
    try:
        with open(path) as handle:
            formulas = [line.split("P(", 1)[1].rsplit(")", 1)[0]
                        for line in handle if not line.lstrip().startswith("#")
                        and "P(" in line]
    except OSError:
        return frozenset()
    reserved = {"and", "or", "not", "xor", "iff", "implies", "true", "false"}
    return frozenset(token for formula in formulas
                     for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", formula)
                     if token.lower() not in reserved)


def requested_atoms(rec):
    """Known requested non-evidence atoms, independent of returned values."""
    atoms = rec.get("requested_atoms") or instance_atoms(rec.get("instance", ""))
    if not atoms:
        atoms = rec.get("cjt_atom_structural") or rec.get("marginals") or {}
    return set(atoms) - set(rec.get("evidence") or {})


def requested_endpoint_count(rec):
    atoms = requested_atoms(rec)
    if rec.get("requested_atoms") is not None:
        return 2 * len(set(rec["requested_atoms"])
                       - set(rec.get("evidence") or {}))
    count = max(len(atoms), max(0, int(rec.get("num_vars") or 0)
                               - len(rec.get("evidence") or {})))
    return 2 * count


def valid_interval(marginal, tol=1e-6):
    """Whether a returned probability interval has finite, ordered endpoints."""
    if not isinstance(marginal, dict):
        return False
    lo, hi = marginal.get("lower"), marginal.get("upper")
    if not isinstance(lo, (list, tuple)) or not isinstance(hi, (list, tuple)) \
            or len(lo) < 2 or len(lo) != len(hi):
        return False
    try:
        return all(math.isfinite(float(x)) and -tol <= float(x) <= 1 + tol
                   for x in list(lo) + list(hi)) and all(
                       float(a) <= float(b) + tol for a, b in zip(lo, hi))
    except (TypeError, ValueError, OverflowError):
        return False


def output_issues(rec):
    """Output validation errors; retain raw values for forensic inspection."""
    marginals = rec.get("marginals") or {}
    issues = [f"invalid interval: {a}" for a, m in marginals.items()
              if not valid_interval(m)]
    if rec.get("status") == "ok":
        expected = requested_atoms(rec)
        missing = expected - set(marginals)
        if missing:
            issues.append("missing atoms: " + ", ".join(sorted(missing)))
        returned = len(set(marginals) - set(rec.get("evidence") or {}))
        if returned * 2 < requested_endpoint_count(rec):
            issues.append("incomplete requested atom coverage")
    return issues


def output_validation_errors(rec):
    """Common API for fresh validation and recorded runtime validation issues."""
    recorded = (rec.get("output_validation") or {}).get("issues", [])
    return list(dict.fromkeys(list(rec.get("output_issues") or [])
                              + list(recorded) + output_issues(rec)))


@lru_cache(maxsize=None)
def model_identity(path, base=False):
    """Conservative ordered alpha-renaming identity, retaining formula syntax.

    Equal probability bounds alone never establish identity. Statement order is
    retained, so some true isomorphisms may remain separate. For bootstrap base
    identity, the generator's appended ``nr<number>`` sentences are omitted.
    """
    actual = path if os.path.isabs(path) else os.path.join(
        os.path.dirname(os.path.dirname(__file__)), path)
    try:
        with open(actual) as handle:
            lines = [line.strip() for line in handle
                     if line.strip() and not line.lstrip().startswith("#")]
    except OSError:
        return "path:" + os.path.normpath(path)
    names, normalized = {}, []
    for line in lines:
        if base and re.match(r"nr\d+\s*:", line):
            continue
        body = line.split(":", 1)[-1]
        if "P(" not in body:
            normalized.append(body)
            continue
        before, formula = body.split("P(", 1)
        formula, after = formula.rsplit(")", 1)
        def rename(match):
            token = match.group()
            if token.lower() in {"and", "or", "not", "xor", "iff", "implies",
                                  "true", "false"}:
                return token.lower()
            if token not in names:
                names[token] = f"v{len(names)}"
            return names[token]
        formula = re.sub(r"[A-Za-z_][A-Za-z_0-9]*", rename, formula)
        normalized.append(re.sub(r"\s+", "", before + "P(" + formula + ")" + after))
    return hashlib.sha256("\n".join(normalized).encode()).hexdigest()


def bootstrap_cluster_key(key):
    """One base model carries all evidence assignments and NR variants."""
    return model_identity(key[2], base=True)


def _treewidth(rec):
    inst = rec.get("instance", "")
    d = os.path.dirname(inst)
    if d not in _TW_CACHE:
        table = {}
        path = os.path.join(d, "TREEWIDTH.csv")
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), path)
        if os.path.exists(path):
            with open(path) as f:
                for row in csv.DictReader(f):
                    table[row["file"]] = int(row["tw"]) if row["tw"] not in (
                        "", "None") else -1
        _TW_CACHE[d] = table
    return _TW_CACHE[d].get(os.path.basename(inst), -1)

# Perturbed instances (lcn/benchmarks/gen_nonrealizable.py):
# {topology}_nr{kind}_m{m}_d{100*delta}_n{n}_{i}.lcn
_NR_RE = re.compile(r"^(\w+?)_nr(\w+?)_m(\d+)_d(\d+)_n\d+_\d+\.lcn$")


def _nr_info(basename):
    """(topology, kind, m, delta) of a perturbed instance, else None."""
    mt = _NR_RE.match(basename)
    if not mt:
        return None
    return mt.group(1), mt.group(2), int(mt.group(3)), int(mt.group(4)) / 100


def _mean(v):
    return sum(v) / len(v) if v else float("nan")


def _std(v):
    if len(v) < 2:
        return 0.0 if v else float("nan")
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_records(results_dir):
    """All records under ``results_dir`` that carry a ``run`` field, and
    the number of records skipped for lacking one."""
    records, skipped = [], 0
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "*.jsonl"),
                                 recursive=True)):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "run" not in rec:
                    skipped += 1
                    continue
                if rec.get("algorithm") == "consistency":
                    # A feasibility check, not a marginal run; read by
                    # load_consistency.
                    continue
                _normalize_status(rec)
                records.append(rec)
    return records, skipped


def _normalize_status(rec):
    """Count a numpy allocation failure as a memory-out.

    A ``MemoryError`` raised inside the worker (e.g. under the RLIMIT_AS cap)
    is logged by the runner as ``status: "error"`` with numpy's
    ``Unable to allocate ...`` message, or (newer records, which carry the
    exception type) as ``MemoryError: ...``; only a worker killed by a signal
    gets ``status: "memory"``. All are the same outcome.
    """
    err = rec.get("error") or ""
    if rec.get("status") == "error" and \
            ("Unable to allocate" in err or "MemoryError" in err):
        rec["status"] = "memory"
    # An output that is not a probability is a failure, never a result
    # (e.g. compiled methods fed by an overflowed vertex enumeration).
    issues = output_validation_errors(rec) if rec.get("status") in ("ok", "timeout") else []
    if issues:
        rec.setdefault("original_status", rec.get("status"))
        rec["status"] = "error"
        rec["output_issues"] = issues
        rec["error"] = "invalid output: " + "; ".join(issues)


def evidence_level(rec):
    """The evidence level of a record: its ``evidence_level`` (the results
    directory: ev3, evp10, eva10, evq), or ev<K> for older records."""
    lvl = rec.get("evidence_level")
    if lvl:
        return lvl
    k = rec.get("evidence_atoms", 0)
    return "evq" if k == -1 else f"ev{k}"


def load_consistency(results_dir):
    """{(benchmark, instance): status} from the consistency_* records
    (consistent / inconsistent / unknown); certified statuses win over
    unknown when several solvers ran."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "**",
                                              "consistency_*.jsonl"),
                                 recursive=True)):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (rec.get("benchmark", "?"), rec.get("instance"))
                st = rec.get("consistency") or "unknown"
                if out.get(key) in (None, "unknown"):
                    out[key] = st
    return out


def _instance_key(rec):
    return (rec.get("benchmark", "?"), evidence_level(rec), rec["instance"])


def _group_key(rec, fields):
    base = os.path.basename(rec.get("instance", "?"))
    nr = _nr_info(base)
    vals = {"benchmark": rec.get("benchmark", "?"),
            "evidence": evidence_level(rec),
            "type": nr[0] if nr else rec.get("graph_type", "?"),
            "size": rec.get("num_vars", 0),
            "instance": base,
            "nr_kind": nr[1] if nr else "-",
            "nr_m": nr[2] if nr else 0,
            "nr_delta": nr[3] if nr else 0.0,
            "tw": _treewidth(rec) if "tw" in fields else None}
    return tuple(vals[f] for f in fields)


# ----------------------------------------------------------------------
# Certification and intervals
# ----------------------------------------------------------------------

# Whether to retain certificates for cut-restricted programs. With
# --distrust-cuts, only explicitly/archivally established no-cut attempts
# provide CJT certificates or brackets. A nonbinding cut still restricts
# the feasible set; unknown cut provenance is never treated as independence.
TRUST_CUTS = True


def cut_provenance(rec, solve):
    """Application/binding/validation of the attempt supplying an endpoint.

    Archived CJT ``solve_endpoints`` keeps the entire winning attempt status
    via ``_better``; ``attempts`` is only a retry count, not merged provenance.
    For the recognized deepening-writer schema, _solve_sense writes ``cut``
    iff it added the objective constraint. Missing ``cut`` therefore means
    no cut for that schema, including failed CVE prepasses. An unfamiliar
    record without explicit metadata remains unknown. A nonbinding cut is
    still applied; application is never inferred from the run name.
    """
    unknown = dict(application="unknown", binding="unknown", validation="unknown",
                   provenance="unknown", independent_of_cve=False)
    if not isinstance(solve, dict):
        return unknown
    params = rec.get("params") or {}
    legacy = (rec.get("algorithm") == "cjt" and params.get("solver") == "scip"
              and isinstance(params.get("cut"), bool)
              and rec.get("scheduler") == "deepening"
              and isinstance(rec.get("cjt_schedule"), dict)
              and {"passes", "slices"} <= set(rec["cjt_schedule"])
              and isinstance(solve.get("attempts"), int)
              and isinstance(solve.get("seconds"), (int, float))
              and {"value", "primal", "dual", "termination", "certified"} <= set(solve))
    explicit = solve.get("cut_applied")
    independent = solve.get("independent_of_cve")
    has_cut = "cut" in solve and solve["cut"] is not None
    if isinstance(explicit, bool):
        applied, source = explicit, "explicit_cut_applied"
    elif isinstance(independent, bool):
        applied, source = not independent, "explicit_independent_of_cve"
    elif has_cut:
        applied, source = True, "selected_attempt_cut_field"
    elif solve.get("cut_provenance_schema") not in (None, "cjt-objective-cut-v1"):
        return unknown
    elif legacy:
        applied, source = False, "archived_cjt_deepening_v1"
    else:
        return unknown
    if ((not applied and (has_cut or solve.get("cut_binding") is True))
            or (source == "archived_cjt_deepening_v1" and "cut_binding" in solve)
            or (isinstance(independent, bool) and independent == applied)):
        return dict(unknown, provenance="conflicting_metadata")
    binding = solve.get("cut_binding")
    validated = solve.get("cut_validated")
    return dict(application="applied" if applied else "no_cut",
                binding=("binding" if binding else "nonbinding")
                if applied and isinstance(binding, bool) else "unknown" if applied else "not_applicable",
                validation=("validated" if validated else "unvalidated")
                if applied and isinstance(validated, bool) else
                "unvalidated" if applied and legacy else "unknown" if applied else "not_applicable",
                provenance=source, independent_of_cve=not applied)


def certified_endpoints(rec):
    """{atom: (lower certified, upper certified)} for a certified engine's
    record; None means "treat every endpoint as certified" (runs without a
    certification notion)."""
    if rec.get("status") not in (None, "ok", "timeout") or rec.get("output_issues"):
        return {}
    if rec.get("cjt_solves"):
        # A CJT endpoint is a valid reference only if its solve is certified
        # AND the atom's route is structurally exact (H1-H4): a certified
        # optimum of a relaxed program (H3 relaxed, or a tree violating H1)
        # is only an outer bound. Records predating the per-atom field fall
        # back to the instance-level structural flag.
        structural = rec.get("cjt_atom_structural")
        default = bool(rec.get("cjt_structurally_exact", False))
        cert = {}
        seen = set()
        for s in rec["cjt_solves"]:
            seen.add((s["atom"], s["sense"]))
            ok_struct = (structural.get(s["atom"], False)
                         if structural is not None else default)
            lo, hi = cert.get(s["atom"], (True, True))
            ok = bool(s.get("certified")) and ok_struct and (
                TRUST_CUTS or cut_provenance(rec, s)["application"] == "no_cut")
            if s["sense"] == "min":
                lo = lo and ok
            else:
                hi = hi and ok
            cert[s["atom"]] = (lo, hi)
        excluded = rec.get("reference_audit_excluded") or {}
        return {a: (lo and (a, "min") in seen and f"{a}:min" not in excluded,
                    hi and (a, "max") in seen and f"{a}:max" not in excluded)
                for a, (lo, hi) in cert.items()}
    if rec.get("exact_status"):
        return {a: (st.get("min") == "confirmed", st.get("max") == "confirmed")
                for a, st in rec["exact_status"].items()}
    return None


def _interval(rec, atom):
    m = (rec.get("marginals") or {}).get(atom)
    if not valid_interval(m):
        return None
    return float(m["lower"][1]), float(m["upper"][1])


def _cert(rec, atom):
    cert = certified_endpoints(rec) if guarantee(rec["run"]) == "certified" \
        else None
    if cert is None:
        return True, True
    lo, hi = cert.get(atom, (False, False))
    pinned = rec.get("_pinned")
    if pinned:
        lo = lo or (atom, "min") in pinned
        hi = hi or (atom, "max") in pinned
    excluded = rec.get("reference_audit_excluded") or {}
    return lo and f"{atom}:min" not in excluded, hi and f"{atom}:max" not in excluded


def reference_bracket(ref, atom, sense):
    """Solver-reported numerical bracket, subject to feasibility tolerances.

    In exact arithmetic a min endpoint lies in [dual, incumbent], a max
    endpoint in [incumbent, dual]. The incumbent supplies an LCN value only
    on a structurally exact route; otherwise the far side is 1 / 0.
    Relaxed conditional bounds additionally require possible LCN evidence.
    No independently verified dual certificate is inferred from the record.
    Applied CVE cuts (binding or not) and unknown provenance are dropped under
    --distrust-cuts; questioned audit endpoints and invalid records supply no
    brackets either. These exclusions also prevent sandwich pinning through
    a cut-restricted program.
    """
    if ref.get("status") not in (None, "ok", "timeout") or ref.get("output_issues"):
        return None
    if f"{atom}:{sense}" in (ref.get("reference_audit_excluded") or {}):
        return None
    indexed = ref.get("_analysis_solves")
    solves = ([indexed[(atom, sense)]] if (atom, sense) in indexed else []) \
        if indexed is not None else [x for x in (ref.get("cjt_solves") or [])
                                     if x.get("atom") == atom and x.get("sense") == sense]
    if not solves:
        return None
    if not TRUST_CUTS and (len(solves) != 1 or
            cut_provenance(ref, solves[0])["application"] != "no_cut"):
        return None
    x = solves[-1]
    structural = (ref.get("cjt_atom_structural") or {}).get(
        atom, bool(ref.get("cjt_structurally_exact", False)))
    if ref.get("evidence") and not structural:
        # A relaxation can introduce positive evidence that is impossible
        # in the original LCN; its posterior need not enclose [0,1].
        return None
    dual = x.get("dual")
    if dual is None and not x.get("certified"):
        dual = x.get("value")           # an uncertified value is the dual
    inc = x.get("primal") if structural else None
    if x.get("certified") and structural and x.get("value") is not None:
        v = float(x["value"])
        return v, v
    if sense == "min":
        lo = max(0.0, float(dual)) if dual is not None else 0.0
        hi = min(1.0, float(inc)) if inc is not None else 1.0
    else:
        lo = max(0.0, float(inc)) if inc is not None else 0.0
        hi = min(1.0, float(dual)) if dual is not None else 1.0
    if not (math.isfinite(lo) and math.isfinite(hi)
            and 0 <= lo <= hi <= 1):
        return None                     # contradictory/sentinel bounds
    return lo, hi


# ----------------------------------------------------------------------
# The sandwich reference (treewidth sweep, TREEWIDTH_SWEEP_PLAN.md Sec. 4)
# ----------------------------------------------------------------------

# Sets on which an inner engine for the strong extension (CDVE) is inner for
# D_LCN: fully realizable and DAG-structured (Prop. prop:suff), i.e. the
# random family-realizable sets and the treewidth sweeps. NOT the nr_* sets
# and not the chain-graph / realistic sets.
SANDWICH_SETS = re.compile(r"^(?!nr_).*_fr(_ar)?(_e3)?$")


def apply_sandwich(ref, inner, tol=DEFAULT_TOL):
    """Copy of the CJT reference ``ref`` in which every uncertified endpoint
    that the reference's sound bracket and the attained value of ``inner``
    pin to within ``tol`` counts as known: for a min, true in [dual, v] with
    v = min(inner lower, CJT incumbent); for a max, true in [v, dual]. The
    reference interval takes the attained value v, and the pinned endpoints
    are listed in ``_pinned`` (read by ``_cert``). Sound only where ``inner``
    is inner for D_LCN (``SANDWICH_SETS``); the caller checks the set. An
    inner value outside the bracket is a violation, never a pin."""
    out = dict(ref)
    out["marginals"] = {a: {"lower": list(m["lower"]),
                            "upper": list(m["upper"])}
                        for a, m in (ref.get("marginals") or {}).items()}
    pinned = set()
    ev = set(ref.get("evidence") or {})
    for atom, m in out["marginals"].items():
        if atom in ev:
            continue
        c = _interval(inner, atom)
        if c is None:
            continue
        lo_ok, hi_ok = _cert(ref, atom)
        for sense, ok, v_in in (("min", lo_ok, c[0]), ("max", hi_ok, c[1])):
            if ok:
                continue
            b = reference_bracket(ref, atom, sense)
            if b is None:
                continue
            if sense == "min":
                v = min(v_in, b[1])
                if b[0] - tol <= v <= b[0] + tol:
                    m["lower"][1] = v
                    pinned.add((atom, "min"))
            else:
                v = max(v_in, b[0])
                if b[1] - tol <= v <= b[1] + tol:
                    m["upper"][1] = v
                    pinned.add((atom, "max"))
    out["_pinned"] = pinned
    return out


def _bracket_err(a, b):
    """(min, max) of |a - t| over t in the bracket b = (L, U)."""
    lo, hi = b
    near = 0.0 if lo <= a <= hi else min(abs(a - lo), abs(a - hi))
    return near, max(abs(a - lo), abs(a - hi))


# ----------------------------------------------------------------------
# Guarantee checks
# ----------------------------------------------------------------------

def check_guarantee(rec, ref, cve_rec, atom, tol=DEFAULT_TOL):
    """Violations of ``rec``'s declared guarantee on ``atom`` as a list of
    (endpoint, value, bound) tuples; [] if none or not checkable."""
    g = guarantee(rec["run"])
    a = _interval(rec, atom)
    r = _interval(ref, atom)
    if a is None or r is None or g == "none":
        return []
    rlo_ok, rhi_ok = _cert(ref, atom)
    out = []
    if g in ("certified", "exact_se") or \
            (g == "exact_poly" and rec.get("ivbp_exact")):
        alo_ok, ahi_ok = _cert(rec, atom)
        if rlo_ok and alo_ok and abs(a[0] - r[0]) > tol:
            out.append(("lower", a[0], r[0]))
        if rhi_ok and ahi_ok and abs(a[1] - r[1]) > tol:
            out.append(("upper", a[1], r[1]))
    elif g == "inner":
        if rlo_ok and a[0] < r[0] - tol:
            out.append(("lower", a[0], r[0]))
        if rhi_ok and a[1] > r[1] + tol:
            out.append(("upper", a[1], r[1]))
    elif g == "inner_eps":
        eps = parse_run(rec["run"])[1]["epsilon"]
        c = _interval(cve_rec, atom) if cve_rec is not None else None
        if c is not None:            # vs exact CVE, same engine: tight test
            if not (c[0] - _EPS_TOL <= a[0] <= (1 + eps) * c[0] + _EPS_TOL):
                out.append(("lower", a[0], c[0]))
            if not (c[1] / (1 + eps) - _EPS_TOL <= a[1] <= c[1] + _EPS_TOL):
                out.append(("upper", a[1], c[1]))
        else:                        # vs the reference: inner only
            if rlo_ok and a[0] < r[0] - tol:
                out.append(("lower", a[0], r[0]))
            if rhi_ok and a[1] > r[1] + tol:
                out.append(("upper", a[1], r[1]))
    return out


def _bracket_violations(rec, atom, sense, val, b, tol):
    """Certain violations of ``rec``'s guarantee at an endpoint the reference
    did not certify but brackets in b = (L, U): an inner method's lower end
    must be >= the true min >= L (resp. upper end <= the true max <= U); an
    exact method's certified endpoint must lie in [L, U]."""
    g = guarantee(rec["run"])
    lo, hi = b
    out = []
    end = ("lower" if sense == "min" else "upper") + "-bracket"
    if g in ("inner", "inner_eps"):
        if sense == "min" and val < lo - tol:
            out.append((end, val, lo))
        if sense == "max" and val > hi + tol:
            out.append((end, val, hi))
    elif g in ("certified", "exact_se") or (
            g == "exact_poly" and rec.get("ivbp_exact")):
        if g == "certified":
            c_lo, c_hi = _cert(rec, atom)
            if not (c_lo if sense == "min" else c_hi):
                return out
        if val < lo - tol or val > hi + tol:
            out.append((end, val, lo if val < lo - tol else hi))
    return out


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

def _new_stats():
    return {k: [] for k in ("lb", "ub", "outer", "inner", "wr", "build",
                            "run", "total", "iw", "nerr", "refw",
                            "err_all_lo", "err_all_hi")} | {"bracketed": 0,
        "viol": 0, "atoms": 0, "instances": set(),
        "inst_err": defaultdict(list)}


def _bootstrap_ci(per_instance, n_boot=2000, seed=0):
    """Cluster-bootstrap CI of endpoint-weighted MAE, resampling base models."""
    vals = [(sum(v), len(v)) for v in per_instance.values() if v]
    if len(vals) < 2:
        return float("nan"), float("nan")
    import random
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(vals) for _ in vals]
        means.append(sum(s for s, _n in sample) / sum(n for _s, n in sample))
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def _median(xs):
    if not xs:
        return float("nan")
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def analyze(records, reference=DEFAULT_REFERENCE, group_by=None,
            tol=DEFAULT_TOL, runs=None, verbose=True, vacuous=False,
            common=False, sandwich=None):
    """Score every run against ``reference``. Returns (rows, violations):
    rows are dicts (one per group and run, registry order), violations
    (benchmark, K, instance, run, atom, endpoint, value, bound) tuples.

    The time limit is per instance, and a global-solver run whose marginals
    are not all certified is a TIMEOUT. Solved counts and times use that
    status. The reference still contributes its CERTIFIED endpoints from a
    timeout record (a certified endpoint is the exact value whether or not the
    other endpoints finished), and its uncertified CJT endpoints contribute
    sound brackets (``reference_bracket``): bracket violations and the
    bounds mae_all_lo / mae_all_hi on the error over all endpoints. Scored
    runs need an ok record. ``common``: score only instances on which every
    scored run has an ok record (the same instances for every method).
    ``sandwich`` (a run name, e.g. "cdve"): on the ``SANDWICH_SETS``, pin
    uncertified reference endpoints by that inner run (``apply_sandwich``);
    the run itself is not scored on the endpoints it pinned. ``ref_cov``
    then counts pinned endpoints, ``ref_cov_solver`` only certified ones."""
    parse_run(reference)                       # validates the name
    fields = list(group_by or ("benchmark", "evidence", "size"))
    for f in fields:
        if f not in _GROUP_FIELDS:
            raise ValueError(f"unknown group field {f!r}; use {_GROUP_FIELDS}")

    by_inst = defaultdict(dict)
    solved = defaultdict(Counter)
    for rec in records:
        if runs is not None and rec["run"] not in runs \
                and rec["run"] != reference:
            continue
        rec = dict(rec)
        _normalize_status(rec)
        solved[_group_key(rec, fields) + (rec["run"],)][rec["status"]] += 1
        by_inst[_instance_key(rec)][rec["run"]] = rec
    scored_runs = ({r for r in runs if r != reference} if runs is not None
                   else {r["run"] for r in records if r["run"] != reference})
    # reference coverage per group: certified endpoints / all endpoints, and
    # instances fully certified
    cov = defaultdict(lambda: [0, 0, 0, 0, 0, 0])

    stats = defaultdict(_new_stats)
    ref_times = defaultdict(list)
    violations = []
    for (bench, k, inst), all_recs in sorted(by_inst.items()):
        raw_ref = all_recs.get(reference)
        exemplar = raw_ref or next(iter(all_recs.values()))
        gk = _group_key(exemplar, fields)
        n_end = max(requested_endpoint_count(r) for r in all_recs.values())
        ref = raw_ref if raw_ref and raw_ref.get("status") in ("ok", "timeout") \
            and raw_ref.get("marginals") else None
        if ref is None:
            cov[gk][1] += n_end
            cov[gk][3] += 1
            continue
        recs = {name: r for name, r in all_recs.items()
                if r.get("status") == "ok" or name == reference}
        ev_ref = set(ref.get("evidence") or {})
        n_solver = sum(int(c) for atom in ref.get("marginals", {})
                       if atom not in ev_ref for c in _cert(ref, atom))
        if sandwich and recs.get(sandwich) is not None \
                and SANDWICH_SETS.match(bench):
            ref = apply_sandwich(ref, recs[sandwich], tol)
        pinned = ref.get("_pinned") or set()
        n_cert = 0
        for atom in ref.get("marginals", {}):
            if atom in ev_ref:
                continue
            lo_c, hi_c = _cert(ref, atom)
            n_cert += int(lo_c) + int(hi_c)
        c4 = cov[gk]
        c4[0] += n_cert
        c4[1] += n_end
        c4[2] += int(n_end > 0 and n_cert == n_end)
        c4[3] += 1
        c4[4] += n_solver
        c4[5] += len(pinned)
        ref_times[gk].append(ref.get("total_time", 0.0))
        if common and not scored_runs <= set(recs):
            continue
        evidence = set(ref.get("evidence") or {})
        cve_rec = recs.get("cve")
        # The vacuous answer [0, 1] for every atom (review C2): how much of a
        # method's accuracy is explained by near-vacuous reference intervals.
        if vacuous:
            recs = dict(recs)
            recs[VACUOUS] = {"run": VACUOUS, "marginals": {
                a: {"lower": [0.0, 0.0], "upper": [1.0, 1.0]}
                for a in ref.get("marginals", {})}}
            solved[_group_key(ref, fields) + (VACUOUS,)]["ok"] += 1
        for name, rec in recs.items():
            if name == reference:
                continue
            s = stats[gk + (name,)]
            s["instances"].add(inst)
            s["build"].append(rec.get("build_time", 0.0))
            s["run"].append(rec.get("run_time", 0.0))
            s["total"].append(rec.get("total_time", 0.0))
            if rec.get("induced_width") is not None:
                s["iw"].append(rec["induced_width"])
            for atom in ref.get("marginals", {}):
                if atom in evidence:
                    continue
                r, a = _interval(ref, atom), _interval(rec, atom)
                if r is None or a is None:
                    continue
                s["atoms"] += 1
                lo_ok, hi_ok = _cert(ref, atom)
                if name == sandwich:
                    # an endpoint this run pinned is not a test of it
                    lo_ok = lo_ok and (atom, "min") not in pinned
                    hi_ok = hi_ok and (atom, "max") not in pinned
                if lo_ok:
                    s["lb"].append(abs(r[0] - a[0]))
                    s["inst_err"][bootstrap_cluster_key((bench, k, inst))].append(abs(r[0] - a[0]))
                if hi_ok:
                    s["ub"].append(abs(a[1] - r[1]))
                    s["inst_err"][bootstrap_cluster_key((bench, k, inst))].append(abs(a[1] - r[1]))
                # every endpoint, uncertified ones through their bracket
                for k_, sense, ok_, av, rv in ((0, "min", lo_ok, a[0], r[0]),
                                               (1, "max", hi_ok, a[1], r[1])):
                    if ok_:
                        s["err_all_lo"].append(abs(av - rv))
                        s["err_all_hi"].append(abs(av - rv))
                        continue
                    b = reference_bracket(ref, atom, sense)
                    if b is None:
                        continue
                    e_lo, e_hi = _bracket_err(av, b)
                    s["err_all_lo"].append(e_lo)
                    s["err_all_hi"].append(e_hi)
                    s["bracketed"] += 1
                    for end, val, bound in _bracket_violations(
                            rec, atom, sense, av, b, tol):
                        s["viol"] += 1
                        violations.append((bench, k, os.path.basename(inst),
                                           name, atom, end, val, bound))
                if lo_ok and hi_ok:
                    s["refw"].append(r[1] - r[0])
                    if r[1] - r[0] > 1e-12:
                        s["nerr"].append(0.5 * (abs(r[0] - a[0]) +
                                                abs(a[1] - r[1]))
                                         / (r[1] - r[0]))
                if lo_ok and hi_ok:
                    s["outer"].append(int(a[0] <= r[0] + tol and
                                          a[1] >= r[1] - tol))
                    s["inner"].append(int(a[0] >= r[0] - tol and
                                          a[1] <= r[1] + tol))
                    if r[1] - r[0] > 1e-12:
                        s["wr"].append((a[1] - a[0]) / (r[1] - r[0]))
                for v in check_guarantee(rec, ref, cve_rec, atom, tol):
                    s["viol"] += 1
                    violations.append((bench, k, os.path.basename(inst), name,
                                       atom) + v)
        # Cross-engine check, independent of the reference: CVE (and IVBP
        # when it reports exact) is exact for the strong extension and CDVE is
        # inner for it, so their intervals must contain CDVE's on every atom.
        # A miss certifies a numerical error in the exact engine (the strong-
        # evidence bug of review M2 produced exactly such misses).
        cdve_rec = recs.get("cdve")
        if cdve_rec is not None:
            for name, rec in recs.items():
                if name == "cdve" or name == reference:
                    continue
                g = guarantee(name)
                if not (g == "exact_se" or
                        (g == "exact_poly" and rec.get("ivbp_exact"))):
                    continue
                for atom in rec.get("marginals", {}):
                    if atom in evidence:
                        continue
                    a, c = _interval(rec, atom), _interval(cdve_rec, atom)
                    if a is None or c is None:
                        continue
                    for end, val, bound, bad in (
                            ("lower-vs-cdve", a[0], c[0], a[0] > c[0] + tol),
                            ("upper-vs-cdve", a[1], c[1], a[1] < c[1] - tol)):
                        if bad:
                            stats[gk + (name,)]["viol"] += 1
                            violations.append((bench, k,
                                               os.path.basename(inst), name,
                                               atom, end, val, bound))

    rows = []
    keys = sorted(set(stats) | {key for key in solved if key[-1] != reference},
                  key=lambda k: (k[:-1], order_key(k[-1])))
    for key in keys:
        s = stats[key]
        gk, name = key[:-1], key[-1]
        c = solved.get(key, Counter())
        row = {f: v for f, v in zip(fields, gk)}
        row.update({
            "run": name, "label": label(name), "guarantee": guarantee(name),
            "reference": reference, "n_instances": len(s["instances"]),
            "n_atoms": s["atoms"],
            "mae_lb": _mean(s["lb"]), "std_lb": _std(s["lb"]),
            "max_lb": max(s["lb"]) if s["lb"] else float("nan"),
            "mae_ub": _mean(s["ub"]), "std_ub": _std(s["ub"]),
            "max_ub": max(s["ub"]) if s["ub"] else float("nan"),
            "outer": _mean(s["outer"]), "inner": _mean(s["inner"]),
            "wr": _mean(s["wr"]), "viol": s["viol"],
            "ok": c["ok"], "timeout": c["timeout"], "memory": c["memory"],
            "error": c["error"],
            "build_t": _mean(s["build"]), "run_t": _mean(s["run"]),
            "total_t": _mean(s["total"]), "std_total_t": _std(s["total"]),
            "ref_t": _mean(ref_times[gk]),
            "iw": _mean(s["iw"]) if s["iw"] else None,
            # review C2/M7: how informative the reference is, a width-
            # normalized error, and an instance-level 95% CI of the MAE
            "ref_w_med": _median(s["refw"]),
            "ref_w_ge08": (_mean([int(w >= 0.8) for w in s["refw"]])
                           if s["refw"] else float("nan")),
            "nmae": _mean(s["nerr"]),
            # per-instance time limit: reference coverage of the group and
            # error bounds over ALL endpoints (uncertified ones bracketed)
            "ref_cov": (cov[gk][0] / cov[gk][1] if cov[gk][1]
                        else float("nan")),
            "ref_full": (cov[gk][2] / cov[gk][3] if cov[gk][3]
                         else float("nan")),
            "ref_cov_solver": (cov[gk][4] / cov[gk][1] if cov[gk][1]
                               else float("nan")),
            "n_pinned": cov[gk][5],
            "population_instances": cov[gk][3],
            "population_endpoints": cov[gk][1],
            "n_bracketed": s["bracketed"],
            "mae_all_lo": _mean(s["err_all_lo"]),
            "mae_all_hi": _mean(s["err_all_hi"]),
        })
        row["mae_ci_lo"], row["mae_ci_hi"] = _bootstrap_ci(s["inst_err"])
        rows.append(row)
    if verbose:
        _print(rows, fields, reference, violations)
    return rows, violations


def merge_resolved(records, reference, resolved):
    """Overlay the endpoints certified by a re-solve run (``resolved``, e.g.
    ``cjt_scip_ps1800`` from resolve_uncertified.py, which re-solves the
    uncertified endpoints of ``reference``, possibly one atom per record)
    onto the matching ``reference`` records: each such endpoint takes the
    re-solved value and becomes certified. Works for CJT (``cjt_solves``)
    and exact (``exact_status``) references. Returns the number of endpoints
    upgraded."""
    res = {}
    for r in records:
        if r.get("run") == resolved and r.get("status") == "ok":
            res.setdefault(_instance_key(r), []).append(r)
    n = 0
    for rec in records:
        if rec.get("run") != reference or rec.get("status") != "ok":
            continue
        for new in res.get(_instance_key(rec), []):
            if rec.get("cjt_solves"):
                idx = {(s["atom"], s["sense"]): s for s in rec["cjt_solves"]}
                for s in new.get("cjt_solves", []):
                    old = idx.get((s["atom"], s["sense"]))
                    if old is None or old.get("certified") \
                            or not s.get("certified"):
                        continue
                    # The new endpoint must keep its own selected-attempt
                    # provenance. Updating a few fields left stale cuts (and
                    # primals) behind when the replacement added no cut.
                    provenance = cut_provenance(new, s)
                    old.clear()
                    old.update(s)
                    if provenance["application"] != "unknown":
                        old["cut_applied"] = provenance["application"] == "applied"
                        old["independent_of_cve"] = provenance["application"] == "no_cut"
                    else:
                        old["cut_provenance_schema"] = "unknown-after-merge"
                    n += _copy_endpoint(rec, new, s["atom"], s["sense"])
            elif rec.get("exact_status") and new.get("exact_status"):
                for atom, st in new["exact_status"].items():
                    old = rec["exact_status"].get(atom)
                    if old is None:
                        continue
                    for sense in ("min", "max"):
                        if old.get(sense) == "confirmed" \
                                or st.get(sense) != "confirmed":
                            continue
                        old[sense] = "confirmed"
                        n += _copy_endpoint(rec, new, atom, sense)
    return n


def inconsistent_answers(records, cons):
    """{run: number of certified-inconsistent instances (D_LCN empty) on which
    the run returned an informative (non-vacuous) answer} (review M5)."""
    out = {}
    for r in records:
        key = (r.get("benchmark", "?"), r.get("instance"))
        if cons.get(key) != "inconsistent" or r.get("status") != "ok":
            continue
        informative = any(
            float(m["lower"][1]) > 1e-6 or float(m["upper"][1]) < 1 - 1e-6
            for a, m in (r.get("marginals") or {}).items()
            if a not in (r.get("evidence") or {}))
        if informative:
            out[r["run"]] = out.get(r["run"], 0) + 1
    return out


def _copy_endpoint(rec, new, atom, sense):
    m = rec["marginals"].get(atom)
    nm = new["marginals"].get(atom)
    if m is None or nm is None:
        return 0
    key = "lower" if sense == "min" else "upper"
    m[key] = list(nm[key])
    return 1


def check_duals(records, reference="cjt_scip", exact="cve", tol=DEFAULT_TOL,
                pattern="_fr"):
    """Second-reference check of the CJT endpoints (review M5).

    On benchmarks whose name contains ``pattern`` (the fully realizable sets,
    where prop:suff + thm:cve make CVE EXACT for D_LCN), every certified CJT
    endpoint must equal CVE's value, and every uncertified one, which CJT
    reports by its dual bound, must lie on the outer side of it (lower <=,
    upper >=). Returns a summary dict with the counts and the distribution of
    |CJT - CVE| over the uncertified endpoints, plus the offending endpoints."""
    by_inst = defaultdict(dict)
    for rec in records:
        if rec.get("status") == "ok" and pattern in str(rec.get("benchmark")):
            by_inst[_instance_key(rec)][rec["run"]] = rec
    n_cert = n_unc = 0
    bad, gaps = [], []
    for (bench, k, inst), recs in sorted(by_inst.items()):
        ref, cve = recs.get(reference), recs.get(exact)
        if ref is None or cve is None:
            continue
        cert = certified_endpoints(ref) or {}
        evidence = set(ref.get("evidence") or {})
        for atom in ref.get("marginals", {}):
            if atom in evidence:
                continue
            r, c = _interval(ref, atom), _interval(cve, atom)
            if r is None or c is None:
                continue
            lo_ok, hi_ok = cert.get(atom, (False, False))
            for end, rv, cv, ok, outer in (
                    ("lower", r[0], c[0], lo_ok, r[0] <= c[0] + tol),
                    ("upper", r[1], c[1], hi_ok, r[1] >= c[1] - tol)):
                if ok:
                    n_cert += 1
                    if abs(rv - cv) > tol:
                        bad.append((bench, k, os.path.basename(inst), atom,
                                    end, "certified-mismatch", rv, cv))
                else:
                    n_unc += 1
                    gaps.append(abs(rv - cv))
                    if not outer:
                        bad.append((bench, k, os.path.basename(inst), atom,
                                    end, "dual-wrong-side", rv, cv))
    gaps.sort()
    q = (lambda f: gaps[min(len(gaps) - 1, int(f * len(gaps)))]
         if gaps else float("nan"))
    return {"certified": n_cert, "uncertified": n_unc, "bad": bad,
            "gap_median": q(0.5), "gap_p90": q(0.9),
            "gap_max": gaps[-1] if gaps else float("nan")}


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _print(rows, fields, reference, violations, max_viol=20):
    print(f"Reference: {reference}  ({label(reference)}; certified endpoints, "
          f"also from timeout records; ref_cov = certified share of its "
          f"endpoints, mae_all = bounds on the error over all endpoints)\n")
    head = [f[:5] for f in fields] + ["run", "inst", "atoms", "mae_lb",
                                      "mae_ub", "max_lb", "max_ub", "outer",
                                      "inner", "wr", "viol", "solved",
                                      "total_t", "ref_t", "ref_cov",
                                      "mae_all"]
    lines = []
    for r in rows:
        solved = f"{r['ok']}/{r['ok'] + r['timeout'] + r['memory'] + r['error']}"
        lines.append([str(r[f]) for f in fields] + [
            r["run"], str(r["n_instances"]), str(r["n_atoms"]),
            _fmt(r["mae_lb"]), _fmt(r["mae_ub"]), _fmt(r["max_lb"]),
            _fmt(r["max_ub"]), _fmt(r["outer"], 3), _fmt(r["inner"], 3),
            _fmt(r["wr"], 3), str(r["viol"]), solved, _fmt(r["total_t"], 3),
            _fmt(r["ref_t"], 3), _fmt(r["ref_cov"], 3),
            f"[{_fmt(r['mae_all_lo'])}, {_fmt(r['mae_all_hi'])}]"])
    widths = [max(len(h), *(len(x[i]) for x in lines)) if lines else len(h)
              for i, h in enumerate(head)]
    print("  ".join(h.rjust(w) for h, w in zip(head, widths)))
    print("-" * (sum(widths) + 2 * len(widths)))
    for x in lines:
        print("  ".join(c.rjust(w) for c, w in zip(x, widths)))
    if violations:
        print(f"\n{len(violations)} guarantee violation(s) (first "
              f"{min(max_viol, len(violations))}); expected only on "
              f"non-family-realizable instances:")
        for v in violations[:max_viol]:
            b, k, inst, name, atom, end, val, bound = v
            print(f"  {b}/ev{k} {inst} {name} {atom} {end}: {val:.6f} vs "
                  f"{bound:.6f}")


# ----------------------------------------------------------------------
# Output files
# ----------------------------------------------------------------------

def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 8) if isinstance(v, float) else v)
                        for k, v in r.items()})


def write_violations(violations, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "evidence_level", "instance", "run", "atom",
                    "endpoint", "value", "bound"])
        w.writerows(violations)


def _tex(v, nd):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_latex(rows, path, fields, reference):
    """Two tables: means (MAE, containment, time) and spreads (std)."""
    group_cols = [f for f in fields if f != "instance"] or fields
    def table(f, cols, caption):
        f.write("\\begin{table}[ht]\n\\centering\n\\scriptsize\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write("\\begin{tabular}{" + "l" * (len(group_cols) + 1) +
                "r" * len(cols) + "}\n\\toprule\n")
        f.write(" & ".join([c.capitalize() for c in group_cols] + ["Method"] +
                           [c[1] for c in cols]) + " \\\\\n\\midrule\n")
        prev = None
        for r in rows:
            g = tuple(r[c] for c in group_cols)
            if prev is not None and g != prev:
                f.write("\\midrule\n")
            cells = [str(r[c]) if g != prev else "" for c in group_cols]
            prev = g
            cells.append(label(r["run"], latex=True))
            cells += [_tex(r[c[0]], c[2]) for c in cols]
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
    with open(path, "w") as f:
        ref = label(reference, latex=True)
        table(f, [("mae_lb", "MAE$_{lb}$", 4), ("mae_ub", "MAE$_{ub}$", 4),
                  ("outer", "outer", 3), ("inner", "inner", 3),
                  ("viol", "viol.", 0), ("total_t", "time (s)", 2)],
              f"Error metrics vs.\\ {ref} (certified endpoints).")
        table(f, [("std_lb", "std$_{lb}$", 4), ("std_ub", "std$_{ub}$", 4),
                  ("max_lb", "max$_{lb}$", 4), ("max_ub", "max$_{ub}$", 4),
                  ("std_total_t", "std time", 2)],
              f"Spread of the errors vs.\\ {ref}.")


def main():
    p = argparse.ArgumentParser(
        description="Score runs against a reference run.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--reference", default=DEFAULT_REFERENCE, metavar="RUN",
                   help=f"reference run (default {DEFAULT_REFERENCE}); one of "
                        + ", ".join(RUNS) + ", ...")
    p.add_argument("--runs", nargs="+", default=None, metavar="RUN",
                   help="restrict to these runs (default: all present)")
    p.add_argument("--group-by", default="benchmark,evidence,size",
                   help="comma list of " + ", ".join(_GROUP_FIELDS))
    p.add_argument("--tol", type=float, default=DEFAULT_TOL)
    p.add_argument("--output", default=None, help="CSV of the rows")
    p.add_argument("--latex", default=None, help="LaTeX tables")
    p.add_argument("--violations", default=None,
                   help="CSV of every guarantee violation")
    p.add_argument("--vacuous", action="store_true",
                   help="add the vacuous answer [0, 1] for every atom as a "
                        "baseline row (how much accuracy the reference width "
                        "alone explains)")
    p.add_argument("--resolved", default=None, nargs="+", metavar="RUN",
                   help="re-solve run(s) (e.g. cjt_scip_ps1800) whose "
                        "certified endpoints replace the reference's "
                        "uncertified ones, applied in the order given")
    p.add_argument("--duals-csv", default=None,
                   help="with --check-duals: write the problem endpoints as a "
                        "CSV for resolve_uncertified.py plan-violations")
    p.add_argument("--common", action="store_true",
                   help="score only instances on which every scored run has "
                        "an ok record (the same instances for every method)")
    p.add_argument("--distrust-cuts", action="store_true",
                   help="retain CJT certificates/brackets only when no CVE "
                        "objective cut was applied; exclude nonbinding cuts "
                        "and endpoints with unknown cut provenance too")
    p.add_argument("--sandwich-inner", default=None, metavar="RUN",
                   help="pin uncertified reference endpoints where the "
                        "reference's sound bracket and RUN's attained value "
                        "(an inner run, e.g. cdve) meet within --tol; only on "
                        "the fully realizable DAG sets (SANDWICH_SETS), where "
                        "RUN is inner for D_LCN. Adds ref_cov_solver and "
                        "n_pinned")
    p.add_argument("--check-duals", action="store_true",
                   help="on the fully realizable *_fr sets, check every CJT "
                        "endpoint against exact CVE: certified ones must "
                        "match, uncertified (dual-bound) ones must be outer")
    args = p.parse_args()
    try:
        parse_run(args.reference)
        for r in args.runs or []:
            parse_run(r)
    except ValueError as e:
        p.error(str(e))

    global TRUST_CUTS
    TRUST_CUTS = not args.distrust_cuts
    records, skipped = load_records(args.results_dir)
    for resolved in args.resolved or []:
        n_up = merge_resolved(records, args.reference, resolved)
        print(f"[resolved] {n_up} endpoint(s) of {args.reference} certified "
              f"by {resolved}\n")
        records = [r for r in records if r.get("run") != resolved]
    cons = load_consistency(args.results_dir)
    if cons:
        bad = inconsistent_answers(records, cons)
        n_inc = sum(1 for v in cons.values() if v == "inconsistent")
        print(f"[consistency] {len(cons)} instance(s) checked: {n_inc} "
              f"inconsistent, "
              f"{sum(1 for v in cons.values() if v == 'consistent')} "
              f"consistent, "
              f"{sum(1 for v in cons.values() if v == 'unknown')} unknown")
        for (run, n_ans) in sorted(bad.items()):
            print(f"    {run}: informative answer on {n_ans} inconsistent "
                  f"instance(s)")
        print()
        # Inconsistent instances have no reference: drop them from scoring.
        records = [r for r in records if cons.get(
            (r.get("benchmark", "?"), r.get("instance"))) != "inconsistent"]
    if args.check_duals:
        d = check_duals(records, reference=args.reference, tol=args.tol)
        print(f"[duals] certified {d['certified']}, uncertified "
              f"{d['uncertified']} (|CJT - CVE|: median {d['gap_median']:.4g},"
              f" p90 {d['gap_p90']:.4g}, max {d['gap_max']:.4g}); "
              f"{len(d['bad'])} problem endpoint(s)")
        for b in d["bad"][:20]:
            print("   ", b)
        print()
        if args.duals_csv:
            with open(args.duals_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["benchmark", "evidence_level", "instance", "run",
                            "atom", "detail"])
                for b in d["bad"]:
                    w.writerow([b[0], b[1], b[2], args.reference, b[3],
                                " ".join(map(str, b[4:]))])
    if skipped:
        print(f"[note] skipped {skipped} record(s) without a 'run' field "
              f"(pre-revision logs)\n")
    fields = [f.strip() for f in args.group_by.split(",") if f.strip()]
    if args.sandwich_inner:
        parse_run(args.sandwich_inner)
    rows, viol = analyze(records, reference=args.reference, group_by=fields,
                         tol=args.tol, runs=args.runs, vacuous=args.vacuous,
                         common=args.common, sandwich=args.sandwich_inner)
    if not rows:
        print(f"No instance has a successful '{args.reference}' record.")
        return
    if args.output:
        write_csv(rows, args.output)
        print(f"\nSaved CSV to {args.output}")
    if args.latex:
        write_latex(rows, args.latex, fields, args.reference)
        print(f"Saved LaTeX to {args.latex}")
    if args.violations:
        write_violations(viol, args.violations)
        print(f"Saved violations to {args.violations}")


if __name__ == "__main__":
    main()
