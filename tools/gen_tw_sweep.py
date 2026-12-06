"""Generate the instance sets of the treewidth sweep
(docs/research-chain-lcn/icml2027/TREEWIDTH_SWEEP_PLAN.md) and write the exact
moral treewidth of every sweep instance.

Sets (all dense: one sentence per full parent configuration, half-width 0.1,
two extra bounds on root priors; family-realizable and DAG-structured):

  A  ktree_sweep_fr_ar      k = 1..6, n in {20, 50}       (exists, unchanged)
     ktree_sweep_k78_fr_ar  k = 7, 8, n in {20, 50}       (new; same recipe)
     ktree_sweep_k910_fr_ar k = 9, 10, n in {20, 50}      (k-tree-only sweep,
                            2026-12-06; same recipe)
  B  lattice_sweep_fr_ar    r x c lattice DAG, in-degree <= 2, tw = r:
                            n ~ 60 for r = 1..8, n ~ 30 for r = 1..5 (new)
  C  dag_tw_sweep_fr_ar     dag-fr, <= 3 parents, caps 4-6 (exists, unchanged)
     dag_tw_sweep2_fr_ar    dag-fr top-up, rejection on the EXACT width:
                            10 per (tw, n) for tw = 4..8, n in {50, 100},
                            minus what dag_tw_sweep_fr_ar already has (new)

New instances go to NEW directories: adding files to an existing set would
change its shard numbering (one shard per instance) and orphan the records
the sweep reuses. Every set gets a TREEWIDTH.csv (file, n, tw, tw_lower,
tw_upper, source) and the new ones a MANIFEST.json (commands, seeds, commit).

    python tools/gen_tw_sweep.py [--sets ktree78 ktree910 lattice dag2 csv]
                                 [--csv-sets SET ...] [--dry-run]
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lcn.benchmarks.generator import Generator
from lcn.benchmarks.treewidth import moral_graph, treewidth_bounds
from lcn.core.model import LCN

BENCH = os.path.join(REPO, "benchmarks")
SEED = 42
DAG_SEED = 43          # NOT 42: seed 42 at cap 6 re-creates the existing set
EPS = 0.1
PER_CELL = 10
# Sweep B cells: rows r -> sizes (n = r * c, c >= r)
LATTICE_CELLS = {1: [30, 60], 2: [30, 60], 3: [30, 60], 4: [32, 60],
                 5: [30, 60], 6: [60], 7: [63], 8: [64]}
DAG_TW = range(4, 9)
DAG_N = (50, 100)


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=False,
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _cli(args, out_dir):
    cmd = [sys.executable, "-m", "lcn.benchmarks.gen_benchmarks",
           "--output-dir", out_dir, "--verbosity", "0"] + args
    subprocess.run(cmd, cwd=REPO, check=True)
    return "python -m lcn.benchmarks.gen_benchmarks " + " ".join(args)


def _move_all(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    moved = []
    for f in sorted(glob.glob(os.path.join(src_dir, "*.lcn"))):
        dst = os.path.join(dst_dir, os.path.basename(f))
        if os.path.exists(dst):
            raise SystemExit(f"{dst} exists; refusing to overwrite")
        shutil.move(f, dst)
        moved.append(os.path.basename(f))
    return moved


def _write_manifest(dst_dir, info):
    info = dict(info, commit=_commit(),
                created=time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(dst_dir, "MANIFEST.json"), "w") as f:
        json.dump(info, f, indent=2)


# k-tree sets beyond the original k = 1..6: name -> k values
KTREE_SETS = {"ktree78": ("ktree_sweep_k78_fr_ar", (7, 8)),
              "ktree910": ("ktree_sweep_k910_fr_ar", (9, 10))}


def gen_ktree(which, dry):
    name, ks = KTREE_SETS[which]
    dst = os.path.join(BENCH, name)
    cmds = []
    for k in ks:
        args = ["--types", "ktree-fr", "--k", str(k), "--sizes", "20", "50",
                "--num-instances", str(PER_CELL), "--epsilon", str(EPS),
                "--all-rows", "--seed", str(SEED)]
        if dry:
            print(f"{which}:", args)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            cmds.append(_cli(args, tmp))
            _move_all(os.path.join(tmp, "ktree_fr"), dst)
    if not dry:
        _write_manifest(dst, {"sweep": "A", "commands": cmds,
                              "recipe": "same as ktree_sweep_fr_ar (verified "
                                        "to reproduce its files at k = 2)"})


def gen_lattice(dry):
    dst = os.path.join(BENCH, "lattice_sweep_fr_ar")
    cmds = []
    for r, sizes in LATTICE_CELLS.items():
        for n in sizes:
            assert n % r == 0 and n // r >= r, (r, n)
        args = ["--types", "lattice-fr", "--rows", str(r), "--sizes"] + \
            [str(n) for n in sizes] + \
            ["--num-instances", str(PER_CELL), "--epsilon", str(EPS),
             "--all-rows", "--seed", str(SEED)]
        if dry:
            print("lattice:", args)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            cmds.append(_cli(args, tmp))
            _move_all(os.path.join(tmp, "lattice_fr"), dst)
    if not dry:
        _write_manifest(dst, {"sweep": "B", "commands": cmds,
                              "cells": LATTICE_CELLS})


def _load(path):
    lcn = LCN()
    with contextlib.redirect_stdout(io.StringIO()):
        lcn.from_lcn(file_name=path)
    return lcn


def _exact_tw(lcn):
    return treewidth_bounds(moral_graph(lcn))["exact"]


def gen_dag2(dry):
    """dag-fr top-up with rejection on the exact moral treewidth."""
    have = {}
    for f in glob.glob(os.path.join(BENCH, "dag_tw_sweep_fr_ar", "*.lcn")):
        lcn = _load(f)
        key = (_exact_tw(lcn), len(lcn.atoms))
        have[key] = have.get(key, 0) + 1
    dst = os.path.join(BENCH, "dag_tw_sweep2_fr_ar")
    gen = Generator(seed=DAG_SEED)
    log = []
    for tw in DAG_TW:
        for n in DAG_N:
            need = PER_CELL - have.get((tw, n), 0)
            if need <= 0:
                continue
            # basenames unique across both DAG sets (evidence is drawn per
            # file name). The old set names files by CAP (tw4-6, _1.._10 per
            # cap and n); here the name carries the exact width, numbered
            # from 11 where the old set has that cap
            start = PER_CELL + 1 if tw <= 6 else 1
            if dry:
                print(f"dag2: tw={tw} n={n}: {need} instance(s), "
                      f"files _{start}..")
                continue
            os.makedirs(dst, exist_ok=True)
            got, tries, rejected = 0, 0, {}
            while got < need:
                tries += 1
                if tries > 200 * need:
                    raise SystemExit(f"dag2 tw={tw} n={n}: only {got}/{need} "
                                     f"after {tries} candidates ({rejected})")
                with contextlib.redirect_stdout(io.StringIO()):
                    cand = gen.generate(
                        num_vars=n, graph_type="dag-fr", num_instances=1,
                        max_vars_per_sentence=3, num_extras=2, epsilon=EPS,
                        max_parents=3, max_treewidth=tw, all_rows=True,
                        verbosity=0)
                if not cand:
                    continue
                w = _exact_tw(cand[0])
                if w != tw:
                    rejected[w] = rejected.get(w, 0) + 1
                    continue
                name = f"dag_fr_tw{tw}_ar_n{n}_{start + got}.lcn"
                path = os.path.join(dst, name)
                if os.path.exists(path):
                    raise SystemExit(f"{path} exists; refusing to overwrite")
                gen.save(cand[0], path)
                got += 1
            log.append({"tw": tw, "n": n, "generated": got,
                        "candidates": tries,
                        "rejected_by_width": {str(k): v for k, v in
                                              sorted(rejected.items(),
                                                     key=lambda x: str(x[0]))}})
            print(f"dag2: tw={tw} n={n}: {got} kept of {tries} candidates")
    if not dry and log:
        _write_manifest(dst, {
            "sweep": "C (top-up)", "seed": DAG_SEED, "graph_type": "dag-fr",
            "max_parents": 3, "epsilon": EPS, "num_extras": 2,
            "all_rows": True, "accept": "exact moral treewidth == cap "
                                        "(treewidth_bounds lower == upper)",
            "existing_counts": {f"tw{k[0]}_n{k[1]}": v
                                for k, v in sorted(have.items(),
                                                   key=lambda x: x[0])},
            "cells": log})


def write_csv(set_name):
    d = os.path.join(BENCH, set_name)
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.lcn"))):
        base = os.path.basename(f)
        lcn = _load(f)
        m = re.search(r"_r(\d+)_", base) if base.startswith("lattice") \
            else None
        k = re.search(r"ktree_fr_k(\d+)_", base)
        known = int(m.group(1)) if m else (int(k.group(1)) if k else 0)
        b = treewidth_bounds(moral_graph(lcn), known_lower=known)
        if m:
            # tw = r by construction (r x r grid subgraph; column order);
            # the generic lower bound is weak on lattices
            src, tw = "construction", int(m.group(1))
        elif k:
            src, tw = "construction", int(k.group(1))
        else:
            src, tw = "bounds", b["exact"]
        rows.append({"file": base, "n": len(lcn.atoms), "tw": tw,
                     "tw_lower": b["lower"], "tw_upper": b["upper"],
                     "source": src})
        if tw is not None and not b["lower"] <= tw <= b["upper"]:
            raise SystemExit(f"{base}: tw {tw} outside bounds {b}")
    with open(os.path.join(d, "TREEWIDTH.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{set_name}: {len(rows)} instance(s), "
          f"{sum(r['tw'] is None for r in rows)} without an exact width")


SWEEP_SETS = ["ktree_sweep_fr_ar", "ktree_sweep_k78_fr_ar",
              "ktree_sweep_k910_fr_ar", "lattice_sweep_fr_ar", "dag_tw_sweep_fr_ar",
              "dag_tw_sweep2_fr_ar"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+",
                   default=["ktree78", "lattice", "dag2", "csv"],
                   choices=["ktree78", "ktree910", "lattice", "dag2", "csv"])
    p.add_argument("--csv-sets", nargs="+", default=SWEEP_SETS,
                   choices=SWEEP_SETS,
                   help="sets whose TREEWIDTH.csv the csv step (re)writes")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    for which in KTREE_SETS:
        if which in a.sets:
            gen_ktree(which, a.dry_run)
    if "lattice" in a.sets:
        gen_lattice(a.dry_run)
    if "dag2" in a.sets:
        gen_dag2(a.dry_run)
    if "csv" in a.sets and not a.dry_run:
        for s in a.csv_sets:
            if glob.glob(os.path.join(BENCH, s, "*.lcn")):
                write_csv(s)


if __name__ == "__main__":
    main()
