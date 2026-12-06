# Treewidth sweep: every method as a function of the instance treewidth (plan, 2026-12-05)

Addresses REVIEW.md C2(b)/M1 ("treewidth is capped at 3, so the O(n·2^{w+1}) claim is never tested against w") for **all** methods. Today the paper reports its sweeps for CJT only (appendix "Treewidth" paragraph, `\clssweep…` macros).

## 1. What the existing sweeps already show (records in `results/{ktree_sweep_fr_ar,dag_tw_sweep_fr_ar}/ev0`)

Each sweep has 8 runs (`cjt_scip`, `cjt_ipopt`, `ariel`, `cve`, `cve_eps_0.1`, `ivbp`, `cdve`, `l2u`) with 10 instances per cell. MAE is measured against the certified `cjt_scip` endpoints.

**Dense k-trees** (`ktree_fr_k{k}_ar`, CJT program linear, all endpoints certified):

| k | n | CJT (SCIP) | CVE | IVBP / L2U | CDVE | ARIEL |
|---|---|---|---|---|---|---|
| 1 | 50 | 9 s | 2 s, exact | 1 s, exact | 2 s, exact | 94 s, exact |
| 2 | 50 | 12 s | 0/10 (memory) | 3 s, MAE 0.022 | 4 s, 0.000 | 158 s, 0.067 |
| 3 | 50 | 16 s | 0/10 | 11 s, 0.041 | 13 s, 0.000 | 188 s, 0.171 |
| 4 | 50 | 32 s | 0/10 | 63 s, 0.051 | 61 s, 0.000 | 203 s, 0.223 |
| 5 | 50 | 72 s | 0/10 | 446 s, 0.052 | 422 s, 0.000 | 447 s, 0.247 |
| 6 | 50 | 169 s | 0/10 | 3446 s (9/10), 0.064 | 3390 s (9/10), 0.000 | 732 s, 0.256 |

**Dense DAGs** (`dag_fr_tw{4,5,6}_ar`, ≤ 3 parents): CJT (SCIP) certifies 0/90 instances and 22–42% of the endpoints. CVE fails on all 90 (MemoryError). IVBP, L2U and CDVE take 2–14 s at every cap, with MAE ≤ 0.011. ARIEL takes 40–300 s, MAE ≤ 0.032.

**Why the existing sweeps can't answer the question:**
1. **On k-trees, treewidth = in-degree.** At k = 6, n = 50, IVBP spends 3308 s of 3446 s in the *compile* stage (n · 2^k local rows, each solved by two LPs) and 137 s in inference; CDVE spends 20 s in inference. The growth of the compiled methods is therefore compile cost in the family size, not the treewidth.
2. **The DAG caps are not the treewidth.** At cap 6 the achieved width is 3–6 (CVE/CDVE induced width), and it varies with n. The x-axis has to be the *measured* width.
3. **The DAG sweep mixes two causes.** Fill-in brings 492 bilinear rows at n = 100. The DAG sweep therefore tests nonconvexity, while the k-tree sweep tests width with a linear program. Neither varies the width alone at a fixed in-degree.
4. **CVE has crashes besides real memory-outs.** 37 records give `ValueError: maximum supported dimension for an ndarray is currently 64, found 65` (a dense `(m, *cards)` pair potential with 65 axes). This is an implementation limit, not a resource limit. It must be fixed (flatten the configuration axes) or reported separately. Also, 15 records are "Worker process exited without result" (environmental) and need a rerun.
5. **The two engines report width differently.** CJT reports k+1 and CVE/CDVE report k on the same k-tree. The table must state one definition: moral treewidth (exact), and next to it each engine's own width.

## 2. Design: three sweeps, each varying one factor

| Sweep | Structure | In-degree | Treewidth axis | CJT program | Reference |
|---|---|---|---|---|---|
| **A** (have, extend) | dense k-tree (`ktree-fr --all-rows`) | = k | k = 1..8 | linear | CJT certified (all) |
| **B** (new) | dense **lattice DAG** r × c, parents up + left | ≤ 2 (fixed) | r = 1..8 | bilinear (fill-in) | CJT certified + sandwich (below) |
| **C** (have, re-bin) | dense random bounded DAG (`dag-fr --all-rows`) | ≤ 3 | measured tw, 3..6 | bilinear | sandwich |

- **A vs B** separates width from in-degree. On B, local credal sets stay 4 rows per family at every r. If IVBP's time stays flat on B while CVE/CDVE/CJT grow, then the growth on A was family size, not width.
- **B vs C** separates the regular structure from a random one at matched widths.
- **Sentence model:** all rows (dense), half-width 0.1, 10 instances per cell, seed 42. Atom names are randomly permuted per instance, because of the name dependence found in M1 (it was fixed by the min-fill-among-sinks order, and this sweep checks that fix at scale).

### Sweep A: dense k-trees, k = 1..8
- Keep the 120 existing instances (k = 1..6, n ∈ {20, 50}) and generate k ∈ {7, 8} at n ∈ {20, 50} (`gen_ktrees.py --family-realizable --all-rows --k K`; 40 new instances).
- Expected at k = 7–8: compile above 1 h at n = 50 (≈ 3× per k), so every compiled method times out there end-to-end. This is a result about compilation. For these cells only, the compile is also done offline (§3) so that their inference time is still measured.

### Sweep B: lattice DAGs (new generator topology `lattice`)
- Atom (i, j), 0 ≤ i < r, 0 ≤ j < c, has parents (i−1, j) and (i, j−1). The moral graph is the triangulated r × c grid. For c ≥ r its treewidth is **exactly r**: the row-major elimination order gives r (upper bound), and the r × r grid minor gives r (lower bound).
  - Checked: min-fill finds r for r ≤ 4 but **6 at r = 5 and 10 at r = 8** (n ≈ 60).
  - So the sweep also measures whether each engine's ordering heuristic finds the true width. Record the generator's exact r next to each engine's width.
- Cells: r ∈ {1, 2, 3, 4, 5, 6, 7, 8}, with n fixed at ≈ 60 (c = ⌈60/r⌉, c ≥ r) and a second size n ≈ 30 for r ≤ 5. This gives 13 cells × 10 = **130 instances**. Both sizes are kept (decided): the bound m·2^{w+1} has a factor n as well as 2^w, and two sizes at the same w test it.
- **No random lattice variant** (decided): Sweep C already gives random structure at matched widths.
- Family-realizable by construction: full-parent R2 sentences, extras on the root (0, 0) only. Consistency comes from the midpoint-BN witness, as for `_ar`.
- Code:
  - `_graph_lattice(r, c)` in `generator.py`, CLI `gen_lattice.py --rows R --n N --all-rows`;
  - files `lattice_fr_r{r}_ar_n{n}_{i}.lcn`;
  - a test that the moral treewidth is r (`tests/test_generator_lattice.py`).

### Sweep C: re-bin `dag_tw_sweep_fr_ar`, top up to width 8
- Measured (2026-12-05): the lower and upper bounds meet on all 90 instances, so every width is exact. The widths are 3–6, and cap ≠ width (cap 6 at n = 20 gives 3–5).
- Top-up `dag_tw_sweep2_fr_ar` (45 instances, seed 43, rejection on the exact width): it brings every (tw, n) cell with tw = 4..8, n ∈ {50, 100} to 10 instances, so C covers the same widths as A and B. Files are `dag_fr_tw{tw}_ar_n{n}_{i}`, where tw is the exact width; for tw ≤ 6 the numbering starts at 11, so no basename repeats one in the old set (whose tw is the cap).

## 3. Runs

| Group | Runs | Notes |
|---|---|---|
| Global exact | `cjt_scip`, `cjt_ipopt` | `exact_*` not run (n ≥ 20); **no Couenne** (decided) |
| Compiled | `cve`, `cve_eps_0.1`, `cve_eps_1`, `ivbp`, `cdve`, `cdve_r0` | `cve_eps_1`: does a coarse FPTAS reach higher w than exact CVE? |
| Baselines | `ariel`, `l2u`, `cnmc` | |

- **Evidence levels:** ev0, ev1, ev3.
  - On the k-trees the Charnes–Cooper program stays **linear** (it has no LMC rows; every row is scaled by r). The evidence sweep therefore has a full exact reference there.
  - What changes is the *augmented* tree: evidence enlarges the clusters, so record `cjt_evidence_route` and the augmented width per atom.
- **Timing** (decided): the main grid's protocol (end-to-end, 1 h, 8 GB, 1 thread, nothing cached) for every task. **No separate inference-only grid.** The end-to-end records already split `build_time` / `enumeration_time` / `run_time`, and the split is what separates "compile is 2^{in-degree}" from "inference is exponential in w".
  - Exception: cells where the compile alone exceeds the hour (expected: A at k = 7, 8 with n = 50, possibly k = 8 with n = 20; about 30 instances). Compile them once offline (`--stage compile --n-jobs 32`, no time limit, then `--stage enumerate`). Then run the 6 compiled methods from the `.cn`/`.vtx` cache under the usual 1 h.
  - These points are plotted with open markers, labelled "compiled offline", and never enter solved counts or MAE tables.
- **Before the grid:**
  - fix or classify the CVE 64-axis crash;
  - add peak RSS to the record (`max_rss_mb` from `resource.getrusage` in the worker), so memory-outs show their growth curve and not just a failure;
  - rerun the 15 environmental failures.

## 4. Reference on the nonconvex sweeps: the sandwich

On B and C, CJT will certify only part of the endpoints; the DAG sweep today certifies 22–42%. These sets are fully realizable and DAG-structured, so CDVE's values are **attained** by members of D_LCN (inner). CJT's dual bound is sound (outer). An endpoint is therefore pinned when

- min: `cjt_dual ≤ true ≤ cdve_lower`, and `cdve_lower − cjt_dual ≤ 1e-4`, or
- max: `cdve_upper ≤ true ≤ cjt_dual`, and `cjt_dual − cdve_upper ≤ 1e-4`.

Changes to `analyze_results.py`:
- add a `--sandwich-inner cdve` option that uses CDVE as the primal side of `reference_bracket` (today the bracket's primal side is CJT's incumbent);
- count pinned endpoints as reference endpoints;
- report `ref_cov` with and without the sandwich.

This is the only new analysis code. Without it, B and C score most methods on the 20–40% easiest endpoints.

**Measured on the existing DAG sweep (2026-12-05):** the sandwich pins only 23 of the 7,289 uncertified endpoints (coverage 28.5% → 28.8%). The CJT incumbents are close to CDVE, but the SCIP *dual* bounds are loose: the median gap between dual and CDVE is 0.03, and the 90th percentile 0.14. On B and C, the sweep must therefore also report the bracket-based error bounds `mae_all_lo` / `mae_all_hi` next to the MAE on certified endpoints, and say that the certified endpoints are the easy ones.

## 5. Measurements and plots

Per instance:
- the exact moral treewidth (generator value or bounds);
- the width each engine reports (`induced_width`, CJT `max_cluster_atoms − 1`, the augmented width under evidence);
- CJT program size (`n_variables`, `n_constraints`, `n_nonlinear` from `nlp_stats`);
- CVE `max_potential_size`;
- IVBP `ivbp_iterations` / `ivbp_converged`;
- times split into `build_time`, `enumeration_time`, `run_time`;
- peak RSS.

Per (sweep, w, n, evidence level) and method:
- solved / timeout / memory / crash counts;
- mean and median time;
- MAE lower and upper with a bootstrap 95% CI;
- max error, outer and inner rates;
- `ref_cov`;
- for CJT, the certified share and the time to full certification.

Figures (`make_class_artifacts.py`, new `figs_v2/sweep-tw.pdf`; every quoted number as a `\clssweep…` macro):
1. **Time vs w** (log y), one line per method, panels A | B | C, marker = n. The inference part (`run_time`) of the compiled methods is drawn dashed. The offline-compiled cells use open markers.
2. **Program size vs w** for CJT: `n_variables` against the bound m·2^{w+1}. This is solver-independent and tests `thm:cjt-size` directly.
3. **MAE vs w** (lower and upper), the compiled methods and ARIEL; shade where `ref_cov` < 50%.
4. **Solved share vs w** per method.

The appendix table (`class-sweep-tw.tex`) has one row per (sweep, w). It replaces the current CJT-only "Treewidth" paragraph. In the main text, the sentence "What limits it is nonconvexity, not treewidth" should be rewritten from Sweep B: same in-degree, growing w, with and without bilinear rows.

## 6. Hypotheses to test
1. CJT's program size grows as m·2^{w+1} on all three sweeps. On the linear sweep A, certification time grows with w (observed ≈ 2× per k at n = 50); on B and C, certification fails with the number of bilinear rows rather than w.
2. Exact CVE stops at w ≈ 2–3, independently of in-degree, from pair-potential growth (C^{…} pairs). `cve_eps_1` reaches at most one more width step.
3. IVBP's inference time follows the in-degree, not w: flat on B, growing on A. Its error grows with w, because loops get denser (0.02 → 0.06 on A today).
4. CDVE stays inner and near-exact at every w. Its inference time grows as 2^w (VE onto each family), and on A its compile cost dominates.
5. ARIEL's error grows with w (0.07 → 0.26 on A today) and with evidence.

## 7. Size and cost

| Sweep | Instances | Runs | Levels | Tasks |
|---|---|---|---|---|
| A | 160 (40 new) | 11 | 3 | 5,280 (960 ev0 records reused) |
| B | 130 | 11 | 3 | 4,290 |
| C | 135 (45 new) | 11 | 3 | 4,455 (720 ev0 records reused) |
| Offline compile | 40 (A, k = 7–8) | compile + enumerate, 32 threads | – | 40 array jobs |
| Cached runs | 40 | 6 compiled | ev0 | 240 |

- **New tasks** (counted with `taskpool.py make`): 2,995 at ev0 (`phase4a_tw_ev0`), 9,350 with evidence (`phase4b_tw_ev`), 240 cached (`phase4c_tw_cached`). That is 12,585, plus the 15 reruns and 40 compile jobs. The worst case is about 12.6k CPU-h at 1 h per task.
- **Expected cost:** about 3–4k CPU-h. Most of it is CJT/SCIP on B and C (they hit the hour), the compiled methods at k ≥ 6 on A, and CVE memory-outs; most other tasks take seconds to minutes.
- **Wall time:** under 2 h on the usual ~4,800 CPUs (`taskpool.py feed`).
- **Order:**
  1. code: lattice generator + test, CVE 64-axis fix, peak RSS, sandwich option;
  2. smoke test of one instance per cell locally;
  3. `make_manifests.py` → `phase4_tw_sweep.txt`, then `taskpool.py make`, run on the cluster checkout;
  4. queue ev0 first; look at it (widths, sandwich coverage, CVE limit) before queuing ev1/ev3;
  5. analysis and artifacts.

## 8. Implementation (2026-12-05)

Code:
- `lcn/benchmarks/generator.py`: topologies `lattice` / `lattice-fr` (`_graph_lattice`, `generate(rows=…)`). CLI: `gen_benchmarks.py --types lattice-fr --rows R`.
- `lcn/benchmarks/treewidth.py`: moral graph of an LCN, min-fill/min-degree upper bounds, MMD+ lower bounds, the exact subset DP for small graphs, and the lattice column order.
- Tests: `tests/test_generator_lattice.py`.
- `tools/gen_tw_sweep.py` generates the three new sets and every `TREEWIDTH.csv`. Each new set has a `MANIFEST.json` (commands, seeds, commit). The k = 7, 8 recipe was checked to reproduce the shipped k = 2 files byte for byte.
- `pair_potentials.build_cpt_pairs`: an exact size check raises `MemoryError` before allocating, and the mixed-radix index has no 64-axis limit. The 37 old `maximum supported dimension` records are counted as memory-outs by `tw_sweep_table.failure_class` and are not rerun (they would only relabel at 1,100–3,400 s of compile each).
- `run_algorithm.py`: `max_rss_mb` (worker, or children for parent-written records) and `max_rss_children_mb` in every record.
- `analyze_results.py`: `--sandwich-inner RUN` (`apply_sandwich`, only on `SANDWICH_SETS`; adds `ref_cov_solver`, `n_pinned`), and the group field `tw` (from `TREEWIDTH.csv`).
- `experiments/tw_sweep_table.py`: `records.csv` / `cells.csv` with status class, time split, RSS, engine widths and CJT program size per cell.

Cluster (`experiments/slurm/`):
- `make_manifests.py` → `phase4a_tw_ev0.txt`, `phase4b_tw_ev.txt`, `phase4c_tw_cached.txt`. Manifest keys now include the output dir.
- `taskpool.py make`: the `--use-cache` token, and a per-line `--output-dir` that replaces the default.
- `tw_compile.sh`: SLURM array for the offline compile.
- `requeue_records.py`: quarantines matching records and clears their done markers; `--write-tasks OUT` also writes the matched lines to a fresh task file (`prepare` queues `phase4_requeue_env.tasks` this way: the source `phase2b_scale.tasks` has no pool state, so queueing it would rerun all 4,376 tasks).
- `submit_tw_sweep.sh {prepare|compile|feed|status|evidence|cached}` drives the whole run:

```bash
# on the cluster checkout, after git pull
experiments/slurm/submit_tw_sweep.sh prepare    # task files, queue_phase4.txt, requeue the 15 env failures
experiments/slurm/submit_tw_sweep.sh compile    # 40 x 32-CPU array: .cn + .vtx for k = 7, 8
experiments/slurm/submit_tw_sweep.sh feed       # feeder (login node)
experiments/slurm/submit_tw_sweep.sh status
# after looking at ev0 (widths, sandwich coverage, where CVE stops):
experiments/slurm/submit_tw_sweep.sh evidence
# after the compile array has written every .vtx:
experiments/slurm/submit_tw_sweep.sh cached
# if the feeder exited in between (empty queue, no jobs), run `feed` again
```

Analysis:

```bash
python experiments/analyze_results.py --group-by benchmark,evidence,tw,size \
    --sandwich-inner cdve --output tw_accuracy.csv
python experiments/tw_sweep_table.py --out-dir tw_sweep_out
```

## 9. Decisions (2026-12-05)
- **No Couenne.** It never certifies under evidence, and without evidence it adds only a cross-check, which the main grid already has.
- **Sweep B: two sizes**, n ≈ 30 (r ≤ 5) and n ≈ 60 (r ≤ 8), so that the n factor of the size bound is tested at fixed w.
- **No inference-only grid.** The timing split comes from the end-to-end records. Only the cells whose compile exceeds the hour are compiled offline (§3).
- **No random lattice variant.** Sweep C covers random structure.
- **Runs kept:**
  - `cve_eps_1` and `cdve_r0`: cheap; they show whether a coarse FPTAS or the restarts matter more as w grows;
  - `cjt_ipopt`: the no-guarantee local baseline.

## 10. Phase 5: k-tree-only sweep, k = 1..10 (2026-12-06)
- The appendix (`sec-tw-sweep`, Table `tab:sweep-tw`, Figure `fig:sweep-tw`) now covers only the dense k-trees, at ev0 / ev1 / ev3, with CJT (SCIP) as the reference and CVE, CVE_ε (ε = 1), IVBP, CDVE and ARIEL. Lattice and random-DAG sweeps, L2U, CN-MC, `cjt_ipopt` in the table, `cve_eps_0.1` and `cdve_r0` are dropped from it (records kept).
- New set `ktree_sweep_k910_fr_ar` (k = 9, 10, n ∈ {20, 50}, 10 each; `tools/gen_tw_sweep.py --sets ktree910 csv --csv-sets ktree_sweep_k910_fr_ar`, same recipe as k = 7, 8).
- Only the new configurations run: `make_manifests.py` `phase5a_ktree_ev0` (280 tasks) and `phase5b_ktree_ev` (560), runs `cjt_scip cjt_ipopt ivbp cve cve_eps_1 cdve ariel`; k = 1..8 already has all of them. Driver: `experiments/slurm/submit_ktree_sweep.sh {gen|prepare|feed|status}`, queue `queue_phase5.txt`.
- `make_tw_sweep_artifacts.py` always writes rows w = 1..10 and leaves a cell blank while it has no records; rerun it after the grid.
- With evidence, 18 CVE/IVBP endpoints (w ≤ 2, where both are exact) differ from certified CJT endpoints by ≤ 4.2e-4: the Charnes–Cooper certification tolerance, not a method error.
