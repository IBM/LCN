# Experimental plan for the ICML 2027 revision

This plan supersedes the "How to run" and grid sections of `FIXES.md` (Phase 2 / 2b) and the old `experiments/slurm/phase2_*.txt` manifests. Review IDs (`C2`, `M5`, `m14`, `Q3`, …) refer to `REVIEW.md`.

**Time limit: 1 hour per instance** (one run on one instance; decided 2026-11-28). The exact engines (`exact_*`, `cjt_*`) solve their endpoints one after another, each with the time left before a run deadline at 0.95 h (`global_solvers.set_deadline`; there is no fixed per-endpoint slice). A run of a global solver (SCIP, Couenne) whose marginals are not **all** certified within the hour is a **timeout** (`timeout_reason` = `deadline` or `uncertified`); its partial bounds stay in the record. There are no per-endpoint re-solves (the former stage 2 is dropped).

Everything runs on the current code. The Nov 12–13 results in `results/` predate the Phase 1 code fixes (CVE/IVBP numerics, the CJT ordered/hybrid triage and its RIP check). They were moved to `results_iclr_rebuttal/` (2026-11-28) before anything was submitted: `run_experiment.py` resumes from existing records and would otherwise skip those instances silently.

- **Phase 1** reruns what the paper reports now, *except* the realistic instances: the random family-realizable sets and the `nr_*` sets, without evidence.
- **Phase 2** adds everything the review asks for, plus every realistic set:
  - the BN-based `real` set (alarm, asia, engine, …);
  - the newly generated `lcn_chain_graph` sets (`cg_lp`, `cg_nonconvex`, `cg_random`, `cg_court`, `chain_graph`, `chain_graph_tau`).

**`benchmarks/junkyu` is dropped.** It holds the older `lcn_chain_graph` export: 9 judicial models, 7 application chains, and the 3 inconsistent chains the review counts in C2/C2c. The new `lcn_chain_graph` sets supersede it:
- `cg_court`, the synthetic court with k = 3–9 voters, replaces the judicial models as the solvable-to-hard real-structure ladder;
- `cg_lp` and `cg_nonconvex` replace the application chains.

The paper must say this explicitly. It answers review Q10 ("why were the nine judicial models excluded?") with "superseded, and reported in full", not by omission.

---

## 0. Cluster layout: a shared task pool (`experiments/slurm/taskpool.py`)

**Limits** (`sacctmgr`, `sinfo`):

| Limit | Value |
|---|---|
| QOS `cpu` | 5,000 CPUs per user; 480 *submitted* jobs per user (array elements count) |
| Nodes | 766 × 96 CPUs, 2 TB |
| Memory | `MaxMemPerCPU` 8 GB |

The old layout ran one array element per (set, run) on 16 CPUs, about 4 instances per CPU back to back, 20 at a time: 320 CPUs.

**New layout:**
- **One task** is one command on one CPU for at most about an hour, with RLIMIT_AS 8 GB. It is either one (instance, run, evidence level), via `run_experiment.py --shard i/N` with N = the number of instances (each shard is one instance), or one endpoint re-solve (`resolve_uncertified.py run --index i`).
- **A task file** has one command per line. **A queue** lists the task files in priority order.
- **Jobs** (`run_tasks.sh`, `--cpus-per-task 32`, 6 h) run one worker per CPU. Each worker claims tasks from the first task file that still has some (lock-free: a claim is an atomic hard link of `claim/<i>`; `flock` does not exclude across GPFS nodes, which crashed most workers and ran 129 tasks several times on 2026-11-28), until the pool is empty or less than 80 minutes of wall time remain. That is more than the longest task; resolve tasks take at most 2·1800/0.9 + 600 s.
- **Utilization:** idle CPUs appear only at the tail of a job, not while slow and fast tasks share it.
- **Feeder:** `taskpool.py feed` runs on the login node (light, in `tmux`). It keeps about 150 jobs × 32 CPUs = 4,800 CPUs busy, far below the 480-job cap. It requeues the tasks of jobs that no longer exist.
- **GPU evictions:** a requeued job keeps its job id but gets a higher `SLURM_RESTART_COUNT`. Its older claims are requeued when it restarts.
- **Idempotent tasks:** run_experiment skips finished instances, and resolve tasks skip an existing output. A task run twice costs nothing.

**Workflow:**

```bash
python experiments/slurm/make_manifests.py            # writes phase1.txt, phase2[a-h]_*.txt
for m in phase1 phase2a_dense ...; do
  python experiments/slurm/taskpool.py make experiments/slurm/$m.txt -o experiments/slurm/tasks/$m.tasks
done
# experiments/slurm/queue.txt: task files in priority order (Phase 1 first)
tmux new -s feed 'python experiments/slurm/taskpool.py feed --queue experiments/slurm/queue.txt'
python experiments/slurm/taskpool.py status --queue experiments/slurm/queue.txt
```

Every record carries `host` and `cpu_model` (m13), plus `evidence_level`: `ev<K>`, `evp10`, `eva<K>` or `evq`. The analysis keys instances on this level, not on K.

---

## Phase 1: the paper's synthetic experiments, rerun (ev0)

| Manifest | Sets | Runs | Tasks |
|---|---|---|---|
| `phase1.txt` | `{tree,polytree,ktree,dag}_{small,large}_fr` (8 × 60), `nr_dag`, `nr_tree` (100 each), `nr_dag_ablation` (60) | `exact_scip`, `exact_ipopt` (n ≤ 15), `cjt_scip`, `cjt_ipopt`, `ariel`, `cve`, `cve_eps_0.01`, `ivbp`, `cdve` | 6,060 |

- **Outputs:** the paper's `tab:summary`, `tab:reference`, the per-set tables and figures, and `results-nr*.tex`, all on current code.
- **Order:** the Phase 2 analyses that reuse these sets (M5, M6, M7) score Phase 1 records, so Phase 1 is first in the queue.
- **Wall time:** a few hours at full quota.

---

## Phase 2: review concerns and realistic instances

### 2A. Dense family-realizable sets (C2a, Q1): `phase2a_dense.txt`, 6,960 tasks
- **Sets:** `{tree,polytree,ktree,dag}_{small,large}_fr_ar` (ε = 0.1, one R2 sentence per full parent configuration).
- **Runs on them:** `cjt_scip`, `cjt_ipopt`, `ariel`, `cve`, `cve_eps_0.1`, `ivbp`, `cdve`, `l2u`, `cnmc`, and `exact_scip` on the small sets.
- **The `…_ar_e3` sets** (ε = 0.3): `cjt_scip`, `ariel`, `cve`, `ivbp`, `cdve`.
- **Analysis:**
  - `--vacuous`;
  - the reference-width median, IQR and fraction ≥ 0.8;
  - width-normalized MAE;
  - instance-level bootstrap CIs.
- **Accept when:** the median reference width is ≤ 0.5, and the vacuous baseline is reported next to every method.

### 2B. Treewidth and nonconvex instances at scale (C2b, Q2): `phase2b_scale.txt`, 4,376 tasks
- **Sets:**
  - `ktree_sweep_fr_ar` (k = 1–6, n ∈ {20, 50});
  - `dag_tw_sweep_fr_ar` (caps 4–6, n up to 100);
  - `nr_{tree,dag}_large_ar` (m ∈ {0, 2, 8, 16}, n ∈ {20, 50, 100});
  - `cg_nonconvex` (6–352 bilinear rows);
  - `cg_random` (n = 20–100).
- **Runs:** `cjt_scip`, `cjt_ipopt`, `ariel`, `cve`, `cve_eps_0.1`, `ivbp`, `cdve`, `l2u`.
- **Analysis:** CJT's certification rate and time against the built width w, the moral treewidth and the number of nonlinear rows. Every headline number splits LP-type from nonconvex instances.
- **Accept when:** the abstract's scalability claim counts fully certified nonconvex, non-realizable instances, with their n.

### 2C. Realistic instances (C2c, m15, Q10): `phase2c_realistic.txt`, 4,376 tasks
- **Sets:**

  | Set | Instances |
  |---|---|
  | `real` | 10 BN-structured LCNs |
  | `chain_graph` | 99 |
  | `chain_graph_tau` | 99 (the generator's τ = True chain-graph reading) |
  | `cg_lp` | 79 |
  | `cg_court` | 54 |
  | `prior_work` | `smokers.lcn`, `factual.lcn` (new) |

- **Runs:** the full grid of 11 runs, plus the second global solver, **Couenne** (`exact_couenne`, `cjt_couenne`).
- **`consistency_scip`** on these sets plus `cg_nonconvex`, `cg_random` and `compound_examples`. It is one solve of the CJT program:
  - infeasible ⇒ certified **inconsistent**, valid whenever every sentence is hosted;
  - a feasible point on a structurally exact program ⇒ **consistent**;
  - otherwise **unknown**.

  This replaces the timeout-tolerant oracle (m15), and `analyze_results.py` drops inconsistent instances and reports every compiled method that answers on one (M5).
- **Couenne:** 0.5.8, installed from the AMPL distribution of the COIN-OR binaries in its own env `/proj/guardian/radu/envs/couenne`. Couenne is not on conda-forge; the separate env leaves the main env's ipopt alone. Bounds are parsed from Couenne's log and rounded outward. Gurobi and BARON are not available.
- **Accept when:**
  - the realistic certification rate is reported over **all** instances of these sets;
  - inconsistent instances are listed;
  - provenance (generator commit, family, parameters, seed: the `MANIFEST.json` / `GENERATOR.txt` of each set) is in the appendix;
  - the text states that `junkyu` is superseded.

### 2D. Evidence (C3a, m2, Q5): `phase2d_evidence.txt`, 20,302 tasks
- **Sets:**
  - the dense small sets;
  - `tree_small_fr`, `dag_small_fr`;
  - `tree_large_fr_ar`, `dag_large_fr_ar`, `nr_dag_large_ar`;
  - `real`, `chain_graph_tau`, `compound_examples`.
- **Levels:**
  - K ∈ {1, 3};
  - K = ⌈0.1·n⌉ (`evp10`, on the sets with n > 10);
  - the family queries of `cg_lp`, `cg_nonconvex` and `cg_court` (`evq`).

  The old manifest used K = 10, which observes every atom at n ≤ 10.
- **Runs:**
  - `exact_scip` (n ≤ 15, a second reference under evidence);
  - `cjt_scip`, **`cjt_scip_cut`** and `cjt_ipopt`;
  - `ariel`, `cve`, `cve_eps_0.1`, `ivbp`, `cdve`, `l2u`, `cnmc`.
- **Aligned (strong) evidence** for the M2 fix: K child atoms, all = 1.
  - `eva10` and `eva30` on `tree_large_fr_ar` and `polytree_large_fr_ar`;
  - `eva40` and `eva80` on `strong_evidence` (`cn_strong_evidence_star`, `ivbp_tiny_mass`);
  - runs: `cjt_scip_cut`, `cjt_ipopt`, `cve`, `ivbp`, `cdve`, `ariel`.
- **The CVE objective cut** (`cjt_<S>_cut`, decided 2026-11-28):
  - **What it does:** under evidence, CVE runs first, with at most 10% of the run limit and at most 600 s. Its interval becomes a valid objective cut for every CJT endpoint, P(a|e) ≥ lo − 10⁻⁶ for the min and ≤ hi + 10⁻⁶ for the max. CVE's time counts against the instance's hour.
  - **When it applies:** only when `cn_factorizing` is True, which always holds for DAG-structured LCNs. Then D_LCN ⊆ the strong extension (prop:inclusion), so CVE's interval is outer for D_LCN.
  - **Effect:** the optimum is unchanged, but the dual bound starts at the cut, so an endpoint certifies as soon as SCIP reaches the cut with a primal point. Where CVE is exact (realizable instances), this is immediate.
  - **Records:** each solve carries `cut` and `cut_binding` (the dual met the cut, so the certificate rests on the cut's validity). The run carries `cjt_cut` (used, reason, CVE time, factorizing).
  - **Analysis:** `analyze_results.py --distrust-cuts` scores without such certificates. The paper reports both counts.
- **Analysis, per level:**
  - CJT certification with and without the cut;
  - the H4-failure rate and the certification of the augmented route;
  - the `fixed` / `charnes-cooper` evidence route;
  - the vacuous rate when P̄(e) = 0;
  - all compiled methods;
  - certified Charnes–Cooper endpoints re-checked against `exact_scip` (the 3.3·10⁻⁴ tolerance issue).
- **Accept when:** every "under evidence" claim cites a table from this block.

### 2E. Compound components and chain graphs (C3, Q7): `phase2e_compound.txt`, 179 tasks
- **Sets:**
  - `compound_examples` (14, new): smokers, new3, alarm (the paper's running example; non-factorizing), `ivbp_compound_{mid,parents}`, `fr_counter_*` (the review's non-factorizing counterexample is `fr_counter_factorizing`), `cjt_collider_compound`, `cjt_compound_exogenous`;
  - the compound sets of 2C: `chain_graph_tau`, `cg_*`.
- **Runs:** the full grid, plus Couenne at ev0. K = 1 and 3 are in 2D.
- **Analysis:**
  - CJT triage (ordered / hybrid / min-fill / relaxed), width and certification;
  - `inexact_rows`;
  - `cn_factorizing`;
  - the outer gap of the compiled route against the certified reference, with its non-outer cases (e.g. `alarm_response` with Call = 1).
- **Accept when:** every "chain-graph" claim cites this block.

### 2F. Independent validation of the reference (M5, Q3, Q4)
- **Analysis only:** `analyze_results.py --check-duals [--duals-csv D.csv]` on every `*_fr` and `*_fr_ar` set. CVE serves as the second reference: certified CJT endpoints must match it, and uncertified duals must lie on the outer side. Uses Phase 1 and 2A.
- **2^n cross-check:** the `exact_scip` runs of the grids (n ≤ 15, 1 h per instance), on the instances where both are certified.
- **Forensics** (after the grids): for every instance with a guarantee violation over 10⁻⁴, a non-outer CVE atom or a `--check-duals` problem, one ordinary per-instance run `cjt_scip_ft1e-09` (1 h).
  - **What a run does:** it solves the instance with SCIP `numerics/feastol` = 10⁻⁹ and checks each primal point in **exact rational arithmetic**. That check (`global_solvers.exact_violation`, recorded as `exact_check` per solve) converts every float value and coefficient to a Fraction and evaluates every row exactly.
  - **Attribution:** each case is attributed to SCIP tolerance, LP tolerance or a bug.
- **Inconsistent LCNs:** see `consistency_scip` in 2C.
- **Accept when:** there are zero unexplained violations, and the body gives the agreement rate of the reference with CVE and with the 2^n program.

### 2G. Stronger baselines (M6, Q9): `phase2g_baselines.txt`, 5,063 tasks
- **`l2u` and `cnmc`** on the Phase 1 sets.
- **`exact_scip_ord`:** the 2^n program with CJT's ordered-Markov rows (`cjt.ordered_markov_assertions`). That is one statement per chain-graph node in a topological order, imposed block-wise, plus the residual assertions; each statement is entailed by an LMC assertion, so the program defines the same joint set. It runs on every n ≤ 15 set (Phase 1 small sets, `nr_*`, dense small, `real`, `compound_examples`) and separates "2^n variables" from "redundant LMC system".
- **`exact_couenne` and `cjt_couenne`** on the Phase 1 and dense small sets.
- **ARIEL:** `ariel_it20` and `ariel_it50` on the Phase 1 sets and the dense small sets. Records now carry `ariel_iterations`, `ariel_converged` and `ariel_delta`.
- **ApproxLP:** CDVE with R = 0 (`cdve_r0`, in 2H) is ApproxLP's coordinate descent.
- **Multilinear/MILP credal baseline** (de Campos & Cozman): **not implemented** (decision 2026-11-28). The paper states why: it covers only the DAG-structured, realizable subclass, where CVE is already exact, and the ordered-rows ablation is the closer comparison for the 2^n program.
- **Accept when:** every baseline appears in `tab:summary` or the appendix, with its time and accuracy.

### 2H. Sweeps and statistics (m12, m13, m14): `phase2h_sweeps.txt`, 2,160 tasks
- **Sweeps (m14):**
  - `cve_eps_0.1` on the Phase 1 `*_fr` sets (`cve_eps_0.01` is in Phase 1; 2A runs 0.1 on the dense sets);
  - `cve_eps_1` and `cdve_r0` on the `*_fr` and dense small sets;
  - `cve_eps_0.01` on the dense small sets.
- **Budget (M7):** one budget, 1 h per instance. The certification-vs-budget curve is read off the per-instance times of the certified runs (cactus plot), not from per-endpoint re-solves.
- **Hardware:** `host` and `cpu_model` in every record; every set, the realistic ones included, runs on the cluster.
- **Analysis only:**
  - instance-level bootstrap CIs;
  - cactus plots;
  - paired Wilcoxon tests on common solved subsets;
  - survivor-marked medians;
  - the median everywhere, including the `nr` tables;
  - the width ratio as a median of ratios;
  - the dag_small vs dag_large n = 10 discrepancy, rechecked on the rerun.

---

## Stage 2: dropped (2026-11-28)

The per-endpoint re-solves at 300 s / 1800 s (`resolve_uncertified.py`) do not fit the one-hour-per-instance rule and are not run. The M5 forensics are per-instance `cjt_scip_ft1e-09` runs (2F).

## Phase 3: complete the grid of the paper's problem classes (2026-12-01)

The revised paper reports every result on the grid of Table 3: per topology (trees, polytrees, $k$-trees, DAGs) a realizable (R), dense (D) and almost-realizable (NR) subclass, plus the realistic application domains, without evidence and at $K\in\{1,3,\lceil0.1n\rceil\}$. Phases 1-2 left holes in that grid. Phase 3 fills them. Each Phase 3 manifest is the full grid of its part *minus every line of an earlier manifest* (`make_manifests.py`, `_missing`), so it holds exactly the missing runs and cannot overwrite an existing output.

**New benchmark sets (2).** NR exists only on tree and DAG bases, so four sets are generated with the recipe of `nr_tree`/`nr_dag` and `nr_*_large_ar` (`delta = 0.1`, 10 bases per size, seed 42, CJT structurally exact):

```bash
for t in polytree ktree; do
  python -m lcn.benchmarks.gen_nonrealizable --bases benchmarks/${t}_small_fr benchmarks/${t}_large_fr \
      --topology $t --sizes 10 20 --ms 0 1 2 4 8 --deltas 0.1 --output-dir benchmarks/nr_$t
  python -m lcn.benchmarks.gen_nonrealizable --bases benchmarks/${t}_large_fr_ar \
      --topology $t --sizes 20 50 100 --ms 0 2 8 16 --deltas 0.1 --output-dir benchmarks/nr_${t}_large_ar
done
```

The shipped `nr_tree` is no longer reproducible bit for bit (its bases were regenerated after it was built; even the `m = 0` copies differ), but the recipe is the one recorded in its headers.

| Manifest | What | Lines | Tasks |
|---|---|---|---|
| `phase3a_evidence.txt` | (1) evidence runs of every R / D / NR / realistic set at $K=1,3$ and $\lceil0.1n\rceil$ (the last only for sets with some $n>10$), the standard evidence runs (`EV_RUNS`) | 572 | 43,764 |
| `phase3b_nr_new.txt` | (2) the four new NR sets without evidence: every method and every global engine | 56 | 4,800 |
| `phase3c_methods.txt` | (3) method gaps without evidence: CVE$_\varepsilon$ and CN-MC on the NR sets, Exact (ipopt) on the dense sets, Couenne and the ordered-rows program beyond the small sets | 65 | 2,334 |
| `phase3d_engines_evidence.txt` | optional, the most expensive: CJT/Exact with Couenne and the ordered-rows program under evidence | 237 | 10,386 |

Not in Phase 3: `cg_court` (kept out of the paper until the vertex-enumeration failure on its compound voter node is fixed: 21 of the 24 instances with $k\le5$ fail for the compiled methods), `cg_random`, the treewidth sweeps, the dense-wide `_e3` sets and the aligned levels `eva10`/`eva30` (none are reported). The 2^n program is limited to $n\le15$ by `taskpool.py`, so its lines on the large sets expand to few or no tasks.

**Size.** 61,284 tasks (lines without a task are 2^n lines on sets with no $n\le15$ instance). The heavy part is the global engines under evidence: in 3a, 4,251 tasks each of CJT (SCIP) with and without the cut and 1,254 of Exact (SCIP); all of 3d (6,018 CJT (Couenne), 2,184 Exact (Couenne), 2,184 ordered rows). From the mean times of the frozen grid (most such runs use the full hour), expected about 10-12k CPU-h for 3a, 1.5k for 3b, 1.2k for 3c and 9.5k for 3d: about 22-25k CPU-h, i.e. roughly 5 h on 4,800 CPUs (13 h worst case at 1 h per task); without 3d about 13-15k CPU-h, 3 h.

`taskpool.py` hard-codes `REPO = "/u/radu/git/LCN"`, so `make` must run on the cluster checkout (the counts above come from a local copy with `REPO` pointed at this checkout).

```bash
python experiments/slurm/make_manifests.py
for m in phase3a_evidence phase3b_nr_new phase3c_methods phase3d_engines_evidence; do
  python experiments/slurm/taskpool.py make experiments/slurm/$m.txt -o experiments/slurm/tasks/$m.tasks
done
# queue.txt: 3b and 3c first (cheap, no evidence), then 3a, then 3d
```

**Run (2026-12-02).** Queue `experiments/slurm/queue_phase3.txt` (3b, 3c, 3a, 3d in priority order), 11:10-21:15, all 61,284 tasks, one record each (ok 37,680, timeout 19,041, error 4,558, memory 5). The task files were switched to `--verbosity 0` as for Phase 1/2 (`taskpool.py make` writes 1).
- *Vertex-check false positive.* The vertex check of 91e597c (sum 1 within a fixed 1e-6) rejected valid vertices: they are parsed from pyAgrum's text output at 6 significant digits, so e.g. 157/640 prints as `[0.245312, 0.754687]`. Every compiled method then failed on the instance ("invalid extreme point"; dense NR sets, `dag_large_fr`, `cg_nonconvex`). The 3a compiled tasks were held while 7a8f291 (tolerance 1e-6 per state, parsed values unchanged) was tested, and promoted at 12:50; the 192 affected records were quarantined and rerun. 24 of the 156 frozen `cg_court` "invalid extreme point" records show only in-range components and may be the same false positive (not rerun; `cg_court` is not reported).
- *Errors* are known method limitations: memory 2,230; CN-MC P(e) = 0 1,524; L2U on compound nodes 447; CN-MC evidence on a compound node 317; lrslib "Overflow at digits=108" killing the worker on three `cg_lp` instances with 5-member compound nodes 45 (as in Phase 2).
- *Evictions.* GPU jobs evicted at least 97 of the 150 jobs, some up to 4 times; an evicted job keeps its claims while pending and re-takes them first on restart, so some 1-h global runs needed 6 attempts. This stretched the tail by about 4 h but lost no record.

After the runs (done 2026-12-03): the frozen archive now holds Phase 1-3 (`data/results_2026-12-02.tar.xz`, replacing `results_2026-12-01.tar.xz`; SHA-256 in `data/unpack_results.sh`), and the tables are regenerated: `make_class_artifacts.py` already files `nr_<topology>*` under its base topology, so the new sets fill the NR subclass of Polytrees and $k$-Trees (Tables 2, 3, 9, 10, the NR class tables and Figure 12) without further changes.

## Evidence fixes (2026-12-03/04)

A cross-check of every certified engine under evidence on the realizable sets, against CDVE (whose bounds are attained) and CVE (exact there), found two faults; commit 02d5ea3 fixes both (details in the commit and in `results/README.md`):
- **Couenne** certified bounds tighter than attainable under evidence (10 of about 13,300 endpoints; worst min P(x2 | e) = 0.217 on `tree_fr_n20_9`, true 0), non-deterministically. Couenne now never certifies a conditional query (`global_solvers.COUENNE_EVIDENCE_UNTRUSTED`). Its duals at exactly 0 or 1 are no longer dropped (`cjt._clamp_unit`).
- **The 2^n program** posed conditional queries as a ratio with P(e) >= 1e-6 and certified loose values (34 of 906 `exact_scip` evidence endpoints; min 0 instead of 0.684 on `tree_fr_n5_3`). It now uses CJT's Charnes-Cooper form, which is correct but SCIP rarely solves it (dual bound stuck at 0, LP Error -6, already on 5 atoms).

Runs: `slurm/rerun_couenne_evidence.txt` (queue `queue_couenne_evidence.txt`, 6,018 tasks, 2026-12-03 14:10 to 2026-12-04 03:10): every `cjt_couenne` evidence run, now never certified (4,859 watchdog kills at the hour, as before the fix; 37 memory errors on the same instances). The 2^n program is **not run under evidence**: prior work evaluated it only without evidence, and `slurm/dropped_exact_evidence.txt` lists the 6,650 records removed from `results/`. Tables: `make_class_artifacts.py` lists only CJT (SCIP), with and without the cut, in the evidence engine table. Archive: `data/results_2026-12-04.tar.xz` (106,360 records).

## Local forensics and paper revision (2026-12-04)

Plan: `REVISION_PLAN_2026-12-04.md`. The paper text now takes every result number from `outputs_v2/numbers.tex` (`\num…`, `make_artifacts.py`) or `outputs_v2/numbers_class.tex` (`\cls…`, `make_class_artifacts.py`). `cg_court` is excluded at load time (`make_artifacts.EXCLUDED_SETS`).

**Forensics (2F, completed locally).** `experiments/forensics_local.py` re-solves only the flagged atoms of every (instance, level) in a CSV with `cjt_scip_ft1e-09` (30 min, 14 in parallel on an 18-core Mac, SCIP 10.0.3). The evidence is taken from the instance's `cjt_scip` record.
- Inputs: `outputs_v2/csv/violations_realizable.csv` (92 pairs: the 39 re-solved per instance on the cluster plus 53 never re-solved) and `engine_disagreements.csv` (Couenne vs SCIP > 1e-4 without evidence, 7 further pairs).
- 12 endpoints on which no 1e-9 solve returned a bound (SCIP LP Error -6 aborts, more frequent at 1e-9, or no bound in 30 min) were retried with `--run cjt_scip_ft1e-08`; that closed 8 of them.
- Classification (`make_artifacts.classify_forensics` → `csv/violations_forensics.csv`; per endpoint the strongest solve wins, a certified one whose primal point passes the exact check first):
  - 538 flags on 212 endpoints, max 5.8e-4;
  - **reference loose** 309: the method matches the certified tight optimum within 1e-4, and the original reference was off by ≤ 5.2e-4, always on the outer side;
  - **in bracket** 216: the method lies in the unfinished re-solve's sound bracket; on 207 the re-solve's best point sits at the method's value (191 pass the exact check), and on 5 the dual bound proves it;
  - **loose certificate** 3: CJT (Couenne), on the outer side by ≤ 4.2e-4;
  - **unexplained** 0;
  - **no bound** 10 flags on 4 evidence endpoints (`tree_fr_n30_7`, `tree_fr_n40_7`, `tree_fr_n50_6`, `polytree_fr_n30_1`, all ev1).
- Couenne vs SCIP without evidence: 14 of 91,695 common certified endpoints differ by more than 1e-4. The tight re-solve sides with SCIP on 13 and with Couenne on 1. Every wrong value is on the outer side (≤ 1.4e-3); none is tighter.
- Couenne under evidence (current archive): 10 of the 12,241 endpoints that Couenne reports optimal on the realizable sets are tighter than CDVE's attained bound (≤ 1.5e-2), which confirms that Couenne must not certify under evidence.

**Not rerun.** On the treewidth sweeps, 15 records of compiled methods and ARIEL on 13 instances end with "Worker process exited without result (exit code 1)". These are environmental. The sweeps are reported for CJT only, which is unaffected.

**Archive:** `data/results_2026-12-04b.tar.xz`. `results/` is unchanged (106,360 records). `results_forensics/` holds 150 re-solves: 39 per instance from the cluster, 99 targeted at 1e-9 and 12 at 1e-8.

## Size and schedule

| Block | Lines | Tasks |
|---|---|---|
| Phase 1 | 99 | 6,060 |
| 2A dense | 116 | 6,960 |
| 2B scale | 48 | 4,376 |
| 2C realistic | 87 | 4,376 |
| 2D evidence | 350 | 20,302 |
| 2E compound | 13 | 179 |
| 2G baselines | 81 | 5,063 |
| 2H sweeps | 36 | 2,160 |
| **Total grids** | 830 | **49,476** |

- **Worst case:** under 50k CPU-h at 1 h per task.
- **Expected:** most tasks take seconds; the heavy part is uncertified CJT/exact endpoints and CVE memory-outs.
- **Wall time:** at about 4,800 CPUs, roughly **half a day for Phase 1 + 2**.

**Order:**
1. Move `results/` aside; smoke-test (done 2026-11-28, see below).
2. Queue Phase 1, then 2A, 2C, 2E, 2B, 2G, 2H, 2D, and start the feeder.
3. After the grids: the forensics runs (2F).
4. Analysis: regenerate `outputs/` and `figs/` with `make_exp_artifacts.py`, copied to `icml2027/`.

## Smoke test (2026-11-28)
46 tasks through the pool on small instances of every new path. All run correctly:
- Couenne (exact and CJT, and the consistency check);
- ordered rows (same certified bounds as the full LMC);
- `consistency_*`;
- the CVE cut on `toy` with evidence: 6/6 certified, 2 of them through the cut;
- the exact check (max violation 9·10⁻¹⁰ at `feastol` 10⁻⁹);
- `evp10` / `eva40` levels;
- ARIEL convergence fields;
- `l2u` / `cnmc`.

See the session notes for the `cjt_scip_cut` memory issue on larger evidence instances.
