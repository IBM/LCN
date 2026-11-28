# Experimental plan for the ICML 2027 revision

This plan supersedes the "How to run" and grid sections of `FIXES.md` (Phase 2 / 2b) and the old `experiments/slurm/phase2_*.txt` manifests. Review IDs (`C2`, `M5`, `m14`, `Q3`, …) refer to `REVIEW.md`.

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
- **Long budget:** the stage-2 resolve below, at 1800 s per endpoint.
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
  - `cjt_scip` and **`cjt_scip_cut`**;
  - `ariel`, `cve`, `cve_eps_0.1`, `ivbp`, `cdve`, `l2u`, `cnmc`.
- **Aligned (strong) evidence** for the M2 fix: K child atoms, all = 1.
  - `eva10` and `eva30` on `tree_large_fr_ar` and `polytree_large_fr_ar`;
  - `eva40` and `eva80` on `strong_evidence` (`cn_strong_evidence_star`, `ivbp_tiny_mass`);
  - runs: `cjt_scip_cut`, `cve`, `ivbp`, `cdve`, `ariel`.
- **The CVE objective cut** (`cjt_<S>_cut`, decided 2026-11-28):
  - **What it does:** under evidence, CVE runs first, with at most 10% of the run limit and at most 600 s. Its interval becomes a valid objective cut for every CJT endpoint, P(a|e) ≥ lo − 10⁻⁶ for the min and ≤ hi + 10⁻⁶ for the max. The endpoint budget is split over the remaining time.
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
- **2^n cross-check:** stage-2 resolve of `exact_scip` at 1800 s per endpoint on the n ≤ 15 sets, including every `nr_*` instance at n = 10.
- **Forensics** (stage 2): `resolve_uncertified.py plan-violations --violations V.csv --as cjt_scip_ft1e-09`, for every guarantee violation over 10⁻⁴, every non-outer CVE atom and every `--check-duals` problem.
  - **What a task does:** it re-solves the endpoint with SCIP `numerics/feastol` = 10⁻⁹ (run `cjt_scip_ft1e-09_ps1800`) and checks the primal point in **exact rational arithmetic**. That check (`global_solvers.exact_violation`, recorded as `exact_check` per solve) converts every float value and coefficient to a Fraction and evaluates every row exactly.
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

### 2H. Budgets, sweeps, statistics (M7, m12, m13, m14): `phase2h_sweeps.txt`, 2,160 tasks, plus stage 2
- **Sweeps (m14):**
  - `cve_eps_0.1` on the Phase 1 `*_fr` sets (`cve_eps_0.01` is in Phase 1; 2A runs 0.1 on the dense sets);
  - `cve_eps_1` and `cdve_r0` on the `*_fr` and dense small sets;
  - `cve_eps_0.01` on the dense small sets.
- **Certification vs per-endpoint budget** (stage 2): per-endpoint resolve of every uncertified `cjt_scip` endpoint of Phase 1, 2A, 2B and 2C at S = 300 and S = 1800. Together with the default 0.9·T/(2n) split, this gives three points per curve.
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

## Stage 2: re-solves (after the grids), one task per endpoint

| Plan | Purpose |
|---|---|
| `plan --reference cjt_scip --per-solve-limit 1800` | M7, C2c, all ev0 sets |
| `plan --reference cjt_scip --per-solve-limit 300` | M7 budget curve |
| `plan --reference cjt_scip_cut --per-solve-limit 1800 --levels ev1 ev3 evp10 evq eva10 eva30 eva40 eva80` | 2D |
| `plan --reference exact_scip --per-solve-limit 1800` | M5 2^n cross-check, n ≤ 15 |
| `plan-violations --as cjt_scip_ft1e-09` (from the `--violations` / `--duals-csv` CSVs) | M5 forensics |

Each plan goes through `taskpool.py make-resolve PLAN.jsonl -o tasks/resolve_*.tasks` and is appended to the queue. The analysis applies them in order: `analyze_results.py --resolved cjt_scip_ps300 cjt_scip_ps1800`.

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
| Stage 2 | | 2–5k endpoints × ≤ 1 h |

- **Worst case:** under 50k CPU-h at 1 h per task.
- **Expected:** most tasks take seconds; the heavy part is uncertified CJT/exact endpoints and CVE memory-outs.
- **Wall time:** at about 4,800 CPUs, roughly **half a day for Phase 1 + 2** and about 1 day for stage 2.

**Order:**
1. Move `results/` aside; smoke-test (done 2026-11-28, see below).
2. Queue Phase 1, then 2A, 2C, 2E, 2B, 2G, 2H, 2D, and start the feeder.
3. When Phase 1 and 2A–2C are in, plan and queue stage 2.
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
