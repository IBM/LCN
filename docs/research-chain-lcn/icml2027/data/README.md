# Frozen experiment records (ICML 2027 revision)

`results_2026-12-04b.tar.xz` (41 MB, SHA-256 `b7b40344fa80e20cef45c59bf2064123fb39a17a99ef0b3646995f233be243f8`) holds every run record of the
revision grid (106,360 records in `results/`; its `README.md` gives provenance and known limitations)
and the 150 forensics re-solves of the reference (`results_forensics/`; its `README.md` lists them):
- Phase 1 + 2 (frozen 2026-12-01, tag `icml2027-grid-2026-12-01`) and Phase 3 (2026-12-02, commit
  7a8f291);
- the 2026-12-03/04 evidence fixes (commit 02d5ea3): every `cjt_couenne` run under evidence rerun (Couenne
  never certifies a conditional query), and every 2^n run under evidence (`exact_*`, 6,650 records)
  dropped;
- the 2026-12-04 local forensics (`experiments/forensics_local.py`): 111 targeted re-solves of every
  guarantee violation on the realizable sets and every Couenne-vs-SCIP disagreement without evidence,
  added to the 39 cluster re-solves.

It replaces `results_2026-12-04.tar.xz`, `results_2026-12-02.tar.xz` and `results_2026-12-01.tar.xz`
(in the git history); `results/` is identical to `results_2026-12-04.tar.xz`.

## Measured software and the supplied implementation

The archived grid's inference measurements belong to the following historical code revisions,
as documented in the archived READMEs and `../EXPERIMENTS.md`:

| Measurement group | Recorded code revision |
| --- | --- |
| Phase 1 + 2 | `91e597cd096fbae28516d20eb65cb1f4a7a682ce` (documented tag `icml2027-grid-2026-12-01`) |
| Phase 3, initially | `8b3d05573faaac8ed3055c82d811b342c8b9771c` |
| Phase 3, after the vertex-check correction | `7a8f2913c88977f86775e23b3461d07846456bfb` |
| Evidence fixes and Couenne conditional reruns | `02d5ea3724ad8677a693124ea4011b067e615082` |

Phase 3 switched revisions on December 2 at 12:50. The 192 affected vertex-check
failures were rerun; the archive documents all retained Phase 3 records as equivalent
to `7a8f291`. These are group-level provenance statements, not a claim that every
record independently stores a source hash. The historical tag is documented but is
absent from the current local checkout; use the full commit identifiers above.

The cluster grid used one CPU thread on Intel Xeon Platinum 8468 nodes, a one-hour
per-instance limit and 8 GB of address space. `EXPERIMENTS.md` records Couenne 0.5.8
from the AMPL COIN-OR distribution. The local forensic reruns used SCIP 10.0.3 on
an 18-core Mac, with 30 minutes per selected task and feasibility tolerance `1e-9`
(retrying unresolved endpoints at `1e-8`). The archive does not provide a complete
per-run solver/library version manifest; current installed versions must not be
substituted for missing historical provenance.

The supplied current source additionally contains direct binary-DAG interval
extraction, revised structural and conditional-query safeguards, and richer
cut/residual diagnostics. The archived runtimes do **not** measure these changes;
no speedup for the new compiler path is established by the historical grid. The
separate current checks described below measure that path on selected models. To rerun
historical inference, use a separate checkout of the relevant revision, its experiment
plan and manifests, and the recorded settings/environment. Disabling direct extraction
in today's source alone does not recreate the historical implementation. Missing
environment details limit exact reconstruction; the frozen outputs remain the inputs
for reproducing the published analysis.

New ordinary CN inference records include `compilation_method`, as do the compile
and enumerate stages. Fresh builds distinguish `direct_dag_intervals`, `local_programs`
and CJT's `structure_only` mode. A vertex-cache hit reports `cached_or_unknown`, because
legacy `.vtx` files do not record the compiler mode, even if a companion `.cn` is present.
A `.cn`-only hit uses that file's recorded mode (`unknown` for legacy files). This
metadata addition does not rewrite or infer compiler modes for historical records.

## Current analysis of the frozen outputs

The current analysis scripts apply output validation, numerical residual audits,
reference exclusions and matched-support comparisons to stored outputs. These
post-processing changes are distinct from both the measured inference code and the
current inference implementation. Archived README descriptions are historical: their
phrases “exact-arithmetic check” and “exactly checked primal point” describe evaluation
of rationalized floating-point residuals, not an exact-feasibility certificate. The
current paper and audits make this distinction explicit.

The paper reports R/D/NR trees, polytrees, k-trees and DAGs, the ten BN-derived
models, the Emergency/Healthcare/Operations application classes, and the dedicated
width sweeps. Random chain graphs, Supreme Court stress instances, Smokers/Factual
benchmarks, alternative DAG readings and aligned strong-evidence diagnostics remain
artifact-only. Their stored results and generated tables are retained for provenance;
for example, `outputs_v2/class-court-stress.tex` and `csv/court_stress.csv` are not
included in the revised appendix. ARIEL and the previous full-joint methods remain
in the paper's evaluation; L2U and CN-MC are excluded.

To rebuild the analysis from the repository root (unpack only if `results/` and
`results_forensics/` are absent):

```bash
uv sync --group dev                                        # numpy, scipy, matplotlib, pandas
docs/research-chain-lcn/icml2027/data/unpack_results.sh    # -> results/, results_forensics/
uv run python docs/research-chain-lcn/icml2027/make_artifacts.py        # validation/reference audits, numbers.tex
uv run python docs/research-chain-lcn/icml2027/make_class_artifacts.py  # ordinary class tables/figures, numbers_class.tex
```

- `make_artifacts.py` writes `outputs_v2/numbers.tex` (the `\num…` macros: guarantee violations,
  forensics classes, Couenne cross-check, 2^n agreement) and `outputs_v2/csv/`
  (`rows_<block>_<ev>.csv`, `violations_realizable.csv`, `violations_forensics.csv`,
  `engine_disagreements.csv`, `reference_audit.csv`, `forensic_check_audit.csv`). It also writes
  `class-court-stress.tex` and `csv/court_stress.csv`. The violation
  and disagreement CSVs can also identify inputs for separate forensic reruns; rebuilding
  the analysis does not launch them.
- `make_class_artifacts.py` writes the ordinary class tables and figures,
  `class-support-sensitivity.tex`, and `outputs_v2/numbers_class.tex` (the `\cls…`
  macros). Its audit CSVs include `population_audit.csv`, `common_support.csv`,
  `fixed_evidence_support.csv`, `paired_cut_comparison.csv` and `cut_sensitivity.csv`.

## Review analyses and targeted current checks

`make_review_artifacts.py` produces `class-audited-completion.tex`, paired
conditional interval-width tables, `numbers_review.tex`, and the corresponding
`audited_completion.csv` / `interval_informativeness.csv`. The audit table uses
the exact Figure 2/3 populations. A fully reference-eligible task requires valid
outputs and both structurally exact, uncut, certified, audit-surviving endpoints
for **every** requested unobserved atom. Its conditional denominator also retains
tasks with no reference record. The width tables intersect all six methods on
complete query intervals, rather than intersecting lower/upper ends separately.
No vacuous baseline is rendered in the paper's tables.

Figure 2 now restricts all three methods to the same 50 realistic tasks actually
attempted by all three; failed attempts remain in that population. Figure 3
continues to show all 171 realistic models. The historical numerical completion
curves remain distinct from the audit-filtered task counts.

`run_current_checks.py` defines a small, fixed measurement set, stored separately
in `data/current_checks/`. Each cell uses a fresh subprocess and no shared cache.
The compiler control switches only `direct_intervals` on the same source and
seed-1 models at widths 1, 3, 5, 7, 10 and sizes 20, 50. The process limit is
60 seconds, including imports and parsing; reported parsing and compilation
times exclude imports and are recorded separately. A timeout is **not** a
lower bound of 60 seconds on compilation alone. Completed pairs compare every
row identity and endpoint. Each cell is measured once; these are illustrative
local controls, not population runtime estimates.

The optimized-width check runs IVBP/CDVE on seed 1 at widths 5, 7, 10 and sizes
20, 50. The additional class check runs CJT (SCIP), CVE, IVBP and CDVE on the four
explicit model paths in `MODELS`, with no evidence and with the first atom in
lexicographic order set to one. Inference has a 30-second task limit (a
40-second outer watchdog also covers imports and parsing). There is no imposed
8 GB address-space limit for these local checks. CDVE uses its deterministic
restart seeds. All failures/timeouts are retained. The compiler records include
complete row endpoints; inference records include returned intervals, build/run
timings, structural flags and solver outcomes.

The local machine is an Apple M5 Max. `environment.json` records OS, Python,
library and SCIP versions and source hashes. BLAS/OpenMP thread environment
limits are one, with one worker; remaining solver options use their defaults.
These timings are never pooled with the archived Xeon grid. Current checks
demonstrate the described configuration on selected cases, not that the entire
archived experiment has been rerun or its numerical certificates validated.

Reproduction from the repository root (existing measurement files are reused):

```bash
.venv/bin/python docs/research-chain-lcn/icml2027/run_current_checks.py --cpu 'Apple M5 Max'
.venv/bin/python docs/research-chain-lcn/icml2027/make_class_artifacts.py
.venv/bin/python docs/research-chain-lcn/icml2027/make_review_artifacts.py
.venv/bin/python -m pytest tests/test_icml_review_analysis.py tests/test_icml_artifact_analysis.py tests/test_icml_reference_audit.py tests/test_icml_inference_safeguards.py tests/test_icml_theory_regressions.py tests/test_icml_residual_checks.py -q
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd docs/research-chain-lcn/icml2027/main.tex
```

Use the actual CPU label when collecting on another machine. Do not mix new
measurements with existing files from another environment. To repeat every
timing, first move the entire `current_checks` directory aside. The paper's
new tables are derived from these raw records by `make_review_artifacts.py`.
  `paper_scope_audit.csv` records the selected reference tasks, structural status and
  endpoint-exclusion counts for the displayed classes. The `\clspaper…` macros
  also include containment and independent-joint diagnostics. These macros in `numbers_class.tex` use the union of the displayed class
  columns, with the same no-evidence deduplication and evidence-task selection.
  Broader diagnostic totals remain available in the artifact and are not substituted
  for these paper-scoped counts.
- The dedicated treewidth sweep has its own generator and retained assets. The two
  commands above do not regenerate that sweep.

`main.tex` inputs the generated macro files and tables. The generators need the unpacked
records, the matching instance files under `benchmarks/` (for class metadata, queried atoms
and model identity), and the supplied `experiments/analyze_results.py`. No inference solver,
cluster connection or new inference run is needed. Rebuilding the published analysis uses
the current analysis scripts with these frozen inputs; running the historical analysis
scripts would instead reproduce their earlier selection and reporting rules.
