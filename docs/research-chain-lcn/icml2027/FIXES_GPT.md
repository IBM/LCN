**Remaining fixing plan after the third review — 9 December 2026**

Status: R3.2, R3.3 and R3.4 implemented and validated on 9 December 2026. R3.5's abstract wording correction is complete; its optional table redesign remains deferred. R3.1 (ordinary instance-table width metadata) remains open. The four main second-review fixes are complete and remain closed. Their implementation record is preserved in FIXES_GPT_ROUND2_IMPLEMENTED.md, and the second review in REVIEW_GPT_ROUND2.md. This plan addresses R3.1–R3.5 of the current REVIEW_GPT.md.

Keep ARIEL and the previous full-joint methods; keep L2U and CN-MC excluded. Preserve the dedicated treewidth sweep, its data/assets/generator, and its deferred remote results. The ordinary instance-description table is in scope. Use existing local records; no full solver-grid rerun is required.

| Priority | Issue | Deliverable |
|---|---|---|
| P1 | R3.1 | Restore constructed-width statistics in the ordinary instance table without changing its attempted population |
| Complete | R3.2 | Generated support-sensitivity table and main-text interpretation with explicit support counts |
| Complete | R3.3 | Measured/current implementation statement, corrected artifact README, and explicit compiler-mode provenance for future results |
| Complete | R3.4 | Canonical component definition, complete proof boundary case, accurate compound-query cost, consistent numerical scope wording |
| Wording complete | R3.5 | Abstract speed claim narrowed; optional main accuracy-table redesign deferred |

**1. Restore the instance table's width metadata (R3.1).**

Files: make_class_artifacts.py:table_instances; outputs_v2/class-instances.tex; caption at main.tex:4714; tests/test_icml_artifact_analysis.py.

- Separate population metadata from solver-specific metadata. Continue deriving the number of tasks and basic instance characteristics from the retained attempted population.
- Read `nlp_stats.max_cluster_atoms` from the matching no-evidence CJT reference record, regardless of whether ARIEL or another method provided the generic population exemplar. Use largest cluster minus one for the displayed constructed width.
- Preserve tasks lacking a reference or structural metadata. Do not filter the table's instance population by width availability or by solver success. Report how many widths are available if the count differs from the population, and use `--` only when no appropriate metadata exist.
- Regenerate the ordinary table from the archive. The current archive has widths for all **2,071 displayed no-evidence tasks in 16 subclasses**. Check these data-derived landmarks: R/D trees width 1; R/D k-trees width 3; NR k-trees range 3–7; Emergency range 2–9; Healthcare 2–5; Operations 2–3. Do not hard-code those values in the generator.
- Add a focused regression containing a non-CJT population exemplar with no `nlp_stats`, a matching CJT record with width, and an attempted task with no reference. Verify both metadata recovery and unchanged population counts.

Completion: width cells agree with archived CJT statistics, the 16 subclass population counts stay unchanged, and no dedicated sweep asset is regenerated or edited.

**2. Publish the existing sensitivity result and its support (R3.2) — implemented.**

Files: make_class_artifacts.py; new generated support-summary table; main.tex Setup/Evidence and main conditional-results paragraph. Reuse `common_support.csv` and `fixed_evidence_support.csv` computations.

- Add a compact appendix table with distinct panels for same-endpoint comparisons across methods and fixed query support across all displayed evidence levels.
- Show the reference scope, lower/upper endpoint counts, distinct base-model counts, and paired CVE/ARIEL MAEs. The common-support set currently requires all six retained approximate/local methods; label that intersection accurately rather than implying it was constructed from just CVE and ARIEL.
- Keep lower and upper populations separate. Fixed support excludes any atom observed at a displayed level. Preserve the distinction between original model files, base models, evidence tasks, and endpoints.
- Include no-evidence and three-evidence values at minimum; the full four-level values can remain in the CSV or a compact second panel.
- Add one main-text sentence stating that the ranking reversal persists on the fixed realistic intersection of 23–25 base models, with a table reference. State that this supports a restricted empirical pattern, not general conditional robustness.

Archive checks:

| Panel | Lower endpoints / base models | Upper endpoints / base models |
|---|---:|---:|
| Dense synthetic | 45 / 26 | 54 / 34 |
| Realistic | 70 / 23 | 76 / 25 |

On realistic fixed support, CVE/ARIEL lower MAEs are 0.10692952/0.00375748 at no evidence and 0.04108526/0.18899094 at three atoms; upper MAEs are 0.33950323/0 and 0.07980727/0.56312492. Read these from the shared summary rather than copying them into source prose.

Completion: every displayed value/count reconciles with its CSV, the main text names the limited support, and the existing accuracy reference and attempted denominators remain unchanged. Existing data suffice.

**3. Make measurement provenance explicit (R3.3) — implemented.**

Files: main.tex Software and Data/Setup; docs/research-chain-lcn/icml2027/data/README.md; experiments/run_algorithm.py ordinary inference metadata if updating future records.

- Add a short paragraph identifying the frozen measured grid and distinguishing inference measurements from later reanalysis of stored outputs.
- Use recorded provenance: `icml2027-grid-2026-12-01`, phase-3 commit `7a8f291`, and evidence-fix commit `02d5ea3`, as documented in the archive README. Use the archive's full identifiers and solver/library versions where available; do not invent provenance for records where it is missing.
- State that the supplied current implementation additionally contains direct binary-DAG interval extraction and revised structural/conditional safeguards. Historical runtimes are not measurements of these changes. Identify how to use the archived implementation/settings when reproducing the historical experiment.
- Record the actual `compilation_method` in ordinary inference results, as already done by the compile/enumerate branches. Preserve archive records. A small ordinary-run check should verify that `direct_dag_intervals` is visible in result metadata when that path is used.
- Correct the README: Supreme Court models are excluded from headline accuracy aggregates but included in the separately labeled attempted-run stress table.
- List the two current analysis-generation commands and their required local archive/instance inputs. Explain that rebuilding tables requires no inference rerun.

Completion: a reader can distinguish measured code, current code, and analysis code; reproduce the published tables from archived records; and identify the compiler mode of new results. No new runtime claim is made for the revised default compiler without measurements.

**4. Finish the formal consistency corrections (R3.4) — implemented.**

File: main.tex, with existing focused theorem/algorithm tests used where applicable.

1. Define chain components as connected components of the undirected subgraph, including isolated vertices. Require no directed edge within a component and an acyclic component contraction. An undirected graph has a single component only when connected. Make the main definition match the appendix's actual construction.
2. Complete the FPTAS proof's empty-positive-evidence branch before choosing an extremizer. If no original scalar pair has positive mass, reductions retain only positive multiples of such pairs and discard zeros; both exact and approximate algorithms return [0,1]. Then retain the existing proof for positive evidence. Reuse impossible-evidence tests for CVE/CVE epsilon; add a small substantive boundary case only if that combination is not already covered.
3. Make CVE's cost scope consistent. The simplest correction adds O(A_Z C d) per query node for the described atom loop, besides O(m C^2 d^{w*+1}) and the separately excluded reductions. Update the main algorithm table, theorem, proof, and all-marginals statement consistently. With A total atoms, the latter read-off contribution is O(A C d) under the same maximum-size convention. An alternative shared aggregation implementation needs its own argument; it is unnecessary for this reporting repair.
4. Qualify marginal attainment by consistency in the introductory CJT paragraph, and refer empty queries to the stated [0,1] convention.
5. Correct “full support” to “full support of the parent marginal”; close the HiGHS parenthesis; restrict the perturbation parameter to 0 < delta <= 1.
6. Replace the stale claim that compound factorization is untested with the actual sufficient true/unknown check and its scope. Qualify the fallback-box summary by exact or independently validated outward coordinate bounds, matching the detailed numerical discussion.

Completion: definitions/restatements agree; no proof chooses an extremizer from an empty set; the complexity includes the described compound read-off; numerical summaries do not strengthen the detailed guarantees. These are localized corrections, not a revision of the core CJT theorem or a new consistency solver.

**5. Tighten the empirical summary (R3.5) — wording implemented; optional redesign deferred.**

- Replace the abstract's general “faster alternative on the evaluated instances” with a scoped statement such as “fast alternatives on several evaluated classes,” preserving the qualifications about compilation and inference guarantees.
- Keep runtimes explicitly conditional on each method's completion subset; do not infer a paired ordering from aggregate times.
- Optional: make dense D the main accuracy summary, or separate R/D while reducing the number of main-table columns. Retain R in the certification study and preserve the detailed appendix results. This editorial redesign is lower priority than restoring the missing width data and publishing the sensitivity result.

Completion: the speed claim matches the supported regimes. If the main table is redesigned, check it at normal PDF scale and keep method/coverage/rounding information legible. No change to the agreed baseline set is needed.

**Execution and verification**

1. Repair width metadata selection and generate the support summary from shared analysis outputs.
2. Apply the targeted formal/prose corrections and provenance documentation/metadata changes.
3. Regenerate affected ordinary artifacts into staging from local records, preserving the dedicated sweep. Compare reference masks, paired counts, cut totals, population counts, and existing accuracy values; investigate unexpected changes.
4. Run focused analysis/provenance/boundary regressions appropriate to the changes. The current review baseline is **177 passing tests**.
5. Build the PDF, inspect the ordinary instance table and support-summary layout, check references/citations and overflow, run `git diff --check`, and verify protected sweep hashes/source passages.
6. Update this file with actual implementation and validation results when the work is done. Do not mark the proposed changes as completed merely because the previous four-issue plan is complete.


**R3.2 implementation record — 9 December 2026**

Added the generated `outputs_v2/class-support-sensitivity.tex` (Table 29, page 82 of the rebuilt PDF). Its 16 rows contain two panels: the four realistic classes with no evidence versus pooled evidence on common method support, and dense/realistic fixed query support across all four evidence levels. Each panel states lower/upper endpoint counts, distinct base-model counts and CVE/ARIEL MAEs. Both intersections require all six retained approximate/local methods; the caption makes that selection rule explicit.

The main text now states that the realistic ARIEL–CVE ranking reversal persists on fixed queries but is supported by only 23–25 base models. The appendix distinguishes method support within each evidence group from fixed support across evidence levels and limits the interpretation to surviving queries. Counts in prose and the caption are generated from the same summaries used by the existing CSVs.

Validation: all **33 artifact-analysis tests passed**. Full class-artifact regeneration completed from local archived records, and all 16 displayed rows were independently reconciled against the generated CSVs. Every pre-existing table/CSV and every pre-existing numerical macro value remained unchanged; the only output additions are the new table and three support-count macros. The existing reference masks, task denominators, paired cut comparisons and accuracy values are preserved. The PDF build passed, with no unresolved references/citations, overfull boxes or oversized floats. The new table and main-text passage were rendered and inspected. Main text still ends on page 9; the full PDF remains 83 pages. Protected treewidth sources/assets and `git diff --check` passed. No inference runs or remote data retrieval were needed.

That implementation addressed only the sensitivity-results request (R3.2). The subsequent localized corrections are recorded below.

**R3.3–R3.4 implementation record — 9 December 2026**

The manuscript now defines chain components canonically, including isolated vertices,
and qualifies marginal attainment by consistency. The FPTAS proof handles an empty set
of positive-evidence pairs before selecting an extremizer: exact and approximate CVE
both return `[0,1]`. The main algorithm table, complexity theorem and proof include
`O(A_Z C d)` for a compound query node's atom loop and `O(A C d)` across all queried
atoms, in addition to elimination and separately counted reduction costs. The parent
support statement, HiGHS punctuation, probability-parameter range, sufficient compound
factorization test and numerical fallback-box qualifications are corrected. The
abstract now claims fast alternatives on several evaluated classes (R3.5), without a
uniform or paired speed ordering.

Software and Data and the experimental Setup distinguish the frozen measured revisions,
the current inference implementation, and the current reanalysis of stored outputs.
The artifact `data/README.md` records the full historical commit identifiers, available
solver/environment details, and the gaps in historical version metadata. It explains
why disabling direct extraction alone cannot reproduce the old implementation, gives
the two analysis-generation commands and their inputs, and corrects the Supreme Court
stress-table description. Historical README terminology is identified as superseded
where it implied exact feasibility. Archived records and their READMEs were preserved;
historical timings are not attributed to the newer compiler or safeguards.

Ordinary CN inference results now include `compilation_method`. Fresh runs identify
direct extraction or local programs; CJT identifies structure-only construction.
The enumerate branch uses the same provenance rule. A vertex-cache hit is reported
as `cached_or_unknown`, since `.vtx` files lack compiler provenance and a companion
`.cn` alone cannot establish it. A `.cn`-only hit preserves its recorded compiler mode.

Validation:

- **148 tests passed**: 49 inference-safeguard/FPTAS tests and 99 harness/theory
  regressions. New cases cover fresh direct/generic compiler metadata, vertex-cache
  provenance with and without a companion `.cn`, interval-cache provenance, and
  impossible versus possible evidence for exact CVE and epsilon values 0.01, 0.1 and 1.
  The FPTAS/safeguard run emitted upstream pyAgrum/NumPy deprecation warnings.
- The PDF rebuilt successfully: **83 pages, main text ending on page 9**, with no
  unresolved references/citations, overfull boxes or oversized floats. The revised
  main complexity table and appendix provenance passage were rendered and inspected;
  the complexity theorem and proof boundary case were also checked in extracted text.
- All **85** snapshotted result assets/generator files retained their hashes; the
  protected treewidth assets and both protected source passages remained unchanged.
  `git diff --check` passed. No result-table regeneration, experimental-grid rerun or
  remote retrieval was needed.

R3.1 and the optional R3.5 table redesign are outside this localized correction pass
and remain deferred. The previously published sensitivity results and agreed baseline
set are preserved.
