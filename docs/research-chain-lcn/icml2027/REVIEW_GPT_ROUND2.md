**Second ICML review — 9 December 2026**

Paper: “Advances in Marginal Inference for Chain-Graph Logical Credal Networks.”

This is a fresh review of the revised main.tex, its proofs, the current 82-page PDF, the generated tables and audit CSVs, and relevant inference/analysis code. Three specialist reviewers independently re-examined theory, experiments, and presentation. The first assessment is preserved in REVIEW_GPT_ROUND1.md; the earlier implementation history is in FIXES_GPT_ROUND1.md. FIXES_GPT.md now gives the remaining correction plan.

Scope follows the author's decisions: L2U and CN-MC remain excluded; ARIEL and the previous full-joint methods remain. The deferred treewidth sweep is not treated as an outstanding demand in this review. No manuscript, inference code, or experimental artifact was edited during this pass, and no full solver grid was rerun.

**Overall assessment**

The revision is substantially stronger. I found no further substantive defect in the central CJT exactness proof under H1–H4, the family-realizability characterization, or the main CVE/IVBP arguments under their stated exact-arithmetic assumptions. The earlier impossible-evidence counterexample is now handled, the formulation-size claim uses constructed width, and the main narrative distinguishes numerical solving from mathematical exactness.

My current recommendation is **borderline (5/10), leaning weak reject until the remaining certificate and comparison claims are corrected**. The objections are now concentrated and repairable: rational residual evaluation still gets described as exact feasibility, a cut comparison uses different task populations despite claiming pairing, and binding status is confused with dependence on an unvalidated cut. There is also a localized missing-consistency condition in the compilation bound-transfer proposition. None of these findings establishes that the main CJT formulation is wrong or that the headline no-evidence advantage disappears.

Confidence is high in the concrete source/data findings and moderate in the overall ICML significance assessment. This review is not a formal verification or an exhaustive literature survey.

**Strengths**

1. **A clear central contribution.** CJT offers a useful LCN formulation over cluster marginals, with explicit assertion discharge and sufficient exactness checks. The ordered-row comparison also helps explain why it improves on the full-joint program. The revised introduction and operational description make this contribution easier to identify.

2. **The main mathematical repairs are convincing.** The positive-evidence qualification repairs the relaxed CJT theorem without weakening full H1–H4 exactness. Zero-safe reconstruction, the revised assertion count, and the separation between formulation size and solver runtime are supported by the arguments inspected.

3. **A principled compilation analysis.** The paper distinguishes local-set widening, independent row selection, factorization, and product-Markov structure. Family realizability is now presented with the other sufficient hypotheses rather than as a standalone exactness guarantee. The local-set polytope and row-enforcement arguments withstand this second inspection.

4. **More credible numerical analysis.** Attempted tasks survive reference failures; invalid and incomplete successful outputs are rejected; reference masks reach the scoring functions; actual percentile limits are clustered by base model; paired tests retain base-model grouping. An independent archive scan found no remaining incomplete retained successful records, and no binary-complement/simplex violations above 1e-6 among retained successful or timed-out outputs.

5. **The principal qualitative comparison survives matched-support checks.** On identical endpoints across the six methods in common_support.csv, ARIEL has lower MAE than CVE in all four realistic classes without evidence, while CVE has lower MAE in all four under evidence, at both endpoints. The fixed-evidence intersection preserves that reversal, although its support is small. This is useful positive evidence, not merely a qualification.

6. **Appropriate attribution and broader stress reporting.** Existing credal inference machinery is credited, CDVE agreement is described empirically, application models are identified as generated, and difficult compound models appear in a separate stress table. ARIEL and full-joint prior work remain visible.

**Remaining weaknesses and proposed repairs**

**R2.1 — Exact residual evaluation is still mistaken for exact feasibility. Major reporting/validation issue; high confidence.**

The checker in lcn/inference/utils/global_solvers.py:289 converts floating-point values and coefficients to fractions and evaluates residuals exactly, but counts a constraint as violated only when its residual exceeds the default tolerance of 1e-9 (lines 297–299 and 336–338). The predicate exact_primal_checked in make_artifacts.py:154–164 accepts zero counted violations and calls that primal feasibility; it does not require zero residual.

All **1,212 selected forensic solves marked _good** have positive exact residuals, with a maximum of **9.9988720888e-10**. For example, the selected tree_large_fr_ar / ev1 / tree_fr_ar_n50_1.lcn, x13:max solve has that residual, zero counted violations, 569 checked rows, and no skipped rows. A separate one-variable check of x=0.5 at x=0.5000000005 reproduces the distinction: positive residual, but n_violated=0.

Therefore main.tex:4702 (“exact checking establishes primal feasibility”) and :4735 (“Such points establish attainability”) remain too strong. Exact arithmetic measures the residual accurately; it does not turn a nonzero residual into feasibility. This does **not** demonstrate that the numerical endpoint values are incorrect. It does mean that the forensic evidence is weaker than described, particularly when conditioning can amplify perturbations.

**Repair:** take the already chosen numerical-results path consistently. Describe these as rationally evaluated residual checks passing a stated tolerance, record that tolerance and maximum residual, and reserve independent feasibility/attainability labels for reconstructed exactly feasible witnesses. Keep primal-based brackets explicitly numerical. Do not silently reinterpret the existing 1e-9 checks as exact certificates or require a new full grid merely to correct this distinction.

**R2.2 — The certification table claims a paired cut comparison but uses different attempted populations. Major reporting issue; high confidence.**

The caption at main.tex:4708 says cut and uncut CJT concern “the same attempted pairs.” For dense trees and dense polytrees, however, cut_sensitivity.csv records **300 uncut attempts versus 420 cut attempts**. Their endpoint denominators are 15,340 versus 21,140. The rate function at make_class_artifacts.py:912–915 drops missing records, so each percentage uses its own method's attempts, while class-cert.tex displays one union count of 420. Missing runs are not counted as failures by this function; the problem is the misleading shared denominator and pairing claim.

The actual matched comparison is favorable to cuts:

| Class, with evidence | Matched tasks | Uncut completed | Cut completed | Additional cut-only tasks |
|---|---:|---:|---:|---:|
| Dense trees | 300 | 59/300 (19.7%) | 169/300 (56.3%) | 120, none completed |
| Dense polytrees | 300 | 39/300 (13.0%) | 170/300 (56.7%) | 120, none completed |

The published approximately 40% cut rates are 169/420 and 170/420. Thus the issue does not erase the observed improvement; the paired result is stronger. The current table simply does not show the comparison its caption claims.

**Repair:** report cut/uncut success on the intersection of attempted task identities, with explicit numerators and denominators. Keep all-attempted summaries separately, with a denominator for each method. Update the generated certification table, numerical prose, and caption together.

**R2.3 — A nonbinding unvalidated cut is still a dependency. Moderate methodological issue; high confidence.**

make_class_artifacts.py:416–427 defines cut_dependent using only cut_binding. Nonbinding does not imply harmless: minimizing over feasible objective values {0, 0.5} after imposing an invalid lower cut of 0.1 returns 0.5; the cut is nonbinding at that solution but has removed the true optimum. Nonconvex programs make this distinction material.

Among **164,308 numerically certified evidence endpoints** in the cut-run records:

| Provenance | Endpoints |
|---|---:|
| A cut was applied | 82,770 |
| Applied and marked binding | 78,293 |
| Applied but not marked binding | 4,477 |
| No cut was applied | 81,538 |

The current “certified_without_binding_cut” total of 86,015 includes those 4,477 applied-cut endpoints. It must not be interpreted as independently certified without CVE. The newer runtime metadata already makes the right distinction: independent_of_cve is false whenever a cut is used (cjt.py:1213).

**Repair:** distinguish cut application, binding status, outward validation, and an independent uncut solve. Count every unvalidated applied cut as a dependency. Keep binding status as a diagnostic; neither binding nor nonbinding alone validates or invalidates the reported value. Rebuild the sensitivity CSV and corresponding wording at main.tex:4625–4643 and :601.

**R2.4 — Compilation bound transfer is false for inconsistent LCNs under the paper's convention. Localized theorem error; high confidence.**

Definition of conditional bounds at main.tex:926–940 assigns [0,1] when the distribution set is empty, including marginal queries. The inclusion proposition at :485–486 and its restatement/proof at :3044–3083 nevertheless transfer marginal bounds for any factorizing LCN, without requiring consistency. Empty distribution sets are vacuously factorizing.

Counterexample: two isolated roots A and B, with sentences P(A)=0, P(A)=1, and P(B)=1/2. The LCN distribution set is empty. Compilation uses the simplex for A's infeasible local set and keeps B's singleton probability 1/2. Its B interval is [1/2,1/2], which does not contain the stipulated original [0,1]. Distribution-set inclusion remains true; the bound consequence does not.

The conditional clause should also use explicit existence of an original positive-evidence distribution. Under the empty-set convention, merely writing positive upper evidence probability is not a safe substitute for consistency. The related transfer statement at :546–547 needs the same qualification. Full CJT exactness already assumes a nonempty LCN set and is unaffected.

**Repair:** retain unconditional distribution-set inclusion. Require a consistent, factorizing LCN for marginal bound transfer, and require some p in the original LCN set with p(e)>0 for conditional transfer. Propagate the distinction to the introduction and summaries. Qualify the root identity K_v=F_v at :2952–2953 by local feasibility.

**R2.5 — The sensitivity analyses' findings and limited support should appear in the paper. Moderate presentation/evidence issue; high confidence.**

main.tex:570 and :4643 point to CSVs without stating their main findings. This matters because Table 2 compares completion-dependent subsets and the evidence figure has particularly low reference coverage at harder levels.

| Fixed-support panel | Lower endpoints / base models | Upper endpoints / base models | Original model files |
|---|---:|---:|---:|
| Dense synthetic | 45 / 26 | 54 / 34 | 240 |
| BN-derived and application-inspired | 70 / 23 | 76 / 25 | 243 |

The realistic fixed-support comparison is informative: lower MAE for CVE/ARIEL changes from **0.10693/0.00376 without evidence** to **0.04109/0.18899 at three evidence atoms**; upper MAE changes from **0.33950/0** to **0.07981/0.56312**. Thus the reversal persists on unchanged query support, but is supported by only 23–25 base models. A reader should not have to reconstruct that result from separate CSVs.

**Repair:** add a compact appendix table with common-support and fixed-support counts and paired MAEs, plus one main-text sentence giving the supported result and its restricted scope. Additional experiments would strengthen external validity, but the existing data already support this reporting fix.

**R2.6 — The measured version and the supplied implementation need a clear boundary. Moderate reproducibility issue; high confidence.**

The paper describes archived measurements and HiGHS compilation, while the current compiler defaults to newly added direct interval extraction for eligible DAGs (credal_network.py:303 and :438–440). Current CJT also contains the new conservative relaxed-conditional safeguard. These changes were not used to regenerate the historical runtimes or inference outputs. FIXES_GPT_ROUND1.md explains this, but the manuscript should stand on its own.

There is also a concrete stale statement at data/README.md:18–19: Supreme Court models are said to be excluded from the paper, despite the new stress table at main.tex:4682–4687.

**Repair:** add a short measured-version/current-version statement with actual archived run commits and artifact commands. Correct the stress-set documentation. Do not claim new runtime gains for the revised compiler without measurements. This recommendation does not require retrieving the deferred treewidth records or rebuilding the whole artifact package.

**R2.7 — Several formal details still need a small correction pass. Minor to moderate; confidence noted below.**

- **Chain components, medium confidence/severity:** main.tex:321–325 allows a partition into disconnected compound blocks. An empty two-node graph can therefore be declared one component, conflicting with the subsequent DAG/singleton interpretation. Define components as maximal connected components of the undirected subgraph; a disconnected undirected graph can have several.
- **Impossible evidence in the FPTAS proof, high confidence/minor:** :3995–4005 immediately chooses a positive-evidence extremizing pair although the theorem covers impossible evidence. Add the empty-positive-pair case explicitly; both algorithms return [0,1], so this is a proof omission rather than a counterexample to the guarantee.
- **CVE read-off complexity, high confidence/minor:** :3737–3768 states time per query node while the described implementation computes each atom of a compound node separately. Account for the additive O(A_Z C d) read-off cost, state the bound per atom, or supply a shared aggregation argument.
- **Small source edits:** :2793 should say full support of the parent marginal; :2977 has an unmatched opening parenthesis; the perturbation example at :3212 should restrict 0<delta<=1.

**R2.8 — The main accuracy summary could better emphasize informative intervals. Editorial improvement; moderate confidence.**

Table 2 pools sparse R and dense D even though main.tex:561 reports median interval widths of 1.00 and 0.27 respectively. Pooling a nearly vacuous regime with an informative one makes very small errors less revealing. The dense/sparse appendix split already supplies the alternative. The 19-column main table and several legends are also small in the rendered PDF.

**Repair:** consider making dense results the main accuracy summary, or expose R/D separately while retaining sparse instances as a certification study. Narrow the abstract's “faster alternative on the evaluated instances” to “on several evaluated classes”: the realistic aggregate, for example, reports CVE 277 s versus CJT 72 s, on different completion subsets. These are presentation refinements, not a demand to remove difficult cases or change the established baseline set.

**Second-pass validation and limits**

- The four focused regression files passed **38 tests**. Passing these tests does not establish the untested theorem boundary cases or exact feasibility of archived solver points.
- Independent raw-record checks found no remaining incomplete retained successful outputs and no complement/simplex error above 1e-6; the maximum observed complement residual was about 1e-8.
- The current PDF has no unresolved references/citations, overfull boxes, or oversized floats in its build log. Main text ends on page 9; I have not asserted a venue page-limit violation without the final ICML 2027 rules.
- The reviewed main.tex SHA-256 is 0ad1ab775abe0f4de4f4c8ac60877c841709f3ad7cb01e743addb4491165d2fb. Source locations refer to that version.
- No new demand is made to restore L2U/CN-MC, rerun the full grid, or work on the deferred treewidth sweep.
