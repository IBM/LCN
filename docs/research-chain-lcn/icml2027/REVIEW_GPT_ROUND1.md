**ICML reviewer assessment — 9 December 2026**

Paper: “Advances in Marginal Inference for Chain-Graph Logical Credal Networks.”

Reviewed the current working copy of main.tex, including the appendix proofs, generated tables and numerical macros, selected raw experiment records, and the experiment and artifact-generation code. Three additional reviewers examined theory, experiments, and presentation. Existing REVIEW.md and FIXES.md were not used as the basis of the assessment. The existing PDF is slightly older than the source, so observations about its layout are provisional. The full solver grid was not rerun, and this is neither formal verification nor an exhaustive external literature survey. Source line numbers below refer to this working copy.

**Overall assessment.** The paper has a potentially strong algorithms contribution: CJT replaces joint-state optimization with a smaller cluster-marginal formulation while explicitly accounting for the LCN independence constraints. The main exact-arithmetic arguments are substantially more careful than the abstract suggests, especially concerning zero probabilities and the distinction between the LCN set and a compiled strong extension. The experiments offer promising evidence of substantially better certification without evidence.

I would currently lean **weak reject, with substantial revision needed**. The most consequential problems are invalid CN-MC outputs being scored as successful baseline results, overstatement of numerical certification, and reference-dependent omissions from the evaluation population. There is also a concrete counterexample to the relaxed conditional outer-bound clause, although it does not invalidate CJT exactness under all four hypotheses. These issues are repairable; they do not justify discarding the central method. Confidence is high in the identified source/data inconsistencies and moderate in the overall novelty assessment.

**Strengths**

1. **A useful central formulation.** The projection/reconstruction argument explains why local marginals can replace the joint for hosted queries without assuming that every original LCN distribution factorizes over the chosen tree. This is a meaningful reduction beyond applying an ordinary junction-tree algorithm.

2. **Careful handling of zeros.** The running-intersection reconstruction and assertion reduction explicitly handle zero separator marginals. The main CJT exactness result avoids a hidden strict-positivity assumption. The distinction between positivity-dependent chain-graph factorization and zero-safe DAG factorization is valuable.

3. **A principled account of compilation error.** The paper separates local-set widening, independent row selection, factorization, and product-Markov conditions. Its family-realizability characterization and counterexamples explain when compilation can preserve bounds and when it can fail.

4. **Substantial theoretical support.** The convex-hull and vertex-product arguments correctly account for conditional extrema with positive evidence but possibly zero lower evidence probability. The CVE covering invariant treats both extrema, zero pairs, rescaling, and provenance of factors. The FPTAS statement makes its bounded-width, bounded-domain, and compiled-input qualifications explicit.

5. **A broad and informative experimental design.** Dense realizable instances address the near-vacuity of the sparse class; non-realizable additions probe compilation error; compound components, evidence, solver comparisons, ordered-row ablations, and width sweeps probe different limitations. The no-evidence certification comparison is encouraging: the reported small synthetic grid has 467/480 fully certified CJT instances, versus 109 for the full joint and 232 for the ordered-row joint.

6. **Unusually candid supporting material.** The appendix provides algorithms, worked examples, dependency maps, counterexamples, solver limitations, and forensic re-solves. Generated numerical macros and archived records are good foundations for reproducibility. The manuscript acknowledges that conditional-reference coverage is limited and that numerical hull operations are not formally validated.

**Weaknesses, ordered approximately by revision priority**

**W1 — Invalid CN-MC baseline outputs are counted as successful inference. Severity: blocking. Confidence: high.**

The raw records contain intervals with lower bound 1 and upper bound 0, yet label the run “ok” and its guarantee “inner.” For example, results/tree_small_fr_ar/ev0/cnmc.shard14of60.jsonl records tree_fr_ar_n6_4.lcn with lower=[1,1], upper=[0,0] for x1 through x5. This is an invalid result, not an inaccurate inner interval.

The problem is widespread. After the current class selection, consistency exclusion, and deduplication, every one of the 120 returned no-evidence CN-MC runs in each dense synthetic topology has at least one reversed interval; all 10 BN-based runs do too. A broader raw-grid scan found reversed non-evidence intervals in 6,211 of 6,227 status-ok CN-MC records, but those larger totals include duplicated and excluded sets and should not be presented as paper-population counts.

The aggregation only checks the two inequalities for containment; it never first establishes lower <= upper. Thus an empty/reversed interval can be labeled inner. Missing atom outputs are also skipped while the run can remain counted as solved, which matters for compound-node coverage.

Locations: experiments/run_algorithm.py, lines 173–209 and the result-conversion path; make_class_artifacts.py, lines 194–265; main.tex, lines 569 and 4797, and all CN-MC table entries.

**Required repair:** validate output completeness and interval ordering, diagnose the wrapper/backend behavior, rerun CN-MC, and regenerate every affected table and claim. Until then, invalid outputs must be failures, not scored predictions. This finding establishes a baseline integration/validation problem; it does not establish that Monte-Carlo credal inference is intrinsically poor.

**W2 — Mathematical exactness, numerical certificates, and heuristic checks are conflated. Severity: major. Confidence: high.**

There are several distinct gaps:

- A certified endpoint can have primal–dual gap up to 1e-4. Even a zero-gap “optimal” status is subject to floating-point feasibility and solver tolerances. Returning an incumbent at that status is not by itself a rigorous outer certificate for the exact nonlinear program.
- The paper's own forensics report original reference errors up to 5.2e-4, larger than the stated certification threshold, and four conditional endpoints remain unchecked. At main.tex:4536, agreement with a best feasible point is used to conclude that “no feasible point goes beyond” the method's value. A feasible incumbent proves attainability, not global exclusion. Only an appropriate valid dual bound can establish the latter.
- The compound-row oracle can give a small inner approximation, and numerical SVD/qhull pruning is explicitly not proved to retain every necessary vertex. The statement that equality holds “up to that tolerance” has no general posterior-error justification. For example, let P(A)=1/2, P(E|A) range over [0,delta], and P(E|not A)=delta. The exact posterior interval for P(A|E) is [0,1/2]. Replacing the first interval by {0}, an arbitrarily small row-set error delta, changes it to [0,0].
- Compound product-Markov testing uses three fixed-seed Dirichlet samples and an absolute residual tolerance. A nonzero polynomial's exact zero set has measure zero; its tolerance neighborhood need not. This is an empirical diagnostic, not a sound positive certificate of the theorem's hypothesis.
- The separate CJT+CVE-cut experiments use a fixed 1e-6 outward padding. No uniform posterior-error bound justifies the code comment that this “never cuts off the optimum.” The generated macros report 78,299 cut-binding endpoints, 45% of certified cut endpoints. This is a missing guarantee, not a demonstrated instance of an incorrect cut.

The main accuracy reference is uncut CJT, so the main accuracy table is not directly circular. The concern about cut dependence applies to the separate cut-assisted certification results.

Locations: main.tex:541, 1539–1560, 2864–2876, 3091–3118, 3387–3413, 3601–3603, 4449–4453, 4505, 4536; outputs_v2/numbers.tex; experiments/run_algorithm.py:331–369; lcn/inference/marginal/cn/cjt.py:1130–1133.

**Required repair:** distinguish exact-arithmetic theorems, numerical solver certificates at specified tolerances, and heuristic diagnostics in both prose and result metadata. Repair the forensic inference, retain unresolved cases as unresolved, and show a cut-dependence sensitivity analysis. Either provide validated outward computations or describe the implementation as numerically validated rather than unconditionally certified.

**W3 — The relaxed CJT conditional outer-bound clause is false for impossible evidence. Severity: major but localized. Confidence: high; explicit counterexample.**

The last sentence of Theorem 1 and its appendix restatement claims that H4 and the first half of H3 suffice for outer bounds. The paper defines the answer as [0,1] when no true LCN distribution gives the evidence positive probability. A relaxation can introduce positive-evidence distributions while fixing the conditional to a proper subinterval, so the inclusion argument does not establish this special case.

Consider four atoms U,A,B,Q with sentences

- P(Q)=1/2;
- P(A|U)=1/2 and P(B|U)=1/2;
- P(A iff B|U)=1, with the multi-atom consequent flagged tau=False.

The structure is U -> A, U -> B, and isolated Q. The LMC entails A independent of B given U, and Q independent of {U,A,B}. If P(U)>0, A and B must be independent fair coins conditional on U, so their equality probability is 1/2, contradicting the last sentence. Thus P(U)=0 in every true distribution. The LCN remains consistent: take U=0 and independent fair A,B,Q.

Use one cluster containing all four atoms and impose only Q independent of {U,A,B}. H1, H2, H4, and the first half of H3 hold. The relaxed program permits U=1, A=B fair, and independent fair Q. Every relaxed positive-U point has P(Q|U)=1/2, so its answer is [1/2,1/2], which does not enclose the stipulated true answer [0,1]. The witnesses were checked by exact-rational enumeration.

Locations: main.tex:399–416, 2447–2463, and the projection-only outer-bound discussion. The compilation inclusion proposition already contains the needed positive-upper-evidence qualification.

**Required repair:** require upper P_LCN(e)>0 for the conditional relaxation/outer-bound statement and propagate that qualification to the corresponding corollaries and guarantee labels. Alternatively, distinguish impossible conditioning from a numerical interval. Full H1–H4 exactness, including its infeasibility conclusion, is unaffected.

**W4 — Headline claims exceed the formal assumptions and size result. Severity: major. Confidence: high.**

The abstract promises compilation-based outer bounds without stating factorization. The introduction and conclusion repeatedly say that compilation is exact on family-realizable LCNs, although Proposition 2 also requires local feasibility, factorization, product-Markov, and exact local sets. Outside that regime the result need not merely become conservative. CDVE remains an inner approximation and loopy IVBP lacks an exactness guarantee even when compilation itself is exact.

Likewise, the introduction calls w graph treewidth, whereas the theorem uses the width of the constructed tree. The appendix explicitly says the reverse-topological ordering's width is not bounded by graph treewidth in general. Sentence hosting, assertion widening, compound nodes, and evidence augmentation can all increase the constructed width. A formulation-size bound is also not a global-solver runtime bound.

Locations: main.tex:125–131, 161–181, 424–437, 487–521, 537, 568–572, 594–604, 1371–1384.

**Required repair:** use “exact under the stated sufficient conditions” and “outer when the LCN factorizes,” identify an accessible sufficient subclass, and distinguish compilation correctness from inference-algorithm correctness. State O(n 2^(w+1)) variables for the width of the constructed junction tree, separately from solving time.

**W5 — Several supporting proof and complexity statements need local repairs. Severity: moderate. Confidence: high for the gaps; no demonstrated failure of the central results.**

- The IVBP proof says an update is linear and homogeneous in each CPT row. With fixed parent weights, w0*theta0 + w1*theta1 is affine in theta0, not linear. The projective-hull lemma can be extended to separately affine maps on convex domains, or the entire CPT can be one argument. Scaling/zero-mass statements should concern incoming messages, not individual normalized rows.
- The “at most n assertions” count does not account explicitly for residual LMC assertions retained alongside ordered rows. H3 alone places no cardinality bound on an arbitrary imposed set. For the described construction, n ordered atomwise assertions plus at most |Lambda| <= n residual assertions gives a safe 2n bound and preserves O(n 2^w).
- The redundant inequalities r>=1 and y<=r cannot make an unbounded Charnes–Cooper region bounded. When feasible evidence probability approaches zero, r=1/P(e) can still diverge. They may help solver propagation; an upper bound on r needs a proved positive lower evidence bound.

Locations: main.tex:424–435, 1473–1491, 1634–1642, 1785–1793, 4129–4198.

Other local cleanup: give an analytic argument for any nonpolytope claim rather than inferring it from an oracle continuing to find facets; explain the row-coupling loss in the counterexample around line 3210 instead of saying an attached marginal sentence is ignored; align IVBP precision descriptions and define the minimization Dinkelbach residual explicitly.

**Required repair:** patch these arguments and audit the dependent statements. They do not currently warrant claiming that full CJT exactness, compilation sufficiency, or the CVE FPTAS is false.

**W6 — Missing references affect the population itself, and conditional accuracy uses a highly selected subset. Severity: major. Confidence: high.**

The manuscript acknowledges that only certified endpoints are scored. A stronger issue appears in make_class_artifacts.py:203–221: class metadata is created only when the uncut CJT reference has ok/timeout status and a marginal dictionary. Class keys and subsequent denominators derive from that metadata. Thus some cases with no usable reference disappear from solved-rate/certification populations, not merely from MAE.

Before class deduplication, this omits 30/355 consistent Healthcare, 35/401 Emergency, and 1/87 Operations reference cases under evidence. Those are raw consistent-reference counts, not final independent-instance counts. These cases should remain in a manifest-defined evaluation population.

Even among retained cases, only 5% of realistic upper endpoints at three evidence atoms are certified. “Same instances at every level” does not mean the same scored endpoints, and methods that fail on difficult cases are scored on their own successful subset. The headline “Under evidence ARIEL fails, compilation does not” and “compiled methods do not degrade” are therefore too strong.

Locations: main.tex:541, 571–576, 4453, 4783–4799; make_class_artifacts.py:194–265; outputs_v2/numbers_class.tex.

**Required repair:** define all populations from the benchmark manifest and consistency policy independently of the reference outcome. Report missing-reference, missing-output, failure, and scored-endpoint counts separately. Add comparisons on common method/query support and a fixed-support evidence sensitivity analysis, plus bracket-based error ranges where reliable reference brackets exist. Treat low-coverage conditional conclusions as conditional on the evaluated subset.

**W7 — The stated bootstrap confidence intervals do not match the implementation. Severity: moderate to major. Confidence: high.**

The paper says it bootstraps instances because atoms within an instance are correlated. In pooled evidence tables, each key includes the evidence assignment, and cell_stats passes separate lists per such key into _boot. Evidence assignments from one base LCN are therefore resampled as independent groups. Renamed/generated equivalents and nested non-realizable variants require an explicit choice of sampling unit as well.

Moreover, _boot computes percentile endpoints but returns their half-width around the original mean; rendering mean +/- half-width does not reproduce the percentile interval when it is asymmetric. The evidence Wilcoxon implementation separately averages evidence assignments per instance; that better handling does not repair the bootstrap.

Locations: main.tex:4453, 4783, 4805–4819; make_class_artifacts.py:280–315 and the table rendering; experiments/analyze_results.py, instance-key definition.

**Required repair:** bootstrap base instances with all their evidence/query observations together, preserve dependence for paired comparisons, and render the actual lower/upper percentile limits. State whether the estimand is an endpoint-weighted or instance-weighted MAE. Document treatment of shared generator seeds and multiple comparisons.

**W8 — The bundled artifact does not support the full reported width sweep. Severity: major reproducibility gap. Confidence: high for the checked local/archive contents.**

The paper and numbers_tw.tex describe k=1,...,10 and 200 instances, including offline k=7 compilation results. The documented frozen archive and local results contain the original k=1,...,6 set but not the expected ktree_sweep_k78_fr_ar and ktree_sweep_k910_fr_ar result sets. The reproduction README lists two generators but omits make_tw_sweep_artifacts.py and still says the two older macro files account for every numerical claim.

This does not establish that the extended runs were never performed. It establishes that a reviewer cannot reproduce the extended results from the supplied package.

Locations: main.tex:4747–4777; outputs_v2/numbers_tw.tex; make_tw_sweep_artifacts.py; data/README.md and the archive manifest.

**Required repair:** supply a complete versioned snapshot with the extended runs and offline-compilation records, or limit the claims to archived evidence. Document all generators and verify a clean rebuild of the reported artifacts.

**W9 — Cost attribution and compilation-limit interpretation need stronger evidence. Severity: moderate. Confidence: high.**

The jump from 109 to 232 to 467 solved instances does not establish that “about half” of the joint program's cost comes from redundant LMC rows and “the rest” from its variables. Solved counts under a deadline do not decompose runtime.

The width sweep also conflates increasing indegree, family-table size, and treewidth. The manuscript acknowledges the first relationship, but conclusions about compilation limits remain implementation-specific. The compiler solves generic family LPs even for dense binary realizable benchmarks whose row intervals are directly supplied by sentences. A direct-extraction fast path could change the reported compilation bottleneck substantially.

Locations: main.tex:566, 4516, 4747–4764; lcn/inference/marginal/cn/credal_network.py:122–148 and 395–435; local_credal_sets.py:347–405.

**Required repair:** replace the fractional cost attribution with the actual solved-count observation or provide paired build/solve timings. Report end-to-end and inference-only costs, and benchmark direct interval extraction on the appropriate subclass before treating generic-compilation timeouts as intrinsic limits of compiled inference. The current inclusion of compilation time is appropriate; this is not evidence of unequal budgets.

**W10 — Application grounding and benchmark exclusions limit generality. Severity: moderate to major. Confidence: high.**

The emergency, healthcare, and operations models are generated application-inspired chain graphs. Some wildfire models are renamed alarm-cascade models, which the paper commendably deduplicates. The main text can nevertheless suggest independently grounded domain models or empirical data. The strongest exactness experiments also lie in a subclass close to conventional separately specified credal networks; the compound/non-realizable cases are where the LCN-specific value should be clearest.

There is also a performance-related exclusion to disclose. The archive contains the Supreme Court set, but the artifact loaders exclude it; make_class_artifacts.py:65–69 says this is because compiled methods fail on 21 of 24 instances with k<=5 during compound-node vertex enumeration. This comment establishes a stated exclusion rationale, not a new independently recomputed failure rate. Omitting that difficult family limits broad compilation-scalability conclusions. The main text describes some older judicial instances as unreported without explaining this rationale.

Locations: main.tex:532, 4458, 4475–4494 and class results; make_class_artifacts.py:65–69; make_artifacts.py:42–45; data/README.md.

**Required repair:** call these application-inspired synthetic models and distinguish them from BN-derived benchmarks. Explain generation and exclusions; retain the difficult compound family in a failure/stress analysis or explicitly restrict the claimed scope. Either add a grounded case study or narrow the application claim; real data are not an automatic requirement for this theory/algorithms paper. Emphasize validated non-realizable and compound cases that need CJT's additional expressiveness.

**W11 — Novelty attribution and the main-paper explanation of CJT need sharpening. Severity: moderate. Confidence: medium-high.**

The paper cites junction-tree methods, prior LCN factorization, credal elimination/FPTAS, 2U, and ApproxLP, and Section 4.3 correctly calls its methods adaptations. However, the broad “first” claims are not adequately delimited by the brief related-work discussion. A reader cannot readily separate new CJT and compilation results from established inference machinery and implementation adaptations.

The main CJT explanation is also dense: a large constraint display and semantic H3 replace a short operational account, while the full pseudocode and worked cluster visualization are far into the appendix.

Locations: main.tex:130–131, 167–170, 327–437, 497–523, 587, 1302–1340.

**Required repair:** provide a compact contribution-to-prior-work comparison, qualify or remove broad priority claims, and put an 8–12-line CJT pipeline or annotated running example in the main paper. Explain which finite sufficient checks discharge H3 rather than suggesting its unrestricted semantic implication is directly decided. This is a positioning concern, not a demonstrated prior-art collision.

**W12 — Presentation and reproducibility polish remain necessary. Severity: minor. Confidence: high.**

Define the sentence functional g_s at first main-text use; fix “messge-passing” and “as well as hybrid method”; make the algorithm-cost table distinguish time, space, per-query, and per-sweep quantities; avoid treating rounded 0.000 errors as mathematical equality; enlarge coverage labels and clarify solved-rate denominators; and replace the generic software statement with an anonymized reproducibility entry point.

Reconcile the application's “up to 64 atoms” description with class-instances.tex, which gives maxima of 100, 72, and 96 for Emergency, Healthcare, and Operations.

The existing PDF has 78 pages total and the main conclusion on page 9, but it is older than the source. No official ICML 2027 page-limit determination was made. Rebuild the final source and check the actual submission instructions before concluding anything about compliance.

**Proof-audit disposition.** Subject to the localized corrections above, no substantive defect was found in the supplied arguments for zero-safe reconstruction, assertion reduction, ordered-tree factorization, CJT exactness under all H1–H4, family-realizability characterization, compilation inclusion/sufficiency under their full hypotheses, or CVE covering/FPTAS. IVBP needs an affinity correction in its proof. These findings support the mathematical contribution; they do not validate the floating-point implementations or every reported experimental endpoint.

**Most important questions for a revision**

1. What do the baseline rankings and solved rates become after invalid or incomplete CN-MC outputs and missing-reference cases are handled correctly?
2. Which results are independently supported numerical brackets, which rely on binding CVE cuts, and which remain unresolved?
3. Do the conditional-query conclusions persist on common scored endpoints with base-instance uncertainty estimates?
4. Can every current figure and numerical claim be regenerated from one supplied artifact snapshot?

The corresponding repair sequence and acceptance criteria are in FIXES_GPT.md.
