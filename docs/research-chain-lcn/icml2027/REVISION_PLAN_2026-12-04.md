# Revision plan: bring the paper in line with the Phase 1–3 + evidence-fix results (2026-12-04)

Input: `data/results_2026-12-04.tar.xz` (106,360 records). An audit against `main.tex` found that every table and figure regenerates byte-identically, but much of the prose was stale. The hand-typed numbers in the experiments section and the appendix still had the Phase 1+2 values. Several captions predated Phase 3. 422 guarantee violations had never been re-solved, and a few result sets were described but not reported.

## Principles

1. **No number in the text is typed by hand.** Every number in Section 5 and in Appendix `sec-full-results` (and the experimental claims of the abstract, introduction and conclusion) comes from a macro written by `make_class_artifacts.py` (`outputs_v2/numbers_class.tex`, prefix `\cls`) or `make_artifacts.py` (`outputs_v2/numbers.tex`, prefix `\num`). The paper's statement that "no number is typed by hand" then becomes true. A future archive refresh then updates the text with the tables.
2. **Supreme Court (`cg_court`) is excluded everywhere.**
   - `make_artifacts.load()` drops its records, so every table, figure, CSV, count and macro excludes them.
   - The paper does not mention the set. The remark that used a three-voter court example is reworded.
   - The paragraph on the superseded older export no longer claims that the reported classes supersede its judicial models.
3. **Validate before claiming.** Every guarantee violation on the realizable classes, and every Couenne/SCIP disagreement without evidence, is re-solved at SCIP feastol 1e-9 with an exact-arithmetic check of the primal point. Re-solves are targeted (only the flagged atoms), run locally with `experiments/forensics_local.py`. The outcome is classified by a script, not by hand.
4. **The text follows the data, not the other way round.** Where a recomputed number changes a claim (e.g. evidence certification ranges, the Couenne cross-check), the sentence is rewritten to what the data supports.

## Steps

### A. Data
- A1. Forensics re-solves (`experiments/forensics_local.py`, 14 parallel, 1800 s each), 92 (instance, level) pairs in all.
  - (i) every (instance, level) pair of `violations_realizable.csv` (the 39 re-solved per instance on the cluster plus 53 never re-solved);
  - (ii) the Couenne-vs-SCIP disagreements > 1e-4 without evidence (new CSV `engine_disagreements.csv`).

  Records go to `results_forensics/…/cjt_scip_ft1e-09.atoms.<name>.jsonl`.
- A2. Rebuild the archive as `data/results_2026-12-04b.tar.xz`. `results/` is unchanged; `results_forensics/` gains the targeted re-solves. Update `unpack_results.sh` (SHA-256), `data/README.md`, and `results/README.md` inside the archive.

### B. Generators
- B1. `make_artifacts.load()`: exclude `cg_court` (`EXCLUDED_SETS`).
- B2. `make_artifacts.py`: forensics classification of every violation.
  - **Reference loose**: the tight re-solve agrees with the flagged method within 1e-4.
  - **In bracket**: the method lies in the tight re-solve's sound bracket.
  - **Unexplained**: anything else.
  - Also engine-disagreement CSV and classification, and macros for counts, maxima and categories.
- B3. `make_class_artifacts.py`: a `prose_numbers()` pass emitting the macros the text needs:
  - instance-class facts (R/D reference widths);
  - CJT structure (runs, trees, budget fallbacks, structural share under evidence, SCIP LP aborts);
  - certification ranges;
  - cactus counts;
  - treewidth sweeps;
  - nonconvex chain graphs;
  - random chain graphs;
  - inconsistent LCNs;
  - CVE-outer counts by factorization;
  - 2^n-vs-CJT agreement;
  - CVE-cut certificates resting on a binding cut;
  - parameter sweeps;
  - NR ablation;
  - aligned-evidence agreement;
  - the MAE ranges quoted in the findings.

  Each macro states its scope in a comment.
- B4. New appendix table `class-other.tex` for the classes the setup lists but no table reported:
  - random chain graphs;
  - LCN examples (Smokers, Factual);
  - compound examples;
  - the dense ε = 0.3 sets.

  Columns: instances, CJT fully certified, bounds certified, overall MAE of the main methods.

### C. Paper text (`main.tex`)
- C1. Captions:
  - engines (Couenne ran on every instance);
  - cactus (ordered rows on the application LCNs too);
  - `tab:var-r-ev`, `tab:var-nr-ev`, `tab:stats-ev` (every subclass has evidence runs).
- C2. Section 5, which uses macros throughout:
  - reference and metrics paragraph (structural share, validation);
  - certification paragraph;
  - compilation paragraph;
  - factorization paragraph (CVE outer, max miss);
  - evidence paragraph (certification ranges, cut, ARIEL ranges).
- C3. Appendix:
  - setup (aligned evidence reported as a self-consistency check);
  - the reference section (structure counts, Couenne cross-check rewritten from the forensics, LP aborts);
  - validation (forensics categories, 2^n agreement, cut-free certificates);
  - per-class findings (ranges);
  - evidence findings;
  - sweeps (times);
  - NR ablation;
  - the new `class-other` table;
  - the appendix intro: two scripts.
- C4. Remove every `cg_court` trace (remark at the fixed-evidence route; older-export sentence).
- C5. Abstract, introduction and conclusion: re-check each experimental claim against the macros; reword where the data changed.

### D. Docs
- `EXPERIMENTS.md` (forensics section);
- `data/README.md` (what each script writes; the archive);
- `CLAUDE.md` (the new `forensics_local.py`).

### E. Verification
- `latexmk` builds with no undefined macro or reference and no overfull table.
- A grep of Section 5 and the experimental appendix finds no remaining literal result numbers. Design parameters (1 h, 8 GB, ε, k, n ranges of the generator) may stay literal.
- No `cg_court`/court output remains in `outputs_v2/` or `figs_v2/`.
- Rerunning both scripts twice gives identical outputs.
- The main-text page count is unchanged or within the limit.

## Not in scope
- New cluster runs (the grid is complete: 1,536 of 1,536 planned groups).
- The 13 treewidth-sweep instances on which every compiled method failed environmentally (sweeps are reported for CJT only, which is unaffected); noted in `EXPERIMENTS.md`.
- `cg_court` (excluded by decision).

## Status (2026-12-04): done, not committed
- A1: 92 + 7 targeted re-solves at feastol 1e-9, plus 12 retries at 1e-8 for the endpoints where SCIP aborted. Of the 538 flags: 309 have a loose reference (always outer), 216 are in bracket (207 at the re-solve's best point), 3 are loose Couenne certificates, 0 are unexplained, and 10 flags on 4 evidence endpoints have no bound (reported as unchecked). The text states this outcome: no re-solve finds an unsound bound, and 4 endpoints remain unchecked.
- A2: `data/results_2026-12-04b.tar.xz` (106,360 + 150 records; SHA-256 in `unpack_results.sh`); the old archive was removed from the working tree (it is in git).
- B: `load_forensics` ranks the solves per endpoint, and the new classes `methodouter` and the bracket strength (`inc`, `incexact`, `dual`) are emitted as macros. `couenne_evidence()` replaces the hand-typed Couenne-under-evidence numbers.
- E: both generators are idempotent; `latexmk` has no undefined macros and no overfull boxes; the main body ends on page 9; there is no court output. The literals left in Section 5 and the appendix are design parameters, instance-set sizes and the anecdotes from discarded configurations (0.684, 0.217).
