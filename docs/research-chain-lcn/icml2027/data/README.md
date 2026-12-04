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

The Supreme Court instances (`cg_court`) are in the archive but excluded from the paper:
`make_artifacts.load()` drops them (`EXCLUDED_SETS`), and both scripts load through it.

To work on the tables and figures locally:

```bash
uv sync --group dev                                        # numpy, scipy, matplotlib, pandas
docs/research-chain-lcn/icml2027/data/unpack_results.sh    # -> results/, results_forensics/
uv run python docs/research-chain-lcn/icml2027/make_artifacts.py        # numbers.tex (\num...), validation and forensics CSVs
uv run python docs/research-chain-lcn/icml2027/make_class_artifacts.py  # every table and figure, numbers_class.tex (\cls...)
```

- `make_artifacts.py` writes `outputs_v2/numbers.tex` (the `\num…` macros: guarantee violations,
  forensics classes, Couenne cross-check, 2^n agreement) and `outputs_v2/csv/`
  (`rows_<block>_<ev>.csv`, `violations_realizable.csv`, `violations_forensics.csv`,
  `engine_disagreements.csv`). The violation and disagreement CSVs are the input of
  `experiments/forensics_local.py`.
- `make_class_artifacts.py` writes every class table (`outputs_v2/class-*.tex`), every figure
  (`figs_v2/*.pdf`, PNG previews in `figs_v2/png/`) and `outputs_v2/numbers_class.tex` (the `\cls…`
  macros).

`main.tex` inputs both macro files; every result number in its text is one of these macros. The
generators read only these records, the instance files under `benchmarks/` (for the problem-class
headers) and `experiments/analyze_results.py`; no solver is needed. Each takes about 1-4 minutes,
and a rerun gives identical `.tex`/`.csv` outputs.
