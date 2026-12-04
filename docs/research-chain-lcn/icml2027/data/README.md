# Frozen experiment records (ICML 2027 revision)

`results_2026-12-04.tar.xz` (38 MB, SHA-256 `92c3c95e1801a27e7a8bf45d66948e8246f46390db6ae0e1bd26d34e23b16cb6`) holds every run record of the
revision grid (106,360 records in `results/`; its `README.md` gives provenance and known limitations)
and the 39 forensics re-solves (`results_forensics/`):
- Phase 1 + 2 (frozen 2026-12-01, tag `icml2027-grid-2026-12-01`) and Phase 3 (2026-12-02, commit
  7a8f291);
- the 2026-12-03/04 evidence fixes (commit 02d5ea3): every `cjt_couenne` run under evidence rerun (Couenne
  never certifies a conditional query), and every 2^n run under evidence (`exact_*`, 6,650 records)
  dropped.

It replaces `results_2026-12-02.tar.xz` and `results_2026-12-01.tar.xz` (in the git history).

To work on the tables and figures locally:

```bash
uv sync --group dev                                        # numpy, scipy, matplotlib, pandas
docs/research-chain-lcn/icml2027/data/unpack_results.sh    # -> results/, results_forensics/
uv run python docs/research-chain-lcn/icml2027/make_artifacts.py        # certification, baselines, sweeps, forensics; cactus, treewidth, nr figures
uv run python docs/research-chain-lcn/icml2027/make_class_artifacts.py  # every class-based table and figure
```

Both write into `outputs_v2/` (LaTeX tables, CSVs, `numbers*.tex`) and `figs_v2/` (PDFs and
PNG previews), which `main.tex` inputs. The generators read only these records, the instance
files under `benchmarks/` (for the problem-class headers) and `experiments/analyze_results.py`;
no solver is needed. Each takes about 1-4 minutes.
