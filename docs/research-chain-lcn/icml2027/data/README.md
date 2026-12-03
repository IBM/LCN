# Frozen experiment records (ICML 2027 revision)

`results_2026-12-02.tar.xz` (39 MB, SHA-256 `6e5f3a9428d98b5cd20338de30beb2cf721fcc5533718a336b9b3b892d8d8e1a`) holds every run record of the
revision grid (113,010 records in `results/`: 51,726 of Phase 1 + 2, frozen 2026-12-01 at tag
`icml2027-grid-2026-12-01`, and 61,284 of Phase 3, run 2026-12-02 with commit 7a8f291; its
`README.md` gives provenance and known limitations) and the 39 forensics re-solves
(`results_forensics/`). It replaces `results_2026-12-01.tar.xz` (Phase 1 + 2 only, in the git
history), whose records it contains unchanged.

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
