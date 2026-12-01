# Frozen experiment records (ICML 2027 revision)

`results_2026-12-01.tar.xz` (17 MB, SHA-256 `10a1ebf5a8c58d65007707a9e4b57c5f9b78a02ce57f9ecf18e8cfa71dbfc1dc`) holds every run record of the
revision grid (51,726 records in `results/`, with its `README.md` on provenance and known
limitations) and the 39 forensics re-solves (`results_forensics/`). It was produced by the code
at tag `icml2027-grid-2026-12-01`.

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
