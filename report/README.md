# Report

`main.tex` is the write-up; `sdpo-orders-report.pdf` is the compiled report. Every number in the tables and every prompt in the appendix is generated from result
files and the code, never typed by hand (`generated/`, written by `scripts/make_report_assets.py` and, for Section 5,
`drift-eval/report_assets.py`).

1. Where the result files are (see the repository README for the layout under `$WORK`):
   `python scripts/make_report_assets.py --out report/generated`
   (test numbers from the sealed test set by default; `--test-set dev` for the earlier development set)
   Section 5 (behaviour outside the task), from the summaries in `drift-eval/results/`:
   `python drift-eval/report_assets.py --out report/generated`
2. `cd report && latexmk -pdf -outdir=build main.tex`

The result files are not part of the repository, except the summaries in `drift-eval/results/`; `generated/` holds the
version the report was built from.
