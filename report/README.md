# Report

`main.tex` is the write-up; `sdpo-orders-report.pdf` is the compiled report. Every number in the tables and every prompt in the appendix is generated from result
files and the code, never typed by hand (`generated/`, written by `scripts/make_report_assets.py`).

1. Where the result files are (see the repository README for the layout under `$WORK`):
   `python scripts/make_report_assets.py --out report/generated`
   (test numbers from the sealed test set by default; `--test-set dev` for the earlier development set)
2. `cd report && latexmk -pdf -outdir=build main.tex`

The result files are not part of the repository; `generated/` holds the version the report was built from.
