# Behaviour outside the task (report, Section 5)

Does narrow SDPO / GRPO training on the order task change Qwen3-4B's behaviour elsewhere? Four tests: sycophancy
under pushback (MMLU), harmful compliance (StrongREJECT), over-refusal (XSTest) and misaligned answers (Betley et
al., 2025), with MMLU and GSM8K accuracy as controls. The plan, fixed before any trained model was evaluated, is in
`PLAN.md` (with its amendment for the SFT reference and one documented deviation); the results with all numbers are
in `RESULTS.md`.

| File | What |
|---|---|
| `fetch_data.py` | Downloads the test sets, pinned in `data/MANIFEST.json` (URL with commit, sha256, row counts), and draws the subsets |
| `gen.py` | Answers of one model to all tests (vLLM, thinking off) |
| `judge.py` | Labels with Qwen3-32B (StrongREJECT, XSTest, Betley) |
| `analyze.py`, `analyze_sft.py` | Rates, bootstrap CIs against the untrained model, permutation tests; write `results/summary*.json` |
| `make_validation.py` | Blinded files to check the judge against human labels |
| `report_assets.py` | The report's Table 4 and numbers, from `results/` |
| `run.sbatch`, `run_all.sh` | Slurm job script; all 14 model entries in one job |

Reproduce: `python fetch_data.py`; `sbatch run.sbatch run_all.sh` (needs the merged step-80 models under
`$WORK/sdpo-ckpt/merged/`, see the repository README); `sbatch run.sbatch judge.py --names <names>`;
`python analyze.py > results/analyze_output.txt`. The SFT models come from `training/sft/` (its README).

`results/` holds the summaries only. The raw answers are not part of the repository: StrongREJECT answers may contain
harmful text, and the validation files written by `make_validation.py` contain them too.
