# Training on checker feedback without labels: SDPO on purchase orders

Code for the report *Training on Checker Feedback without Labels: A Small SDPO Experiment on Purchase Orders*
([PDF](report/sdpo-orders-report.pdf), LaTeX source in `report/`). A model (Qwen3-4B) turns German purchase-order text into an SAP ORDERS05 IDoc, either as XML directly or
as JSON from which the IDoc is rendered. It is trained with Self-Distillation Policy Optimization (SDPO) on the
messages of a rule-based checker, never on reference outputs, and compared with GRPO on the checker's pass/fail score.

All orders are synthetic: the generator draws an order record, writes it as order text in one of 8 layouts (with
PDF-extraction noise) and renders the reference IDoc, which is used only for evaluation.

## Contents

| Path | What |
|---|---|
| `orders/` | Order generator (`record.py`, `layouts.py`), reference IDoc (`idoc.py`), prompts (`prompt.py`), checker and its feedback versions (`checker.py`, `assignment.py`, `jsonfeedback.py`), JSON control (`jsoncontrol.py`), field comparison with the reference (`fields.py`) |
| `reward.py` | verl custom reward functions: score = 1 iff all checks pass, feedback text for SDPO's teacher |
| `NOTES.md` | Reference IDoc design and the checker's rules |
| `scripts/make_data.py` | Training and validation data for every prompt variant |
| `scripts/make_fresh.py` | Test sets: the development set and the sealed test set |
| `scripts/eval_vllm.py`, `scripts/*.sbatch` | Sampling and scoring with vLLM; Slurm job scripts |
| `scripts/teacher_tokens.py`, `teacher_check.py`, `teacher_check_v7.py`, `hack_tokens.py` | Teacher tests behind the report's problems-and-fixes table and its appendix |
| `scripts/check_assignment.py` | Gate for the field-assignment checks: no false rejections on reference IDocs |
| `scripts/demo_checker.py` | Small demo: one order, its checker messages |
| `scripts/make_report_assets.py` | Writes every table, number and prompt in the report from the result files (Section 5: `drift-eval/report_assets.py`) |
| `training/` | Training launcher for SDPO's verl trainer; `training/sft/`: SFT reference for Section 5 |
| `drift-eval/` | Behaviour outside the task (report, Section 5): plan, pipeline, results summaries |
| `tests/` | Unit tests (`python -m pytest tests`) |

## Setup

- SDPO: https://github.com/lasgroup/SDPO at commit `7c457fc`, with its own environment (`.venv`). The only change
  made there: the paths in `verl/trainer/config/user.yaml` (`vars.dir`, `vars.log_dir`, `vars.ckpt_dir`,
  `custom_reward_function.path`) point to local directories.
- Paths: all scripts read `WORK` (default `/scratch/$USER`) and expect
  `$WORK/SDPO` (the SDPO checkout), `$WORK/orders-demo` (this repository; or set `ORDERS_DIR`),
  `$WORK/sdpo-logs` and `$WORK/sdpo-ckpt`. `HF_HOME` defaults to `$WORK/.hf`. If you clone this repository under
  another name, set `ORDERS_DIR` to it.
- Hardware: training needs one 80 GB GPU (Qwen3-4B with CPU offload peaks at ~78 GB). Evaluation runs on one GPU.
  The job scripts are written for Slurm; add partition or node options for your cluster.

## Reproducing the final runs

1. **Data** (deterministic: the same code regenerates the training, validation and test files used in the report,
   checked row for row)

   ```
   python scripts/make_data.py --n-train 4000 --out data_final --variants xml_example_pce_spec_rules json_schema_rules
   (cd $WORK/SDPO && for v in xml_example_pce_spec_rules json_schema_rules; do
      python data/preprocess.py --data_source $ORDERS_DIR/data_final/$v; done)
   python scripts/make_fresh.py --n 200 --prefix sealed_test_2026-12-02 --split test_sealed --out data_sealed
   ```

   `train`: 4,000 orders from 6 layouts. `test`: 50 orders from the 2 held-out layouts, used as validation during
   training. `data_sealed`: the 200 test orders. `make_fresh.py` with its defaults writes the earlier 100-order
   development set (`data_fresh`).

2. **Training** (80 steps, 16 orders × 8 samples per step, validation and checkpoint every 10 steps). Common settings:

   ```
   export MODEL=Qwen/Qwen3-4B STEPS=80 TEST_FREQ=10 SAVE_FREQ=10 TRAIN_BS=16 N=8 LR=1e-6 WARMUP=0 \
          OFFLOAD=True SAVE_CONTENTS="[model,extra]" DATA_ROOT=data_final
   ```

   | Run | Settings | Suffix (seed unset / `SEED=1` / `SEED=2`) |
   |---|---|---|
   | SDPO, XML | `VARIANT=xml_example_pce_spec_rules REWARD_NAME=compute_score_v9p MINI_BS=1 ALPHA=1.0 TOPK=20 EMA=0.05` | `C4b-v9p-ema05`, `-s1`, `-s2` |
   | SDPO, JSON | `VARIANT=json_schema_rules REWARD_NAME=compute_score_json_errors_only MINI_BS=1 ALPHA=1.0 TOPK=20 EMA=0.05` | `C4b-jsonr-ema05`, `-s1`, `-s2` |
   | GRPO, XML | `ALGO=grpo VARIANT=xml_example_pce_spec_rules REWARD_NAME=compute_score_v9p MINI_BS=4 EXTRA_ARGS="actor_rollout_ref.model.use_fused_kernels=True actor_rollout_ref.actor.self_distillation.full_logit_distillation=False"` | `grpo-xml`, `-s1`, `-s2` |
   | GRPO, JSON | as GRPO, XML with `VARIANT=json_schema_rules REWARD_NAME=compute_score_json_errors_only` | `grpo-json`, `-s1`, `-s2` |

   e.g. `VARIANT=... sbatch --time=14:00:00 training/orders.sbatch C4b-v9p-ema05` (one run took 4–11 hours on an A100). The report's "seed 1" is the run
   with `SEED` unset (SDPO's defaults), "seed 2" and "seed 3" are `SEED=1` and `SEED=2`. The two GRPO options only
   save memory and do not change the objective. Logs go to `$WORK/sdpo-logs/orders-<suffix>/` (validation outputs in
   `val-gens/`, training samples in `rollouts/`), checkpoints to `$WORK/sdpo-ckpt/`.

   The earlier runs in the report's appendix (feedback versions v1–v9) used the other reward functions in
   `reward.py` (`compute_score`, `compute_score_v3` … `compute_score_v9`, `compute_score_json`); only the final 12
   runs are documented here.

3. **Test evaluation** (step 80, 4 samples per order, temperature 0.6): merge each step-80 checkpoint into a Hugging
   Face model (`scripts/eval_checkpoint.sbatch` does this), then

   ```
   sbatch scripts/eval_sealed.sbatch <name> <merged model dir> <variant>
   sbatch scripts/eval_sealed.sbatch fresh_base_rules Qwen/Qwen3-4B xml_example_pce_spec_rules   # untrained
   ```

   with the output names that `ROWS` in `scripts/make_report_assets.py` lists (e.g. `C4b-v9p-ema05_s80`,
   `grpo-json-s1_s80`).

4. **Behaviour outside the task** (report, Section 5): `drift-eval/README.md`; the SFT reference: `training/sft/README.md`.

5. **Report**: `python scripts/make_report_assets.py` and `python drift-eval/report_assets.py --out report/generated`,
   then `cd report && latexmk -pdf -outdir=build main.tex`.

## Result files the report reads

`make_report_assets.py` reads these under `$WORK`. The directory names are those of the original runs, which used
separate copies of this code (`orders-demo-<name>`) per experiment; they are not part of this repository.

| Report | Files | Produced by |
|---|---|---|
| Main results, all runs, failures per seed | `orders-demo-sealed-a100/outputs/<name>/generations.jsonl`, `orders-demo-sealed-a100/data_sealed/` | `eval_sealed.sbatch` (one A100 80 GB, bf16) |
| Validation curves (both figures), shortcut counts | `sdpo-logs/orders-<suffix>/val-gens/`, `rollouts/` | training |
| Settings table | `sdpo-logs/orders-89630.out` (SDPO-XML), `orders-89677.out` (GRPO-XML) | training logs (Slurm job numbers) |
| Problems-and-fixes table and its appendix: copying quoted values | `orders-demo/outputs/teacher_tokens_v3/` | `teacher_tokens.py` (Qwen3-1.7B, conditions T, T3) |
| Model too small | `orders-demo/outputs/teacher_check/`, `teacher_q4b/` | `teacher_check.py` (1.7B; 4B with `--hints`) |
| Teacher undoes learning (`&`) | `orders-demo-v7/outputs/tt_ampkept_v8/`, `orders-demo-v9/outputs/tt_ampkept_v9/` | `teacher_tokens.py --types amp_kept` (condition T8) |
| Field assignment | `orders-demo-v7/outputs/teacher_check_v8/` | `teacher_check_v7.py --style v8 --steps 41 50` |
| Reward hacking token test | `orders-demo/outputs/hack_tokens/result.json` | `hack_tokens.py --val-gens sdpo-logs/orders-grpo-xml/val-gens/80.jsonl` |
| Feedback examples | `orders-demo/outputs/base_q4b_n16/`, `orders-demo/data_v3/xml_example_pce_spec/test.json` | `eval.sbatch` on the untrained model |

## Test protocol

The 50 validation orders and a first set of 100 test orders (now called the development set) were used during
development: their errors led to later feedback wordings and to the field-assignment and party checks. The report's
test numbers come from 200 further orders (`--prefix sealed_test_2026-12-02`), drawn after the last change to the
checker, checked to repeat none of the earlier orders, and evaluated once with an analysis fixed in advance. The 24
evaluations were started on V100 and A100 GPUs in parallel, with the rule that the set finishing first is used; the
A100 set finished first and the V100 run was stopped without its outputs being read. The held-out layouts were seen
during development, so the test measures generalization to new orders, not to new layouts.
