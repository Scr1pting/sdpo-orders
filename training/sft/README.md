# SFT on reference IDocs (reference for the behaviour tests, report Section 5)

Supervised fine-tuning of Qwen3-4B on the reference IDocs of the XML training orders, as an off-policy comparison
for `drift-eval/` (`drift-eval/PLAN.md`, amendment 1). Not a third method for the task: it trains on the reference
outputs, which SDPO and GRPO never see.

- `make_sft_data.py`: SFT rows (system, prompt, reference IDoc) from the XML runs' data rows.
- `orders_sft_dataset.py`: verl dataset class. Builds `[system, user]` with the generation prompt and
  `enable_thinking=False`, exactly as the RL runs; loss only on the IDoc and `<|im_end|>`. verl's own SFT datasets
  drop the system prompt (`SFTDataset`) or Qwen3's empty `<think></think>` block (`MultiTurnSFTDataset`).
- `check_format.py`: checks the above on all rows, with the loss targets taken as the trainer takes them
  (`input_ids[:, 1:]` weighted by `loss_mask[:, 1:]`). Result: 0 of 4,000 prompts differ from the RL parquet;
  targets = reference + `<|im_end|>` in all rows; max 4,860 tokens.
- `run_sft.sh`, `sft.sbatch`: Qwen3-4B, 1,280 orders, batch 16, 80 steps, lr 1e-5 cosine, 10% warm-up, FSDP1 with
  CPU offload (FSDP2 + offload fails in this verl version), saves a Hugging Face model.
- `qwen_vl_utils.py`: stub for a vision import that verl's SFT trainer needs at import time; kept out of the
  SDPO environment on purpose.
- `submit_eval.sh`: queues the behaviour tests and the sealed test for the three runs.
- `correct.py`: share of correct sealed-test outputs (the report's main metric) → `drift-eval/results/sft2_sealed/correct.json`.
- `rescore_cut.py`: diagnostic for the first runs (below) → `drift-eval/results/sft_sealed_cut.json`.

Reproduce (from the repository root, after step 1 of the repository README):

```
V=data_final/xml_example_pce_spec_rules
python training/sft/make_sft_data.py $V/train.json training/sft/data
python training/sft/make_sft_data.py $V/test.json training/sft/data val.parquet   # 50 validation orders
python training/sft/check_format.py
for s in 1 2 3; do SEED=$([ $s = 1 ] && echo 42 || echo $((s-1))) sbatch training/sft/sft.sbatch sft2-xml-s$s; done
PREFIX=sft2 bash training/sft/submit_eval.sh <the three training job ids>
```

Seeds 42, 1, 2 (`sft2-xml-s1..s3`). The first runs (`sft-xml-s1..s3`, kept as a record in `drift-eval/RESULTS.md`)
were trained without the stop token: the first dataset class set the loss mask one token early (`[P - 1, n - 1)`
instead of `[P, n)`), assuming the mask is indexed by the predicting position. The trainer indexes it by the target
token, so `<|im_end|>` was never a target. These models write the IDoc and then repeat `</ORDERS05>` until the token
limit (sealed test: 0% pass rate). The earlier `check_format.py` tested the same wrong assumption and passed. See
`drift-eval/PLAN.md`, deviation from amendment 1.
