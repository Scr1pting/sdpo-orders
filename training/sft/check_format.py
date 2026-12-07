"""Check that SFT sequences match the RL runs' prompts and that the loss covers only the IDoc."""
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
WORK = os.environ.get("WORK", f"/scratch/{os.environ.get('USER')}")
sys.path.insert(0, str(HERE))
from orders_sft_dataset import OrdersSFTDataset  # noqa: E402

RL = HERE.parent.parent / "data_final/xml_example_pce_spec_rules/train.parquet"   # the RL runs' parquet
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
print("eos:", repr(tok.eos_token), "pad:", repr(tok.pad_token))
rl = pd.read_parquet(RL)
print("RL parquet columns:", list(rl.columns))
cfg = OmegaConf.create({"max_length": 8192, "truncation": "error", "prompt_key": "prompt", "response_key": "response"})
ds = OrdersSFTDataset(str(HERE / "data/train.parquet"), tok, cfg)

# 1. prompt text vs the RL dataset's prompt messages, templated as the RL trainer does
bad = 0
for i in range(len(ds)):
    msgs = list(rl.iloc[i]["prompt"])
    msgs = [dict(m) for m in msgs]
    rl_str = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    bad += rl_str != ds.prompt_str(i)
print(f"prompt strings differing from the RL parquet's: {bad} of {len(ds)}")

# 2. one rollout's decoded input (special tokens stripped) vs ours
r = json.loads(open(sorted(glob.glob(f"{WORK}/sdpo-logs/orders-C4b-v9p-ema05/rollouts/*.jsonl"))[0]).readline())
ours = [tok.decode(tok(ds.prompt_str(i), add_special_tokens=False)["input_ids"], skip_special_tokens=True) for i in range(len(ds))]
print("rollout input found among our prompts (special tokens stripped):", r["input"] in ours)
print("prompt tail:", repr(ds.prompt_str(0)[-60:]))

# 3. loss targets exactly as fsdp_sft_trainer computes them: labels input_ids[:, 1:] weighted by loss_mask[:, 1:]
for i in range(len(ds)):
    x = ds[i]
    labels, m = x["input_ids"][1:], x["loss_mask"][1:]
    target = tok.decode(labels[m.bool()])
    if target != ds.responses[i] + tok.eos_token:
        print("loss targets differ from gold + eos in row", i, repr(target[:60]), repr(target[-30:]))
        sys.exit(1)
print(f"loss targets == gold + eos (trainer's slicing) in all {len(ds)} rows; last target:", repr(target[-30:]))
lens = [int(ds[i]["attention_mask"].sum()) for i in range(len(ds))]
print(f"sequence tokens: mean {sum(lens)/len(lens):.0f}, max {max(lens)}")
