"""Gold-IDoc SFT data from the XML runs' training rows (same 4,000 orders, same system prompt).
usage: python make_sft_data.py <src train.json or test.json> <out dir> [file name, default train.parquet]"""
import json
import sys
from pathlib import Path

import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
name = sys.argv[3] if len(sys.argv) > 3 else "train.parquet"
rows = [json.loads(line) for line in open(src)]
assert all(r["answer"] == r["gold_idoc"] for r in rows)
df = pd.DataFrame({"idx": [r["idx"] for r in rows], "system": [r["system"] for r in rows],
                   "prompt": [r["prompt"] for r in rows], "response": [r["gold_idoc"] for r in rows]})
out.mkdir(parents=True, exist_ok=True)
df.to_parquet(out / name)
print(len(df), "rows ->", out / name)
