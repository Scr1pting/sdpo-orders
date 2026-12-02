"""Generate train / test splits for every prompt variant.

Output: data/<variant>/{train,test,test_id}.json (JSON lines, SDPO row format).
  train    1000 orders, train layouts, seeds 'train-i'
  test     50 orders, HELD-OUT layouts, seeds 'test_ood-i'  (main eval + verl val set)
  test_id  50 orders, train layouts, seeds 'test_id-i'      (in-distribution eval)
Then run SDPO's data/preprocess.py on data/<variant> to get train/test parquet.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orders.layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order  # noqa: E402
from orders.prompt import VARIANTS, example_for, pick_example, record_to_json, system_prompt, user_prompt  # noqa: E402
from orders.record import render_gold  # noqa: E402

SPLITS = {  # name -> (n, layouts, seed prefix)
    "train": (1000, TRAIN_LAYOUTS, "train"),
    "test": (50, HELDOUT_LAYOUTS, "test_ood"),
    "test_id": (50, TRAIN_LAYOUTS, "test_id"),
}


def build(n_train: int | None = None):
    ex_rec, ex_text = pick_example(TRAIN_LAYOUTS, sample_order)
    rows = {}
    for split, (n, layouts, prefix) in SPLITS.items():
        n = n_train if (split == "train" and n_train) else n
        out = []
        for i in range(n):
            layout = layouts[i % len(layouts)]
            rec, text = sample_order(layout, random.Random(f"{prefix}-{i}"))
            out.append({"i": i, "layout": layout.name, "text": text,
                        "gold_idoc": render_gold(rec),
                        "gold_json": json.dumps(record_to_json(rec), ensure_ascii=False),
                        "n_items": len(rec["items"])})
        rows[split] = out
    return ex_rec, ex_text, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    help="prompt variants; xml_example_pce* use the worked example with a PCE item")
    args = ap.parse_args()

    ex_rec, ex_text, rows = build(args.n_train)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    except Exception as e:
        print("no tokenizer, skipping token stats:", e)
        tok = None

    for variant in args.variants:
        v_rec, v_text = example_for(variant, TRAIN_LAYOUTS, sample_order)
        system = system_prompt(variant, v_rec, v_text)
        d = Path(args.out) / variant
        d.mkdir(parents=True, exist_ok=True)
        for split, rs in rows.items():
            with open(d / f"{split}.json", "w") as f:
                for r in rs:
                    answer = r["gold_json"] if variant == "json_schema" else r["gold_idoc"]
                    f.write(json.dumps({
                        "idx": r["i"], "kind": "orders", "dataset": "orders",
                        "answer": answer, "prompt": user_prompt(r["text"]), "system": system,
                        "description": f"{split} order {r['i']} ({r['layout']})", "tests": "-",
                        "elo": 1500, "layout": r["layout"], "n_items": r["n_items"],
                        "gold_idoc": r["gold_idoc"],
                    }, ensure_ascii=False) + "\n")
        if tok is not None:
            def chat_len(r):
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt(r["text"])}]
                return len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False))
            stats = {s: [chat_len(r) for r in rs] for s, rs in rows.items()}
            print(f"[{variant}] system prompt {len(tok(system).input_ids)} tokens; full prompt tokens: "
                  + ", ".join(f"{s} mean {statistics.mean(v):.0f} max {max(v)}" for s, v in stats.items()))
    if tok is not None:
        for s, rs in rows.items():
            gl = [len(tok(r["gold_idoc"]).input_ids) for r in rs]
            print(f"gold IDoc tokens [{s}]: mean {statistics.mean(gl):.0f} max {max(gl)}")
    print("example order layout/items:", len(ex_rec["items"]), "items")
    for s, rs in rows.items():
        print(s, len(rs), "rows; layouts:", sorted({r['layout'] for r in rs}))


if __name__ == "__main__":
    main()
