"""Sample a model on the test splits with vLLM and score the outputs.

Run on a GPU node (sbatch). Example:
  python scripts/eval_vllm.py --model Qwen/Qwen3-1.7B --name base
Writes outputs/<name>/generations.jsonl and outputs/<name>/summary.json and
prints a table. Sampling matches verl validation (T=0.6, top_p=0.95).
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orders.checker import RULES  # noqa: E402
from orders.fields import compare  # noqa: E402
from orders.jsoncontrol import check_json, json_to_idoc  # noqa: E402
from reward import compute_score  # noqa: E402


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def score(variant: str, out: str, row: dict) -> dict:
    text = row.get("order_prompt", row["prompt"])  # checker sees the order text only (prompt may carry extra rules)
    if variant.startswith("json_schema"):
        # "JSON + render": a schema-valid JSON is written as an IDoc, which then gets the same checker and gold
        # comparison as direct XML output; invalid or unrenderable JSON counts like unparseable XML
        parses, valid, obj, errs = check_json(out)
        idoc = None
        if valid:
            try:
                idoc = json_to_idoc(obj)
            except Exception as e:
                errs = [f"cannot write IDoc: {e}"]
        if idoc is None:
            r = compute_score("orders", "", row["gold_idoc"], {"problem": text})
            r.update(field_acc=0.0, swap_rate=0.0)
            return {**r, "json_parses": float(parses), "json_valid": float(valid), "renders": 0.0,
                    "wrong_fields": ["<unparseable>"], "errors": errs[:5]}
        r = compute_score("orders", idoc, row["gold_idoc"], {"problem": text})
        c = compare(row["gold_idoc"], idoc)
        return {**r, "json_parses": float(parses), "json_valid": 1.0, "renders": 1.0, "wrong_fields": c["wrong"]}
    r = compute_score("orders", out, row["gold_idoc"], {"problem": text})
    c = compare(row["gold_idoc"], out)
    return {**r, "wrong_fields": c["wrong"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--variants", nargs="+", default=["xml_example", "xml_example_spec", "json_schema"])
    ap.add_argument("--splits", nargs="+", default=["test", "test_id"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="temperature 0, one output per order (as in real use)")
    ap.add_argument("--thinking-modes", nargs="+", default=["off"], choices=["off", "on"],
                    help="Qwen3 thinking off/on; 'on' strips everything up to </think> before scoring")
    ap.add_argument("--max-tokens-thinking", type=int, default=8192)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    jobs = []  # (mode, variant, split, row, prompt_str)
    for mode in args.thinking_modes:
        for v in args.variants:
            for s in args.splits:
                for row in load(Path(args.data) / v / f"{s}.json"):
                    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}]
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=(mode == "on"))
                    jobs.append((mode, v, s, row, p))

    max_new = {"off": args.max_tokens, "on": args.max_tokens_thinking}
    llm = LLM(model=args.model, max_model_len=4096 + max(max_new[m] for m in args.thinking_modes),
              gpu_memory_utilization=0.85, seed=args.seed)
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    # one generate call per thinking mode; results are written as soon as each block is done
    with open(out_dir / "generations.jsonl", "w") as f:
      for mode in args.thinking_modes:
        # keep <think>/</think> in the text even if the tokenizer marks them special, so the answer can be cut out
        sp = SamplingParams(n=1 if args.greedy else args.n, temperature=0.0 if args.greedy else 0.6,
                            top_p=1.0 if args.greedy else 0.95, max_tokens=max_new[mode], seed=args.seed,
                            skip_special_tokens=(mode == "off"))
        idx = [i for i, j in enumerate(jobs) if j[0] == mode]
        for i, res in zip(idx, llm.generate([jobs[i][4] for i in idx], sp)):
            mode, v, s, row, _ = jobs[i]
            for k, o in enumerate(res.outputs):
                text, think_chars = o.text, 0
                if mode == "on":
                    # answer = everything after the last </think>; none if the model never closed its reasoning
                    cut = text.rfind("</think>")
                    think_chars = len(text) if cut < 0 else cut
                    text = "" if cut < 0 else text[cut + len("</think>"):]
                m = score(v, text, row)
                rec = {"thinking": mode, "variant": v, "split": s, "idx": row["idx"], "layout": row["layout"],
                       "sample": k, "n_tokens": len(o.token_ids), "think_chars": think_chars,
                       "finish": o.finish_reason, "output": o.text, **m}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                groups[(mode, v, s)].append(rec)
        f.flush()
        print(f"block thinking={mode} done: {len(idx)} prompts", flush=True)

    summary = {"model": args.model, "n_samples_per_order": args.n, "max_tokens": max_new, "groups": {}}
    print(f"model {args.model}, " + ("greedy, 1 output per order" if args.greedy else
          f"{args.n} samples per order, T=0.6 top_p=0.95") + f", max new tokens {max_new}")
    for (mode, v, s), recs in groups.items():
        g = {"orders": len({r["idx"] for r in recs}), "samples": len(recs),
             "pass_all": statistics.mean(r["score"] for r in recs),
             "field_acc": statistics.mean(r["field_acc"] for r in recs),
             "swap_rate": statistics.mean(r["swap_rate"] for r in recs),
             "tokens_mean": statistics.mean(r["n_tokens"] for r in recs),
             "tokens_median": statistics.median(r["n_tokens"] for r in recs),
             "truncated": statistics.mean(r["finish"] == "length" for r in recs)}
        if v.startswith("json_schema"):
            g["json_parses"] = statistics.mean(r["json_parses"] for r in recs)
        else:
            for name, _ in RULES:
                g[f"r_{name}"] = statistics.mean(r[f"r_{name}"] for r in recs)
            passed = [r for r in recs if r["score"] == 1.0]
            g["field_acc_given_pass"] = statistics.mean(r["field_acc"] for r in passed) if passed else None
        if mode == "on":
            g["think_chars_mean"] = statistics.mean(r["think_chars"] for r in recs)
        summary["groups"][f"think-{mode}/{v}/{s}"] = g
        print(f"think-{mode:3s} {v:18s} {s:8s} " + " ".join(f"{k}={x:.3f}" if isinstance(x, float) else f"{k}={x}" for k, x in g.items()))
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
