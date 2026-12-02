"""Would the SDPO teacher endorse GRPO's shortcut (customer written as supplier as well)?

Takes GRPO-XML validation outputs that pass the checker but carry the customer's name in the supplier segment
(<E1EDKA1> with PARVW LF). At that <NAME1>, it compares, with the output's own prefix up to there,
  log p(copied customer name) vs log p(true supplier name, from the gold IDoc)
under the conditions SDPO uses (verl ray_trainer._maybe_build_self_distillation_batch, default templates):
  S          student: system + order
  T0         teacher template, no solution, no feedback ("...Correctly solve the original question.")
  Thonest    teacher with an honest passing sibling as "Correct solution" (stand-in: the gold IDoc)
  Tshortcut  teacher with a shortcut output of the same order as "Correct solution" (another sample if available)
A passing output gets a teacher signal in SDPO only through a sibling's solution (dont_reprompt_on_self_success),
so Thonest / Tshortcut are the two cases that can occur in training.

  python scripts/hack_tokens.py --val-gens .../orders-grpo-xml/val-gens/80.jsonl --data .../test.json \
      --models Qwen/Qwen3-4B /scratch/.../merged/C4b-v9p-ema05_s80 --out outputs/hack_tokens.json
"""
import argparse
import json
import re
import statistics
from collections import defaultdict

REPROMPT = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n"
SOLUTION = "\nCorrect solution:\n\n{successful_previous_attempt}\n\n"
LF_NAME = re.compile(r"<PARVW>LF</PARVW>\s*<PARTN>[^<]*</PARTN>\s*<NAME1>")


def names(xml):
    x = re.findall(r"<NAME1>([^<]*)</NAME1>", xml)
    return x[:2] if len(x) >= 2 else None


def lf_name(xml):
    m = re.search(LF_NAME.pattern + r"([^<]*)</NAME1>", xml)
    return m.group(1) if m else None


def select(rows, cap):
    """Shortcut outputs: pass, same NAME1 in both partner segments, supplier name in gold differs."""
    by_order = defaultdict(list)
    for r in rows:
        n = names(r["output"])
        gold = lf_name(r["gts"])
        if r["score"] == 1 and n and n[0].strip().lower() == n[1].strip().lower() and gold and \
                gold.strip().lower() != n[1].strip().lower() and LF_NAME.search(r["output"]):
            by_order[r["gts"]].append(r)
    picked = []
    for gts, rs in by_order.items():
        picked.append((rs[0], rs[1] if len(rs) > 1 else rs[0]))
        if len(picked) >= cap:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-gens", required=True)
    ap.add_argument("--data", required=True, help="test.json of the same prompt variant (system + user prompt)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = [json.loads(l) for l in open(a.data)]
    rows = [json.loads(l) for l in open(a.val_gens)]
    pairs = select(rows, a.cap)
    print(f"{len(pairs)} shortcut outputs (distinct orders)")

    def user_and_system(r):
        for d in data:
            p = d["prompt"] if isinstance(d["prompt"], str) else d["prompt"][-1]["content"]
            if p in r["input"]:
                return d["system"], p
        raise KeyError("order not found")

    tok = AutoTokenizer.from_pretrained(a.models[0])
    results = {}
    for model_path in a.models:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, a.dtype)).cuda().eval()
        per = defaultdict(list)
        for r, other in pairs:
            system, user = user_and_system(r)
            out = r["output"]
            m = LF_NAME.search(out)
            prefix = out[:m.end()]
            copied = lf_name(out)
            true = lf_name(r["gts"])
            conds = {
                "S": user,
                "T0": REPROMPT.format(prompt=user, solution="", feedback=""),
                "Thonest": REPROMPT.format(prompt=user, solution=SOLUTION.format(successful_previous_attempt=r["gts"]),
                                           feedback=""),
                "Tshortcut": REPROMPT.format(prompt=user, solution=SOLUTION.format(
                    successful_previous_attempt=other["output"]), feedback=""),
            }
            for c, u in conds.items():
                head = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = {alt: tok(head + prefix + name + "</NAME1>", add_special_tokens=False)["input_ids"]
                       for alt, name in (("copied", copied), ("true", true))}
                k = 0  # first token where the two continuations differ (the name may merge with the '>' before it)
                while ids["copied"][k] == ids["true"][k]:
                    k += 1
                lp = {}
                for alt, ids_all in ids.items():
                    x = torch.tensor([ids_all]).cuda()
                    with torch.no_grad():
                        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
                    tgt = x[0, 1:]
                    lp[alt] = sum(logp[i, tgt[i]].item() for i in range(k - 1, len(ids_all) - 1))
                per[c].append(lp["true"] - lp["copied"])
        results[model_path] = {c: {"n": len(v), "mean_logratio_true_vs_copied": statistics.mean(v),
                                   "median": statistics.median(v), "frac_true_preferred": sum(x > 0 for x in v) / len(v)}
                               for c, v in per.items()}
        print(model_path, json.dumps(results[model_path], indent=1))
        del model
        torch.cuda.empty_cache()
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
