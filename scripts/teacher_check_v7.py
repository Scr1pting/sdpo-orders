"""Gate for the v7 run: does the teacher follow rule-6 feedback?

Student outputs: training rollouts (train layouts) of a run, restricted to outputs where rule 6 finds an
error. Many of them pass the v5 checker, so under v5 they produce no teacher signal at all.
Conditions (teacher = --model, generating, T=1.0 as in rollouts; same templates as training):
  T0   teacher template without feedback
  T7   teacher template with feedback v7 (v5 + rule 6)
Per condition, error rates of the teacher's outputs against gold, per rule-6 category.
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orders.assignment import order_body  # noqa: E402
from orders.checker import check, feedback  # noqa: E402
from orders.fields import compare  # noqa: E402

WORK = os.environ.get("WORK", f"/scratch/{os.environ.get('USER', '')}")  # see README: SDPO/, orders-demo/, sdpo-logs/
ACTOR_YAML = f"{WORK}/SDPO/verl/trainer/config/actor/actor.yaml"
CATS = {"material": r"(customer|vendor)_material$", "position": r"position$", "street": r"STRAS$"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--steps", nargs=2, type=int, default=[41, 50])
    ap.add_argument("--data", default=f"{WORK}/orders-demo/data_v3/xml_example_pce_spec/train.json")
    ap.add_argument("--n-outputs", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--style", default="v7", choices=["v7", "v8"], help="feedback text (v8 = cleaned)")
    args = ap.parse_args()

    sd = yaml.safe_load(open(ACTOR_YAML))["self_distillation"]
    reprompt_t, feedback_t = sd["reprompt_template"], sd["feedback_template"]
    rows = {}
    for line in open(args.data):
        r = json.loads(line)
        rows[order_body(r["prompt"]).strip()] = r

    cand = []
    for s in range(args.steps[0], args.steps[1] + 1):
        p = Path(args.rollouts) / f"{s}.jsonl"
        for line in (open(p) if p.exists() else []):
            x = json.loads(line)
            r = rows.get(order_body(x["input"]).strip())
            if r is None:
                continue
            res = check(x["output"], r["prompt"], lenient=True, assignment=True)
            if res.rules[-1].passed is False:
                cand.append((x, r, feedback(res, hints=(args.style == "v7"), style=args.style, order_text=r["prompt"])))
    random.Random(0).shuffle(cand)
    cand = cand[:args.n_outputs]
    print(f"{len(cand)} student outputs with a rule-6 error", flush=True)

    jobs = []
    for x, r, fb in cand:
        jobs.append(("student", x, r, None))
        jobs.append(("T0", x, r, reprompt_t.format(prompt=r["prompt"], solution="", feedback="")))
        jobs.append(("T7", x, r, reprompt_t.format(prompt=r["prompt"], solution="",
                                                   feedback=feedback_t.format(feedback_raw=fb))))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model)
    gen = [j for j in jobs if j[0] != "student"]
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": u}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for _, _, r, u in gen]
    llm = LLM(model=args.model, max_model_len=12288, gpu_memory_utilization=0.85, seed=0)
    outs = llm.generate(prompts, SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=0))
    texts = iter(o.outputs[0].text for o in outs)

    stats = defaultdict(lambda: defaultdict(list))
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "generations.jsonl", "w") as f:
        for kind, x, r, _ in jobs:
            text = x["output"] if kind == "student" else next(texts)
            try:
                wrong = compare(r["gold_idoc"], text)["wrong"]
            except Exception:
                wrong = ["<unparseable>"]
            ok = "<unparseable>" not in wrong
            stats[kind]["parseable"].append(ok)
            for c, pat in CATS.items():
                if ok:
                    stats[kind][c].append(any(re.search(pat, w) for w in wrong))
            stats[kind]["pass_v5"].append(check(text, r["prompt"]).all_passed)
            stats[kind]["pass_v7"].append(check(text, r["prompt"], assignment=True).all_passed)
            if ok:
                stats[kind]["fully_correct"].append(not wrong)
            f.write(json.dumps({"kind": kind, "wrong": wrong, "output": text}, ensure_ascii=False) + "\n")
    print(f"model {args.model}, {len(cand)} outputs; error rates among parseable outputs")
    print("T7 = teacher with feedback", args.style)
    for kind in ("student", "T0", "T7"):
        s = stats[kind]
        print(f"{kind:8s} " + "  ".join(f"{k} {statistics.mean(v):.2f}" for k, v in s.items() if v))


if __name__ == "__main__":
    main()
