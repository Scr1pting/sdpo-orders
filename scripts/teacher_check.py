"""Check SDPO's in-context assumption for this task: does the model, given the
checker's feedback in context, produce better IDocs than without it?

Prompts (untrained model unless --model is given; same 100 orders: test + test_id):
  student            system + order                                   (n_student samples per order)
  teacher_feedback   SDPO teacher prompt with the checker feedback on one failed
                     Phase-2 output (no sibling solution)             (n_teacher samples per feedback)
  teacher_solution   SDPO teacher prompt with the gold IDoc as "Correct solution"
                     (what the teacher sees once a sibling succeeds; upper bound)
Templates are read from SDPO's actor.yaml, so the prompts match training exactly.
In training the teacher scores the student's tokens instead of generating; its
generative quality is the proxy the SDPO paper uses (Table 6, Table 11).

  python scripts/teacher_check.py --base-run outputs/base --name teacher_check
"""
import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orders.checker import RULES, check, feedback  # noqa: E402
from orders.fields import compare  # noqa: E402

WORK = os.environ.get("WORK", f"/scratch/{os.environ.get('USER', '')}")  # see README: SDPO/, orders-demo/, sdpo-logs/
ACTOR_YAML = f"{WORK}/SDPO/verl/trainer/config/actor/actor.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-run", default=str(ROOT / "outputs" / "base"))
    ap.add_argument("--data", default=str(ROOT / "data" / "xml_example"))
    ap.add_argument("--n-student", type=int, default=8)
    ap.add_argument("--n-teacher", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hints", action="store_true", help="instructive feedback (v2)")
    ap.add_argument("--v3", action="store_true", help="feedback v3: lenient check + hints + name the fix")
    ap.add_argument("--kinds", nargs="+", default=["teacher_feedback", "student", "teacher_solution"])
    args = ap.parse_args()

    sd = yaml.safe_load(open(ACTOR_YAML))["self_distillation"]
    reprompt_t, solution_t, feedback_t = sd["reprompt_template"], sd["solution_template"], sd["feedback_template"]

    rows = {}
    for split in ("test", "test_id"):
        for line in open(Path(args.data) / f"{split}.json"):
            r = json.loads(line)
            rows[(split, r["idx"])] = r
    base = [json.loads(l) for l in open(Path(args.base_run) / "generations.jsonl")]
    base = [b for b in base if b["variant"] == "xml_example" and (b["split"], b["idx"]) in rows]

    jobs = []  # (kind, key, row, user_content, n)
    for key, r in rows.items():
        jobs.append(("student", key, r, r["prompt"], args.n_student))
        sol = solution_t.format(successful_previous_attempt=r["gold_idoc"].strip())
        jobs.append(("teacher_solution", key, r, reprompt_t.format(prompt=r["prompt"], solution=sol, feedback=""), args.n_student))
    n_fb = 0
    for b in base:
        r = rows[(b["split"], b["idx"])]
        if args.v3:
            fb = feedback(check(b["output"], r["prompt"], lenient=True), hints=True, style="v3")
        else:
            fb = feedback(check(b["output"], r["prompt"]), hints=args.hints)
        if not fb:
            continue  # passing outputs get no feedback (none expected for the untrained model)
        n_fb += 1
        user = reprompt_t.format(prompt=r["prompt"], solution="", feedback=feedback_t.format(feedback_raw=fb))
        jobs.append(("teacher_feedback", (b["split"], b["idx"]), r, user, args.n_teacher))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": u}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for _, _, r, u, _ in jobs]
    llm = LLM(model=args.model, max_model_len=12288, gpu_memory_utilization=0.85, seed=args.seed)
    params = {n: SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
              for n in {j[4] for j in jobs}}
    out_dir = ROOT / "outputs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    # one generate call per prompt kind; results are written as soon as each block is done
    with open(out_dir / "generations.jsonl", "w") as f:
        for kind in args.kinds:
            idx = [i for i, j in enumerate(jobs) if j[0] == kind]
            sp = params[jobs[idx[0]][4]]
            for i, res in zip(idx, llm.generate([prompts[i] for i in idx], sp)):
                _, key, r, _, _ = jobs[i]
                for k, o in enumerate(res.outputs):
                    c = check(o.text, r["prompt"])
                    cmp = compare(r["gold_idoc"], o.text)
                    rec = {"kind": kind, "split": key[0], "idx": key[1], "sample": k, "n_tokens": len(o.token_ids),
                           "finish": o.finish_reason, "pass": float(c.all_passed),
                           **{f"r_{x.rule}": float(x.passed is True) for x in c.rules},
                           "field_acc": cmp["field_acc"], "swap_rate": cmp["swap_rate"], "output": o.text}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    groups[(kind, key[0])].append(rec)
            f.flush()
            print(f"block {kind} done: {len(idx)} prompts", flush=True)

    print(f"model {args.model}; sampling T=1.0 (as in training rollouts); {n_fb} feedback prompts from {args.base_run}")
    summary = {}
    for (kind, split), recs in sorted(groups.items()):
        g = {"outputs": len(recs), "pass": statistics.mean(r["pass"] for r in recs),
             **{f"r_{name}": statistics.mean(r[f"r_{name}"] for r in recs) for name, _ in RULES},
             "field_acc": statistics.mean(r["field_acc"] for r in recs),
             "swap": statistics.mean(r["swap_rate"] for r in recs),
             "tokens": statistics.mean(r["n_tokens"] for r in recs),
             "truncated": statistics.mean(r["finish"] == "length" for r in recs)}
        summary[f"{kind}/{split}"] = g
        print(f"{kind:17s} {split:8s} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in g.items()))
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
