"""Test sets drawn from the held-out layouts, with seed prefixes used nowhere else.

The `test` split (held-out layouts) is the validation set during training. This script draws further orders from
the same layouts:
  default prefix ('fresh_ood_2026-11-30', split test_fresh): 100 orders, the development set. Its errors were read
      and shaped later feedback wordings and checks, so it is not a test set.
  --prefix sealed_test_2026-12-02 --split test_sealed --n 200: the report's test set, drawn after the last change
      to the checker and evaluated once.

Writes <out>/<variant>/<split>.json for
  xml_example_pce_spec        the XML prompt without rules
  xml_example_pce_spec_rules  the final XML prompt (rules in the system prompt)
  xml_example_pce_spec_rem    the XML prompt plus the reminders (orders.checker.reminders, derived from the order
                              text only) appended to the user prompt: "could the rules simply be told?"
  json_schema, json_schema_rules   the JSON control: same orders, JSON output rendered as an IDoc afterwards
Rows carry `order_prompt` (= the plain user prompt) so the checker scores all variants identically.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orders.layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order  # noqa: E402
from orders.prompt import example_for, rules_prompt, system_prompt, user_prompt  # noqa: E402
from orders.record import render_gold  # noqa: E402

BASE = "xml_example_pce_spec"
PREFIX = "fresh_ood_2026-11-30"  # never used before; test uses 'test_ood', train 'train', test_id 'test_id'


def with_rules(prompt: str) -> str:
    return rules_prompt(prompt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data_fresh"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--prefix", default=PREFIX, help="seed prefix; the sealed test set uses 'sealed_test_2026-12-02'")
    ap.add_argument("--split", default="test_fresh", help="file name <split>.json; the sealed test set: test_sealed")
    ap.add_argument("--seen", nargs="+", default=[str(ROOT)],
                    help="checkouts whose data*/<variant>/*.json orders the new orders must not repeat")
    ap.add_argument("--allow-repeats", action="store_true",
                    help="skip the overlap assertion (only to check that an earlier set regenerates identically)")
    args = ap.parse_args()

    v_rec, v_text = example_for(BASE, TRAIN_LAYOUTS, sample_order)
    system = system_prompt(BASE, v_rec, v_text)
    rows = []
    for i in range(args.n):
        layout = HELDOUT_LAYOUTS[i % len(HELDOUT_LAYOUTS)]
        rec, text = sample_order(layout, random.Random(f"{args.prefix}-{i}"))
        rows.append(dict(i=i, layout=layout.name, prompt=user_prompt(text), gold=render_gold(rec),
                         n_items=len(rec["items"]), belnr=rec["order_number"]))

    # no overlap with any order used so far: every data* directory of every given checkout (train, test, test_id,
    # earlier fresh sets), except the output directory itself. Compared on the plain order text ('order_prompt' where
    # a variant appended rules to the prompt).
    out = Path(args.out).resolve()
    used, files = set(), 0
    for root in args.seen:
        for f in Path(root).glob("data*/*/*.json"):
            if out in f.resolve().parents:
                continue
            files += 1
            with open(f) as fh:
                for line in fh:
                    r = json.loads(line)
                    used.add(r.get("order_prompt", r["prompt"]))
    dup = sum(r["prompt"] in used for r in rows)
    print(f"{len(rows)} new orders (prefix {args.prefix}), layouts {sorted({r['layout'] for r in rows})}; "
          f"compared with {len(used)} earlier orders in {files} files; identical to an earlier order: {dup}")
    assert args.allow_repeats or (dup == 0 and files > 0)

    j_rec, j_text = example_for("json_schema", TRAIN_LAYOUTS, sample_order)
    r_rec, r_text = example_for(BASE + "_rules", TRAIN_LAYOUTS, sample_order)
    systems = {BASE: system, BASE + "_rem": system, "json_schema": system_prompt("json_schema", j_rec, j_text),
               BASE + "_rules": system_prompt(BASE + "_rules", r_rec, r_text),
               "json_schema_rules": system_prompt("json_schema_rules", j_rec, j_text)}
    for variant, mk in ((BASE, lambda p: p), (BASE + "_rem", with_rules), ("json_schema", lambda p: p),
                        (BASE + "_rules", lambda p: p), ("json_schema_rules", lambda p: p)):
        system = systems[variant]
        d = Path(args.out) / variant
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{args.split}.json", "w") as f:
            for r in rows:
                f.write(json.dumps({
                    "idx": r["i"], "kind": "orders", "dataset": "orders", "answer": r["gold"],
                    "prompt": mk(r["prompt"]), "order_prompt": r["prompt"], "system": system,
                    "description": f"test_fresh order {r['i']} ({r['layout']})", "tests": "-", "elo": 1500,
                    "layout": r["layout"], "n_items": r["n_items"], "gold_idoc": r["gold"],
                }, ensure_ascii=False) + "\n")
    print("example _rem prompt tail:\n" + with_rules(rows[0]["prompt"])[-500:])


if __name__ == "__main__":
    main()
