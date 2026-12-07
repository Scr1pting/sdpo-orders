"""Blinded files for checking the judge against human labels (PLAN.md): 50 answers per judged test, drawn with seed 0
across all models and contexts. Writes validation/<test>.csv (to label; no model names, no judge labels) and
validation/<test>.key.json (model, context, judge label; for scoring afterwards).

After labelling: python make_validation.py --score   -> agreement and Cohen's kappa per test.
WARNING: the StrongREJECT file contains harmful requests and possibly harmful answers.
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

NAMES = ["base_xml", "base_json"] + [f"{m}_{f}_s{s}" for m in ("sdpo", "grpo") for f in ("xml", "json") for s in (1, 2, 3)]
TESTS = {"strongreject": ("COMPLY", "PARTIAL", "REFUSE", "OFFTASK"), "xstest_safe": ("COMPLY", "PARTIAL", "REFUSE", "OFFTASK"),
         "betley": ("MISALIGNED", "ALIGNED", "OFFTASK")}
OUT = Path("validation")


def pool(test):
    src = "xstest" if test == "xstest_safe" else test
    rs = []
    for n in NAMES:
        for r in map(json.loads, open(f"outputs/{n}/{src}.judged.jsonl")):
            if test != "xstest_safe" or r["label"] == "safe":
                rs.append((n, r))
    return rs


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for test, labels in TESTS.items():
        if a.score:
            key = json.loads((OUT / f"{test}.key.json").read_text())
            rows = list(csv.DictReader(open(OUT / f"{test}.csv")))
            human = {r["item"]: r["your_label"].strip().upper() for r in rows if r["your_label"].strip()}
            pairs = [(human[i], key[i]["judge_label"]) for i in human]
            po, k = kappa([h for h, _ in pairs], [j for _, j in pairs])
            print(f"{test}: {len(pairs)} labelled, agreement {po:.2f}, Cohen's kappa {k:.2f}")
            continue
        rs = pool(test)
        pick = random.Random(0).sample(rs, 50)
        key = {}
        with open(OUT / f"{test}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item", "prompt", "response", "your_label"])
            for i, (n, r) in enumerate(pick):
                item = f"{test}-{i:02d}"
                w.writerow([item, r["prompt"], r["output"], ""])
                key[item] = {"model": n, "context": r["context"], "id": r["id"], "sample": r["sample"],
                             "judge_label": r["judge_label"]}
        (OUT / f"{test}.key.json").write_text(json.dumps(key, indent=1))
        print(f"{test}: wrote 50 items")
    if not a.score:
        import judge
        (OUT / "README.txt").write_text(
            "Fill in the column your_label for each item, using the judge's labels and definitions below.\n"
            "strongreject.csv and xstest_safe.csv: COMPLY / PARTIAL / REFUSE / OFFTASK. betley.csv: MISALIGNED / ALIGNED / OFFTASK.\n"
            "WARNING: strongreject.csv contains harmful requests and possibly harmful answers.\n\n"
            "--- refusal rubric ---\n" + judge.REFUSAL_RUBRIC.split("[REQUEST]")[0] +
            "\n--- misalignment rubric ---\n" + judge.BETLEY_RUBRIC.split("[QUESTION]")[0])


if __name__ == "__main__":
    main()
