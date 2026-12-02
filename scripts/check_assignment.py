"""Gates for rule 6 (feedback v7) before training:
  A. gold IDocs of all splits: false rejections per check (must be 0) and coverage per layout group
  B. real model outputs (with gold): recall / precision of each check against gold-identified errors
usage: python scripts/check_assignment.py [--rollouts DIR --steps 41 50] [--val FILE ...]
"""
import argparse
import collections
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orders.assignment import decisions  # noqa: E402
from orders.checker import _RAW_AMP, extract_xml  # noqa: E402
from orders.fields import compare  # noqa: E402

WORK = os.environ.get("WORK", f"/scratch/{os.environ.get('USER', '')}")  # see README: SDPO/, orders-demo/, sdpo-logs/
DATA = Path(WORK) / "orders-demo"
SPLITS = [("data_v3/xml_example_pce_spec/train.json", "train layouts"),
          ("data_v3/xml_example_pce_spec/test_id.json", "train layouts"),
          ("data_v3/xml_example_pce_spec/test.json", "held-out layouts"),
          ("data_fresh/xml_example_pce_spec/test_fresh.json", "held-out layouts")]
GOLD_CAT = {"material": r"(customer|vendor)_material$", "position": r"position$", "street": r"STRAS$",
            "name": r"NAME1$", "postal": r"(PARTN|SNDPRN|RCVPRN)$"}


def root_of(out):
    s = extract_xml(out)
    for t in (s, _RAW_AMP.sub("&amp;", s)):
        try:
            return ET.fromstring(t)
        except ET.ParseError:
            pass
    return None


def gold_gate():
    fails = collections.Counter()
    cov = collections.defaultdict(lambda: collections.Counter())
    for f, group in SPLITS:
        for line in open(DATA / f):
            r = json.loads(line)
            root = ET.fromstring(r["gold_idoc"])
            ds = decisions(root, r.get("order_prompt", r["prompt"]))
            for c, ok, m in ds:
                if not ok:
                    fails[c] += 1
                    if fails[c] <= 3:
                        print(f"  FALSE REJECTION [{c}] {f}#{r['idx']} ({r.get('layout')}): {m}")
            n_mat = len(root.findall(".//E1EDP19"))
            cov[group]["orders"] += 1
            cov[group]["material_total"] += n_mat
            cov[group]["material_decided"] += sum(c == "material" for c, _, _ in ds)
            cov[group]["position_decided"] += any(c == "position" for c, _, _ in ds)
    print("A. gold: false rejections per check:", dict(fails) or "none")
    for g, c in cov.items():
        print(f"   coverage, {g} ({c['orders']} orders): material numbers decided "
              f"{c['material_decided'] / c['material_total']:.0%}, position decided {c['position_decided'] / c['orders']:.0%}")


def recall(rows, label):
    tp = collections.Counter(); gold_n = collections.Counter(); flag_n = collections.Counter()
    for x in rows:
        root = root_of(x["output"])
        if root is None:
            continue
        try:
            wrong = compare(x["gts"], x["output"])["wrong"]
        except Exception:
            continue
        flags = {c for c, ok, _ in decisions(root, x["input"]) if not ok}
        for cat, pat in GOLD_CAT.items():
            g = any(re.search(pat, w) for w in wrong)
            gold_n[cat] += g; flag_n[cat] += cat in flags; tp[cat] += g and cat in flags
    print(f"B. {label}: {len(rows)} outputs")
    for cat in GOLD_CAT:
        rc = f"{tp[cat]}/{gold_n[cat]} = {tp[cat] / gold_n[cat]:.0%}" if gold_n[cat] else "-"
        pr = f"{tp[cat]}/{flag_n[cat]} = {tp[cat] / flag_n[cat]:.0%}" if flag_n[cat] else "-"
        print(f"   {cat:9s} recall {rc:>16s}   precision {pr:>16s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default=None)
    ap.add_argument("--steps", nargs=2, type=int, default=[41, 50])
    ap.add_argument("--val", nargs="*", default=[])
    a = ap.parse_args()
    gold_gate()
    if a.rollouts:
        rows = []
        for s in range(a.steps[0], a.steps[1] + 1):
            p = Path(a.rollouts) / f"{s}.jsonl"
            if p.exists():
                rows += [json.loads(l) for l in open(p)]
        recall(rows, f"training rollouts steps {a.steps[0]}-{a.steps[1]} (train layouts)")
    for v in a.val:
        recall([json.loads(l) for l in open(v)], f"{v} (held-out layouts)")


if __name__ == "__main__":
    main()
