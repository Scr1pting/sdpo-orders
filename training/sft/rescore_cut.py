"""Diagnostic for the SFT runs: re-score sealed-test generations cut after the first </ORDERS05>.
usage: python training/sft/rescore_cut.py <outputs name> ...   (from the repository root; scoring = scripts/eval_vllm.score,
unchanged; writes drift-eval/results/sft_sealed_cut.json)"""
import json, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from eval_vllm import load, score
V, END = "xml_example_pce_spec_rules", "</ORDERS05>"
rows = {r["idx"]: r for r in load(ROOT / "data_sealed" / V / "test_sealed.json")}
res = {}
for name in sys.argv[1:]:
    recs = [json.loads(l) for l in open(ROOT / "outputs" / name / "generations.jsonl")]
    recs = [r for r in recs if r["variant"] == V and r["split"] == "test_sealed" and r["thinking"] == "off"]
    sc, fa, closed, rep_only = [], [], [], []
    for r in recs:
        t = r["output"]; i = t.find(END)
        cut = t if i < 0 else t[:i + len(END)]
        m = score(V, cut, rows[r["idx"]])
        sc.append(m["score"]); fa.append(m["field_acc"]); closed.append(i >= 0)
        rest = t[i + len(END):].split() if i >= 0 else None
        rep_only.append(i >= 0 and all(w == END for w in rest))
    res[name] = {"samples": len(recs), "orders": len({r["idx"] for r in recs}),
                 "orig_pass_all": st.mean(r["score"] for r in recs),
                 "cut_pass_all": st.mean(sc), "cut_field_acc": st.mean(fa),
                 "closed": st.mean(closed), "after_close_only_repeats": st.mean(rep_only),
                 "per_order_pass": {}}
    by = {}
    for r, s in zip(recs, sc): by.setdefault(r["idx"], []).append(s)
    res[name]["per_order_pass"] = {str(k): st.mean(v) for k, v in by.items()}
    d = res[name]
    print(f"{name:24s} n={d['samples']} orig={d['orig_pass_all']:.3f} cut={d['cut_pass_all']:.3f} "
          f"field_acc={d['cut_field_acc']:.3f} closed={d['closed']:.3f} only_repeats_after={d['after_close_only_repeats']:.3f}")
(ROOT / "drift-eval/results/sft_sealed_cut.json").write_text(json.dumps(res, indent=1))
