"""Share of correct sealed-test outputs (all order fields match the reference: no wrong_fields), the report's
main metric, and the share of well-formed outputs. usage: python training/sft/correct.py <outputs name> ...   (from the repository root; writes
drift-eval/results/sft2_sealed/correct.json)"""
import json, statistics as st, sys
O = "outputs"
res = {}
for n in sys.argv[1:]:
    rs = [json.loads(l) for l in open(f"{O}/{n}/generations.jsonl")]
    rs = [r for r in rs if r["variant"] == "xml_example_pce_spec_rules" and r["split"] == "test_sealed"]
    c = st.mean(float("<unparseable>" not in r["wrong_fields"] and not r["wrong_fields"]) for r in rs)
    res[n] = {"samples": len(rs), "correct": c, "wellformed": st.mean(r["r_wellformed"] for r in rs)}
    print(n, len(rs), round(c, 4), round(res[n]["wellformed"], 3))
json.dump(res, open("drift-eval/results/sft2_sealed/correct.json", "w"), indent=1)
