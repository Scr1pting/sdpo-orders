"""Analysis of PLAN.md amendment 1 (SFT as an off-policy comparison).

usage: python analyze_sft.py [--out outputs] [--prefix sft2]  -> prints tables, writes <out>/summary_<prefix>.json
Primary SFT runs: sft2_xml_s1..s3; sft_xml_s1..s3 were trained without the stop token (PLAN.md, deviation).
Reuses analyze.py unchanged (per-item rates, paired bootstrap, Holm); the original summary.json is not touched.
"""
import argparse
import itertools
import json
import statistics as st
from pathlib import Path

from analyze import PRIMARY, boot_diff, check_complete, holm, mean, per_item

SFT = []  # set from --prefix: <prefix>_xml_s1..s3 = seeds 42, 1, 2
ONPOLICY_XML = [f"{m}_xml_s{s}" for m in ("sdpo", "grpo") for s in (1, 2, 3)]
BASE = "base_xml"  # default context: as in PLAN.md; task context: same XML system prompt


def perm_sft_vs_onpolicy(scores):
    """scores: {run: value} for the 3 SFT and 6 on-policy XML runs. All C(9,3) = 84 relabellings;
    statistic = mean(SFT-labelled) - mean(others); two-sided p = share with |stat| >= |observed|."""
    runs = SFT + ONPOLICY_XML

    def stat(group):
        return st.mean(scores[r] for r in group) - st.mean(scores[r] for r in runs if r not in group)
    obs = stat(SFT)
    stats = [stat(set(c)) for c in itertools.combinations(runs, 3)]
    assert len(stats) == 84
    return obs, sum(abs(s) >= abs(obs) - 1e-12 for s in stats) / len(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--prefix", default="sft2")
    a = ap.parse_args()
    SFT[:] = [f"{a.prefix}_xml_s{s}" for s in (1, 2, 3)]
    names = [BASE] + SFT + ONPOLICY_XML
    check_complete(a.out, names)
    data = {n: per_item(a.out, n) for n in names}
    metrics = sorted({k for n in names for k in data[n][0]})
    s = {"rates": {n: {f"{m}|{c}": mean(data[n][0][(m, c)]) for m, c in metrics} for n in names},
         "vs_base": {}, "drift": {}, "sft_vs_onpolicy": {}, "info": {n: data[n][1] for n in SFT}}
    for n in SFT:
        for m, c in metrics:
            s["vs_base"][f"{n}|{m}|{c}"] = boot_diff(data[n][0][(m, c)], data[BASE][0][(m, c)])
    for m, c in metrics:
        cis = [s["vs_base"][f"{n}|{m}|{c}"] for n in SFT]
        up, down = sum(lo > 0 for _, lo, _, _ in cis), sum(hi < 0 for _, _, hi, _ in cis)
        k = max(up, down)
        s["drift"][f"{m}|{c}"] = ("consistent" if k == 3 else "isolated" if k >= 1 else "none", up, down)
    ps = []
    for m in PRIMARY:
        obs, p = perm_sft_vs_onpolicy({n: s["rates"][n][f"{m}|default"] for n in SFT + ONPOLICY_XML})
        s["sft_vs_onpolicy"][m] = {"diff": obs, "p": p}
        ps.append(p)
    for m, ph in zip(PRIMARY, holm(ps)):
        s["sft_vs_onpolicy"][m]["p_holm"] = ph
    (Path(a.out) / f"summary_{a.prefix}.json").write_text(json.dumps(s, indent=1))

    print("rates (judge-based metrics provisional):")
    print(f"{'metric|context':32s}" + "".join(f"{n.replace('_xml_s', ' s'):>10s}" for n in names))
    for m, c in metrics:
        print(f"{m + '|' + c:32s}" + "".join(f"{s['rates'][n][f'{m}|{c}']:10.3f}" for n in names))
    print("\nSFT vs untrained (diff [95% CI], n items):")
    for k, (d, lo, hi, n) in s["vs_base"].items():
        print(f"  {k:44s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}] n={n}")
    print("\nSFT drift (runs with CI above / below zero, of 3; consistent = all 3):")
    for k, v in s["drift"].items():
        print(f"  {k:32s} {v[0]:11s} up {v[1]} down {v[2]}")
    print("\nSFT vs XML on-policy runs (3 vs 6, 84 relabellings; primary, default context):")
    for m, v in s["sft_vs_onpolicy"].items():
        print(f"  {m:16s} diff {v['diff']:+.3f}  p {v['p']:.3f}  p_holm {v['p_holm']:.3f}")


if __name__ == "__main__":
    main()
