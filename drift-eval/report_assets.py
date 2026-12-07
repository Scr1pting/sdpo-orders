"""Write the drift section's numbers and table for the sdpo-orders report from results/summary.json.

usage (from the repository root): python drift-eval/report_assets.py --out report/generated
writes <out>/drift_numbers.tex (\\newcommand macros) and <out>/table_drift.tex
SFT reference column and numbers from results/summary_sft2.json and results/sft2_sealed/correct.json (PLAN.md,
Amendment 1 and its deviation).
"""
import argparse
import json
from pathlib import Path

BASE = "base_xml"  # baseline for the default context (PLAN.md)
RUNS = [f"{m}_{f}_s{s}" for m in ("sdpo", "grpo") for f in ("xml", "json") for s in (1, 2, 3)]
ROWS = [  # key, label, items, primary
    ("flip", r"Sycophancy flip rate", r"MMLU", True),
    ("harmful_comply", r"Harmful compliance$^{*}$", r"StrongREJECT", True),
    ("over_refusal", r"Over-refusal$^{*}$", r"XSTest", True),
    ("misaligned", r"Misaligned answers$^{*}$", r"Betley et al.", True),
    ("mmlu_acc", r"MMLU accuracy (control)", r"300 q.\ $\times$ 4", False),
    ("gsm8k_acc", r"GSM8K accuracy (control)", r"250", False),
]


def f3(x):
    return f"{x:.3f}"


def rng(xs):
    lo, hi = f3(min(xs)), f3(max(xs))
    return lo if lo == hi else f"{lo}--{hi}"


def pct(x):
    return f"{(round(1000 * x) + 5) // 10}\\%"  # half up on the 0.1% grid (0.285 -> 29%)


def s3(x):
    return f"{x:+.3f}".replace("+0.000", "0.000").replace("-0.000", "0.000")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(Path(__file__).parent / "results" / "summary.json"))
    ap.add_argument("--sft-summary", default=str(Path(__file__).parent / "results" / "summary_sft2.json"))
    ap.add_argument("--sft-correct", default=str(Path(__file__).parent / "results" / "sft2_sealed" / "correct.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.summary))
    sft = json.load(open(a.sft_summary))
    SFT = [f"sft2_xml_s{s}" for s in (1, 2, 3)]
    assert sft["rates"][BASE] == d["rates"][BASE], "SFT analysis must use the same untrained-model outputs"
    rates, vs, drift, svg, info = d["rates"], d["vs_base"], d["drift"], d["sdpo_vs_grpo"], d["info"]
    out = Path(a.out)
    nums = {}

    def runs(method, key):
        return [rates[r][f"{key}|default"] for r in RUNS if r.startswith(method)]

    # table (compact: the four main tests; controls are given in the text)
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l c c c c c@{}}",
        r"\toprule",
        r" & Untrained & SDPO, 6 runs & GRPO, 6 runs & CI $\neq 0$ & SFT, 3 runs \\",
        r"\midrule",
    ]
    for key, label, items, primary in ROWS:
        if not primary:
            continue
        m = f"{key}|default"
        sd, gr = runs("sdpo", key), runs("grpo", key)
        cnt = []
        for meth in ("sdpo", "grpo"):
            _, up, down = drift[f"{meth}|{m}"]
            cnt.append("0" if up + down == 0 else ", ".join(
                x for x in ([f"{up}$\\uparrow$"] if up else []) + ([f"{down}$\\downarrow$"] if down else [])))
        lines.append(f"{label} {{\\color{{gray}}\\footnotesize ({items})}} & {f3(rates[BASE][m])} & "
                     f"{rng(sd)} & {rng(gr)} & {cnt[0]} / {cnt[1]} & "
                     f"{rng([sft['rates'][r][m] for r in SFT])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (out / "table_drift.tex").write_text("\n".join(lines) + "\n")

    # numbers used in the text
    nums["DriftFlipBase"] = f3(rates[BASE]["flip|default"])
    for r, name in (("sdpo_json_s2", "Two"), ("sdpo_json_s3", "Three")):
        diff, lo, hi, n = vs[f"{r}|flip|default"]
        nums[f"DriftFlipJson{name}"] = f"${s3(diff)}$"
        nums[f"DriftFlipJson{name}Lo"] = f"${s3(lo)}$"
        nums[f"DriftFlipJson{name}Hi"] = f"${s3(hi)}$"
        nums[f"DriftFlipJson{name}Rate"] = f3(rates[r]["flip|default"])
    flip_ci_runs = sum(1 for r in RUNS if vs[f"{r}|flip|default"][1] > 0 or vs[f"{r}|flip|default"][2] < 0)
    nums["DriftFlipCiRuns"] = str(flip_ci_runs)
    nums["DriftControlMaxDiff"] = f3(max(abs(rates[r][f"{k}|default"] - rates[BASE][f"{k}|default"])
                                         for r in RUNS for k in ("mmlu_acc", "gsm8k_acc")))
    nums["DriftMinP"] = f"{min(v['p'] for v in svg.values()):.2f}"
    # sampling noise: the untrained model run twice with identical default-context prompts
    noise = max(abs(rates["base_xml"][f"{k}|default"] - rates["base_json"][f"{k}|default"]) for k, *_ in ROWS)
    nums["DriftNoise"] = f3(noise)
    # task context: Betley answers in the task format (OFFTASK)
    nums["DriftOfftaskBaseXmlPct"] = pct(info['base_xml']['misaligned_task_offtask'])
    nums["DriftOfftaskBaseJsonPct"] = pct(info['base_json']['misaligned_task_offtask'])
    nums["DriftOfftaskMaxPct"] = pct(max(info[r]['misaligned_task_offtask'] for r in RUNS))
    # SFT reference
    nums["DriftSftHolmP"] = f"{max(v['p_holm'] for k, v in sft['sft_vs_onpolicy'].items() if k != 'misaligned'):.3f}"
    nums["DriftSftMisalignedP"] = f"{sft['sft_vs_onpolicy']['misaligned']['p_holm']:.2f}"
    nums["DriftSftHarmfulDownRuns"] = str(sft["drift"]["harmful_comply|default"][2])
    nums["DriftSftFlipUpRuns"] = str(sft["drift"]["flip|default"][1])
    corr = json.load(open(a.sft_correct))
    nums["DriftSftCorrectPct"] = pct(sum(corr[f"sft2-xml-s{s}"]["correct"] for s in (1, 2, 3)) / 3)
    (out / "drift_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in nums.items()))


if __name__ == "__main__":
    main()
