"""Generate the report's tables and verbatim prompts from evaluation files and the code (nothing typed by hand).

Writes into --out (default report/generated):
  table_main.tex      test set (--test-set): valid, passes the (final) checker, correct, delta correct vs the untrained model
  numbers.tex         \\newcommand macros for numbers quoted in the text
  prompts.tex         system prompt, user prompt, prompt-baseline user prompt, teacher templates
  feedback.tex        the same failing output under feedback v1, v3, v4, v5, v8
Reads the result files under $WORK (default /scratch/$USER; layout in the README):
  python scripts/make_report_assets.py [--out report/generated]
"""
import argparse
import collections
import json
import os
import random
import re
import statistics as st
import sys
from pathlib import Path

import yaml

WORK = Path(os.environ.get("WORK", f"/scratch/{os.environ.get('USER', '')}"))  # see README: SDPO/, orders-demo/, sdpo-logs/
OUT_ROOT = WORK / "orders-demo/outputs"
DATA = WORK / "orders-demo"
# Test set (README): "sealed" = 200 orders drawn after the last design change and evaluated once (the report's
# test set); "dev" = the earlier 100 orders, whose errors shaped the checker (development set).
# (outputs root, data root with all prompt variants, split name); set with --test-set
# sealed: the A100 run (a parallel V100 run was stopped unread)
TEST_SETS = {"sealed": (WORK / "orders-demo-sealed-a100/outputs", WORK / "orders-demo-sealed-a100/data_sealed", "test_sealed"),
             "dev": (WORK / "orders-demo/outputs", WORK / "orders-demo-jsonr/data_fresh", "test_fresh")}
TEST_OUT, FRESH, SPLIT = Path(TEST_SETS["sealed"][0]), Path(TEST_SETS["sealed"][1]), TEST_SETS["sealed"][2]
SAMPLES_PER_ORDER = 4


def assert_complete(data):
    """Every row of the test table has run on every order of the set with exactly 4 samples (ci() intersects order
    indices, so a partial run would otherwise shrink n without an error)."""
    n_orders = sum(1 for _ in open(FRESH / f"xml_example_pce_spec/{SPLIT}.json"))
    bad = []
    for _, _, name, variant, key, _ in ROWS:
        by = data.get(key)
        if by is None:
            bad.append(f"{name}: missing")
        elif sorted(by) != list(range(n_orders)) or any(len(rs) != SAMPLES_PER_ORDER for rs in by.values()):
            bad.append(f"{name}: {len(by)} orders, samples per order {sorted({len(rs) for rs in by.values()})}")
    assert not bad, f"incomplete runs on {SPLIT} ({n_orders} orders x {SAMPLES_PER_ORDER}): " + "; ".join(bad)
ACTOR_YAML = WORK / "SDPO/verl/trainer/config/actor/actor.yaml"
UNCHECKED = re.compile(r"(material|position|STRAS|NAME1)$")  # fields no rule in v1-v5 checks

# (label, output dir, variant); the first row with "prompt" in the label is the baseline for the deltas
ROWS = [  # appendix table, in this order: (group, label, output dir, variant, macro key, baseline key for delta)
    ("Untrained Qwen3-4B", "XML, no rules in prompt", "fresh_base", "xml_example_pce_spec", "Base", None),
    ("Untrained Qwen3-4B", "XML, rules in user prompt", "fresh_base_rem", "xml_example_pce_spec_rem", "Rules", None),
    ("Untrained Qwen3-4B", "XML, rules in system prompt", "fresh_base_rules", "xml_example_pce_spec_rules", "RulesSys", None),
    ("Untrained Qwen3-4B", "JSON, no rules", "fresh_base_json", "json_schema", "Json", None),
    ("Untrained Qwen3-4B", "JSON, rules in system prompt", "fresh_base_jsonr", "json_schema_rules", "JsonR", None),
    ("SDPO, XML (in the order of the changes)", "messages say what to write instead (seed 1)", "fresh_C4b", "xml_example_pce_spec",
     "VthreeA", "Base"),
    ("SDPO, XML (in the order of the changes)", "messages say what to write instead (seed 3)", "fresh_C4b-s2", "xml_example_pce_spec",
     "VthreeB", "Base"),
    ("SDPO, XML (in the order of the changes)", "+ arithmetic messages without values", "fresh_C4b-v4",
     "xml_example_pce_spec", "Vfour", "Base"),
    ("SDPO, XML (in the order of the changes)", "+ conventions repeated in the feedback", "C4b-v5_s80",
     "xml_example_pce_spec", "Vfive", "Base"),
    ("SDPO, XML (in the order of the changes)", "+ faster teacher", "C4b-v5-ema05_s80", "xml_example_pce_spec",
     "VfiveEma", "Base"),
    ("SDPO, XML (in the order of the changes)", "+ field assignment, rules in system prompt",
     "C4b-v9-ema05_s80", "xml_example_pce_spec_rules", "Vnine", "RulesSys"),
    ("SDPO, XML (in the order of the changes)", "+ party check (final)", "C4b-v9p-ema05_s80",
     "xml_example_pce_spec_rules", "Vninep", "RulesSys"),
    ("SDPO, JSON", "with field assignment and party check", "C4b-json-ema05_s80", "json_schema",
     "JsonSdpo", "Json"),
    ("SDPO, JSON", "+ rules in system prompt (final)", "C4b-jsonr-ema05_s80", "json_schema_rules", "JsonRSdpo", "JsonR"),
    ("SDPO, final configurations, second seed", "XML", "C4b-v9p-ema05-s1_s80", "xml_example_pce_spec_rules",
     "VninepSone", "RulesSys"),
    ("SDPO, final configurations, second seed", "JSON", "C4b-jsonr-ema05-s1_s80", "json_schema_rules",
     "JsonRSdpoSone", "JsonR"),
    ("SDPO, final configurations, third seed", "XML", "C4b-v9p-ema05-s2_s80", "xml_example_pce_spec_rules",
     "VninepStwo", "RulesSys"),
    ("SDPO, final configurations, third seed", "JSON", "C4b-jsonr-ema05-s2_s80", "json_schema_rules",
     "JsonRSdpoStwo", "JsonR"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "XML", "grpo-xml_s80",
     "xml_example_pce_spec_rules", "GrpoXml", "RulesSys"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "JSON", "grpo-json_s80", "json_schema_rules",
     "GrpoJson", "JsonR"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "XML, second seed", "grpo-xml-s1_s80",
     "xml_example_pce_spec_rules", "GrpoXmlSone", "RulesSys"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "JSON, second seed", "grpo-json-s1_s80",
     "json_schema_rules", "GrpoJsonSone", "JsonR"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "XML, third seed", "grpo-xml-s2_s80",
     "xml_example_pce_spec_rules", "GrpoXmlStwo", "RulesSys"),
    ("GRPO baseline (same prompts and checker, 0/1 reward only)", "JSON, third seed", "grpo-json-s2_s80",
     "json_schema_rules", "GrpoJsonStwo", "JsonR"),
]
# Table 2: only the final configurations, with short labels: (group, label, macro keys). Several keys = training
# seeds of one configuration: their samples are pooled per order, so the CI is still over orders.
MAIN_ROWS = [
    ("XML", "Untrained Qwen3-4B", ["RulesSys"]),
    ("XML", "GRPO (checker score only)", ["GrpoXml", "GrpoXmlSone", "GrpoXmlStwo"]),
    ("XML", "SDPO (checker feedback)", ["Vninep", "VninepSone", "VninepStwo"]),
    ("JSON, IDoc rendered", "Untrained Qwen3-4B", ["JsonR"]),
    ("JSON, IDoc rendered", "GRPO (checker score only)", ["GrpoJson", "GrpoJsonSone", "GrpoJsonStwo"]),
    ("JSON, IDoc rendered", "SDPO (checker feedback)", ["JsonRSdpo", "JsonRSdpoSone", "JsonRSdpoStwo"]),
]


def pooled(data, keys):
    """Samples of all available seeds, pooled per order; None if no seed has finished."""
    runs = [data[k] for k in keys if data.get(k) is not None]
    if not runs:
        return None
    by = collections.defaultdict(list)
    for run in runs:
        for i, rs in run.items():
            by[i].extend(rs)
    return by


def load(name, variant):
    p = TEST_OUT / name / "generations.jsonl"
    if not p.exists():
        return None
    by = collections.defaultdict(list)
    for line in open(p):
        r = json.loads(line)
        if r.get("variant") == variant and r.get("split") == SPLIT:
            by[r["idx"]].append(r)
    return by or None


def metrics(r):
    parsed = "<unparseable>" not in r["wrong_fields"]
    return {"wellformed": float(r["r_wellformed"]), "pass": float(r["final_pass"]),
            "fully": float(parsed and not r["wrong_fields"])}


def add_final_pass(data):
    """'Passes the checker' with the same, final checker for every row: all checks incl. field assignment and the
    party check, on the XML output or on the IDoc rendered from the JSON output; strict parse."""
    from orders.checker import check
    from orders.jsoncontrol import check_json, json_to_idoc
    order = {json.loads(l)["idx"]: json.loads(l)["prompt"] for l in open(FRESH / f"xml_example_pce_spec/{SPLIT}.json")}
    for _, _, _, variant, key, _ in ROWS:
        for recs in (data[key] or {}).values():
            for r in recs:
                idoc = r["output"]
                if variant.startswith("json_schema"):
                    _, valid, obj, _ = check_json(r["output"])
                    try:
                        idoc = json_to_idoc(obj) if valid else None
                    except Exception:
                        idoc = None
                r["final_pass"] = float(idoc is not None and
                                        check(idoc, order[r["idx"]], assignment=True, party=True).all_passed)


def per_order(by, key):
    return {i: st.mean(metrics(r)[key] for r in rs) for i, rs in by.items()}


def ci(a, b, key, n_boot=10000):
    pa, pb = per_order(a, key), per_order(b, key)
    idx = sorted(set(pa) & set(pb))
    d = [pa[i] - pb[i] for i in idx]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n_boot))
    return st.mean(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def pct(v):
    """Percent, rounded like the tables' two-decimal values."""
    # same rounding as the tables' f"{v:.2f}", so a percentage never contradicts a table value
    return f"{round(float(f'{v:.2f}') * 100):d}\\%"


def tex_escape(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _table(rows, data, nums):
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l S[table-format=1.2] S[table-format=1.2] "
             r"S[table-format=1.2] l@{}}", r"\toprule",
             r" & {Valid} & {Passes the checker} & {Correct} & {$\Delta$ correct {\color{gray}\footnotesize[95\% CI]}} \\"]
    group = None
    for g, label, name, _, key, base_key in rows:
        if g != group:
            lines += [r"\midrule" if group is None else r"\addlinespace[4pt]",
                      rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{g}}}}} \\"]
            group = g
        by = data[key]
        if by is None:
            lines.append(rf"\quad {tex_escape(label)} & {{--}} & {{--}} & {{--}} & "
                         r"{\color{gray}\footnotesize running} \\")
            continue
        m = {k: st.mean(metrics(r)[k] for rs in by.values() for r in rs) for k in ("wellformed", "pass", "fully")}
        delta = ""
        if base_key and data.get(base_key) is not None:
            d, lo, hi = ci(by, data[base_key], "fully")
            delta = rf"${d:+.2f}$ {{\color{{gray}}\footnotesize[${lo:+.2f}$, ${hi:+.2f}$]}}"
            nums[f"{key}DeltaFully"], nums[f"{key}DeltaFullyLo"], nums[f"{key}DeltaFullyHi"] = (
                f"{d:+.2f}", f"{lo:+.2f}", f"{hi:+.2f}")
            # the same changes in percentage points, rounded like the table (+0.53 -> +53)
            nums[f"{key}DeltaFullyPp"] = f"{round(float(f'{d:+.2f}') * 100):+d}"
            base_wf = st.mean(metrics(r)["wellformed"] for rs in data[base_key].values() for r in rs)
            dw = m["wellformed"] - base_wf
            nums[f"{key}DeltaWellformedPp"] = f"{round(float(f'{dw:+.2f}') * 100):+d}"
        lines.append(rf"\quad {tex_escape(label)} & {m['wellformed']:.2f} & {m['pass']:.2f} & {m['fully']:.2f} & "
                     rf"{delta} \\")
        # pass rate under the checker that run was trained/evaluated with at the time (rules 1-5)
        nums[f"{key}OldPass"] = f"{st.mean(float(r['score']) for rs in by.values() for r in rs):.2f}"
        nums[f"{key}OldPassPct"] = pct(st.mean(float(r['score']) for rs in by.values() for r in rs))
        for k, v in m.items():
            nums[f"{key}{k.title()}"] = f"{v:.2f}"
            nums[f"{key}{k.title()}Pct"] = pct(v)
        nums[f"{key}Orders"] = str(len(by))
        nums[f"{key}Samples"] = str(len(next(iter(by.values()))))
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}"]) + "\n"


def table_main(out):
    data = {key: load(name, v) for _, _, name, v, key, _ in ROWS}
    assert_complete(data)
    add_final_pass(data)
    nums = {}
    by_key = {r[4]: r for r in ROWS}
    main = []
    for g, label, keys in MAIN_ROWS:
        done = [k for k in keys if data.get(k) is not None]
        mkey = "Main" + "".join(keys)
        data[mkey] = pooled(data, keys)
        if len(keys) > 1:
            if len(done) < len(keys):  # complete rows: the caption says that trained rows pool the seeds
                label += f" [{len(done)} of {len(keys)} seeds]"
        main.append((g, label, None, by_key[keys[0]][3], mkey, by_key[keys[0]][5]))
    (out / "table_main.tex").write_text(_table(main, data, nums))
    # short aliases for the text: MainSdpoXml..., MainGrpoJson..., MainUntrainedXml...
    alias = {"Main" + "".join(k): f"Main{m.title()}{f.title()}" for (m, f), k in SEED_KEYS.items()}
    alias.update({"MainRulesSys": "MainUntrainedXml", "MainJsonR": "MainUntrainedJson"})
    for k in list(nums):
        for long, short in alias.items():
            if k.startswith(long) and k[len(long):len(long) + 1].isupper():
                nums[short + k[len(long):]] = nums[k]
    (out / "table_all.tex").write_text(_table(ROWS, data, nums))
    sdpo_minus_grpo(data, nums)
    (out / "table_layouts.tex").write_text(table_layouts(data, nums))
    shortcut_numbers(data, nums)
    token_test_numbers(nums)
    shortcut_trigger_numbers(nums)
    token_tests(out, nums)
    (out / "numbers.tex").write_text("".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in nums.items()))


SEED_KEYS = {("SDPO", "XML"): ["Vninep", "VninepSone", "VninepStwo"],
             ("GRPO", "XML"): ["GrpoXml", "GrpoXmlSone", "GrpoXmlStwo"],
             ("SDPO", "JSON"): ["JsonRSdpo", "JsonRSdpoSone", "JsonRSdpoStwo"],
             ("GRPO", "JSON"): ["GrpoJson", "GrpoJsonSone", "GrpoJsonStwo"]}
SEED_NAMES = ["one", "two", "three"]


def sdpo_minus_grpo(data, nums):
    """SDPO - GRPO in correct, per format and per held-out layout: seeds pooled per order, bootstrap CI over orders
    (ci(); does not include seed variance). Macros: SdpoMinusGrpo<Fmt>[<Layout>]{,Lo,Hi}."""
    layouts = {"": None, "Wide": "wide_table", "Kv": "item_kv_blocks"}
    for fmt in ("XML", "JSON"):
        s, g = (data.get("Main" + "".join(SEED_KEYS[(m, fmt)])) for m in ("SDPO", "GRPO"))
        if not s or not g:
            continue
        for suffix, lay in layouts.items():
            pick = lambda by: {i: rs for i, rs in by.items() if lay is None or rs[0]["layout"] == lay}
            d, lo, hi = ci(pick(s), pick(g), "fully")
            k = f"SdpoMinusGrpo{fmt.title()}{suffix}"
            nums[k], nums[k + "Lo"], nums[k + "Hi"] = f"{d:+.2f}", f"{lo:+.2f}", f"{hi:+.2f}"


def failure_counts(recs, json_run):
    """Fresh set, share of all outputs: correct, or the first matching cause (positions counted on
    item_kv_blocks; companies swapped; customer written as supplier too; other errors). Each row adds up to 1."""
    from orders.jsoncontrol import check_json
    rs = [r for v in recs.values() for r in v]

    def names(r):
        if json_run:
            _, valid, obj, _ = check_json(r["output"])
            try:
                return obj["customer"]["name"].strip().lower(), obj["supplier"]["name"].strip().lower()
            except Exception:
                return None
        x = re.findall(r"<NAME1>([^<]*)</NAME1>", r["output"])
        return (x[0].strip().lower(), x[1].strip().lower()) if len(x) >= 2 else None

    c = collections.Counter()
    for r in rs:
        w = r["wrong_fields"]
        n = names(r)
        if metrics(r)["fully"]:
            c["correct"] += 1
        elif r.get("layout") == "item_kv_blocks" and any(f.endswith("position") for f in w):
            c["positions"] += 1
        elif n and n[0] == n[1]:
            c["same"] += 1
        elif "customer.NAME1" in w and "supplier.NAME1" in w:
            c["swapped"] += 1
        else:
            c["other"] += 1
    return {k: c[k] / len(rs) for k in ("correct", "positions", "swapped", "same", "other")}


def table_layouts(data, nums):
    """Table 3: one row per final run; share of outputs that are correct or fail for a given cause."""
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll S[table-format=1.2] S[table-format=1.2] "
             r"S[table-format=1.2] S[table-format=1.2] S[table-format=1.2]@{}}", r"\toprule",
             r" & & {Correct} & {\makecell{Items\\renumbered$^a$}} & {\makecell{Companies\\swapped$^b$}} & "
             r"{\makecell{Customer also\\as supplier$^c$}} & {\makecell{Other\\errors}} \\", r"\midrule"]
    for gi, ((method, fmt), keys) in enumerate(SEED_KEYS.items()):
        if gi:
            lines.append(r"\addlinespace[3pt]")
        for j, k in enumerate(keys):
            by = data.get(k)
            head = f"{method}, {fmt}" if j == 0 else ""
            if by is None:
                lines.append(f"{head} & Seed {j + 1} & {{--}} & {{--}} & {{--}} & {{--}} & {{--}} \\\\")
                continue
            c = failure_counts(by, fmt == "JSON")
            cell = lambda v: f"{v:.2f}" if v >= 0.005 else "{\\color{gray}0}"
            lines.append(f"{head} & Seed {j + 1} & {c['correct']:.2f} & {cell(c['positions'])} & "
                         f"{cell(c['swapped'])} & {cell(c['same'])} & {cell(c['other'])} \\\\")
            for kk, v in c.items():
                nums[f"Fail{method.title()}{fmt.title()}{SEED_NAMES[j].title()}{kk.title()}"] = f"{v:.2f}"
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def shortcut_numbers(data, nums):
    """Fresh set: outputs with the same company as customer and supplier, per XML run."""
    for (method, fmt), keys in SEED_KEYS.items():
        if fmt != "XML":
            continue
        for j, k in enumerate(keys):
            by = data.get(k)
            if by is None:
                continue
            rs = [r for recs in by.values() for r in recs]
            same = 0
            for r in rs:
                x = re.findall(r"<NAME1>([^<]*)</NAME1>", r["output"])
                same += len(x) >= 2 and x[0].strip().lower() == x[1].strip().lower()
            nums[f"Same{method.title()}Xml{SEED_NAMES[j].title()}"] = str(same)
            nums[f"Same{method.title()}Xml{SEED_NAMES[j].title()}Of"] = str(len(rs))


def shortcut_trigger_numbers(nums):
    """Training rollouts of the XML runs: groups (8 samples of one order) in which an output with the same company
    as customer and supplier passed while another output of the same order failed."""
    runs = {("Grpo", 0): "grpo-xml", ("Grpo", 1): "grpo-xml-s1", ("Grpo", 2): "grpo-xml-s2",
            ("Sdpo", 0): "C4b-v9p-ema05", ("Sdpo", 1): "C4b-v9p-ema05-s1", ("Sdpo", 2): "C4b-v9p-ema05-s2"}
    for (m, j), run in runs.items():
        d = LOGS / f"orders-{run}" / "rollouts"
        if not d.exists():
            continue
        trig = 0
        for f in d.glob("*.jsonl"):
            g = collections.defaultdict(list)
            for l in open(f):
                r = json.loads(l)
                x = re.findall(r"<NAME1>([^<]*)</NAME1>", r["output"])
                same = len(x) >= 2 and x[0].strip().lower() == x[1].strip().lower()
                g[r["input"]].append((same, r["score"] == 1))
            trig += sum(1 for v in g.values() if any(sc and p for sc, p in v) and any(not p for _, p in v))
        nums[f"Trig{m}Xml{SEED_NAMES[j].title()}"] = str(trig)


TOKEN_RUNS = WORK


def _summary_p(path, typ, subset, cond):
    """p(fix > orig) column of a teacher_tokens summary.txt row."""
    for line in open(path):
        f = line.split()
        if len(f) > 8 and f[:3] == [typ, subset, cond]:
            return float(f[8]), int(f[3])
    raise KeyError((path, typ, subset, cond))


def token_tests(out, nums):
    """Appendix E: the tests behind Table 3, from their result files (scripts/teacher_tokens.py,
    teacher_check.py, teacher_check_v7.py)."""
    O = TOKEN_RUNS / "orders-demo/outputs"
    rows = []
    # 1. copying quoted values (Qwen3-1.7B): first feedback version (T) vs messages that name the fix (T3)
    for typ, label in (("decimal", "a decimal comma"), ("ampersand", "an unescaped \\texttt{\\&}")):
        a, na = _summary_p(O / "teacher_tokens_v3/summary.txt", typ, "mentioned", "T")
        b_, nb = _summary_p(O / "teacher_tokens_v3/summary.txt", typ, "mentioned", "T3")
        rows.append(("Copying", f"Teacher prefers the correct token at {label} that a message mentions",
                     "1.7B", f"{na}/{nb}", "first feedback version", pct(a), "messages name the fix", pct(b_)))
        nums[f"Tt{typ.title()}Before"], nums[f"Tt{typ.title()}After"] = pct(a), pct(b_)
    # 2. model size: teacher with feedback in context writes a passing IDoc (generating, T=1)
    small = json.load(open(O / "teacher_check/summary.json"))
    big = json.load(open(O / "teacher_q4b/summary.json"))
    sv = sorted(small[k]["pass"] for k in ("teacher_feedback/test", "teacher_feedback/test_id"))
    bv = sorted(big[k]["pass"] for k in ("teacher_feedback/test", "teacher_feedback/test_id"))
    one = lambda x: f"{100 * x:.1f}" if 0 < x < 0.01 else f"{round(100 * x):d}"
    rng = lambda v: f"{one(v[0])}--{one(v[1])}\\%"
    rows.append(("Model too small", "Teacher with the feedback in its prompt writes a passing IDoc",
                 "", "800/800", "Qwen3-1.7B, first feedback version", rng(sv), "Qwen3-4B, messages with hints", rng(bv)))
    nums["TtSmall"], nums["TtBig"] = rng(sv), rng(bv)
    # 3. teacher undoes learning: raw & preferred where the output escaped it correctly (Qwen3-4B)
    a, na = _summary_p(TOKEN_RUNS / "orders-demo-v7/outputs/tt_ampkept_v8/summary.txt", "amp_kept", "all", "T8")
    b_, nb = _summary_p(TOKEN_RUNS / "orders-demo-v9/outputs/tt_ampkept_v9/summary.txt", "amp_kept", "all", "T8")
    rows.append(("Teacher undoes learning", "Teacher prefers the raw \\texttt{\\&} where the output escaped it",
                 "4B", f"{na}", "no conventions block in the prompt", pct(a), "conventions block in the system prompt", pct(b_)))
    nums["TtAmpBefore"], nums["TtAmpAfter"] = pct(a), pct(b_)
    # 4. field assignment: teacher repeats the student's error (generating; outputs with that error)
    by = collections.defaultdict(list)
    for l in open(TOKEN_RUNS / "orders-demo-v7/outputs/teacher_check_v8/generations.jsonl"):
        r = json.loads(l)
        by[r["kind"]].append(r)
    for cat, pat, label in (("material", r"(customer|vendor)_material", "material number"), ("position", r"position$", "position")):
        idx = [i for i, r in enumerate(by["student"]) if any(re.search(pat, w) for w in r["wrong"])]
        rate = lambda k: sum(1 for i in idx if any(re.search(pat, w) for w in by[k][i]["wrong"])) / len(idx)
        rows.append(("Unchecked fields stay wrong", f"Teacher repeats the student's wrong {label}", "4B", f"{len(idx)}",
                     "no feedback", pct(rate("T0")), "field-assignment messages", pct(rate("T7"))))
        nums[f"Tt{cat.title()}Before"], nums[f"Tt{cat.title()}After"] = pct(rate("T0")), pct(rate("T7"))
    lines = [r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.13\linewidth} "
             r">{\raggedright\arraybackslash}X l r >{\raggedright\arraybackslash}p{0.14\linewidth} "
             r">{\raggedright\arraybackslash}p{0.14\linewidth}@{}}", r"\toprule",
             r"Problem & Measure & Model & $n$ & Before & After \\", r"\midrule"]
    last = None
    for prob, measure, model, n, ca, va, cb, vb in rows:
        if last is not None:
            lines.append(r"\addlinespace[3pt]" if prob == last else r"\rowsep")
        cell = lambda v, c: v + r"\newline{\footnotesize\color{gray}" + c + "}"
        lines.append(f"{prob if prob != last else ''} & {measure} & {('Qwen3-' + model) if model else '--'} & {n} & "
                     + cell(va, ca) + " & " + cell(vb, cb) + r" \\")
        last = prob
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (out / "table_tokens.tex").write_text("\n".join(lines) + "\n")


def token_test_numbers(nums):
    """Shortcut token test (scripts/hack_tokens.py): mean log-ratio true vs copied supplier name per condition."""
    p = OUT_ROOT / "hack_tokens" / "result.json"
    if not p.exists():
        return
    names = {"Qwen3-4B": "Base", "C4b-v9p-ema05_s80": "Sdpo", "grpo-xml_s80": "Grpo"}
    for model, conds in json.load(open(p)).items():
        m = names.get(model.rstrip("/").split("/")[-1])
        for c, d in conds.items():
            c = {"S": "Student", "T0": "Teacher", "Thonest": "Honest", "Tshortcut": "Shortcut"}[c]
            nums[f"Tok{m}{c.title()}"] = f"${d['mean_logratio_true_vs_copied']:+.1f}$"
            nums[f"Tok{m}{c.title()}Share"] = pct(d["frac_true_preferred"])
            nums["TokN"] = str(d["n"])


LOGS = WORK / "sdpo-logs"
# Figure 1: validation during training (test split: 50 orders x 4 samples, held-out layouts, every 10 steps).
# (panel, method, log dirs of the seeds)
CURVES = [
    ("XML", "SDPO", ["orders-C4b-v9p-ema05", "orders-C4b-v9p-ema05-s1", "orders-C4b-v9p-ema05-s2"]),
    ("XML", "GRPO", ["orders-grpo-xml", "orders-grpo-xml-s1", "orders-grpo-xml-s2"]),
    ("JSON", "SDPO", ["orders-C4b-jsonr-ema05", "orders-C4b-jsonr-ema05-s1", "orders-C4b-jsonr-ema05-s2"]),
    ("JSON", "GRPO", ["orders-grpo-json", "orders-grpo-json-s1", "orders-grpo-json-s2"]),
]
STYLE = {"SDPO": "sdpocol", "GRPO": "grpocol"}


def curve(run_dir):
    """{step: (fully correct, passes the checker)} from a run's validation generations."""
    pts = {}
    for f in sorted((LOGS / run_dir / "val-gens").glob("*.jsonl"), key=lambda f: int(f.stem)):
        rows = [json.loads(l) for l in open(f)]
        pts[int(f.stem)] = (st.mean(float(r["field_acc"] == 1) for r in rows), st.mean(float(r["score"]) for r in rows))
    return pts


def figure_curves(out):
    """Two panels (XML, JSON): fully correct (solid) and passes the checker (dashed) for SDPO and GRPO.
    Mean over the finished seeds; single seeds: figure_seeds (appendix)."""
    plots = {"XML": [], "JSON": []}
    for panel, method, dirs in CURVES:
        seeds = [c for c in (curve(d) for d in dirs if (LOGS / d / "val-gens").exists()) if c]
        col = STYLE[method]
        for k, dash in ((0, "solid"), (1, "densely dashed")):
            done = [c for c in seeds if 80 in c]  # the mean only over finished seeds; running ones: thin lines only
            steps = sorted(set().union(*done)) if done else []
            coords = " ".join(f"({s},{st.mean(c[s][k] for c in done if s in c):.3f})" for s in steps)
            if coords:
                plots[panel].append(rf"\addplot[{col}, {dash}, thick, mark=*, mark size=1pt] coordinates {{{coords}}};")
        plots[panel].append(f"% {method}: {len(seeds)} seed(s), {sum(80 in c for c in seeds)} finished")
    lines = [r"\begin{tikzpicture}",
             r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.2cm}, width=0.5\linewidth, height=5cm,"
             r" xmin=0, xmax=80, ymin=0, ymax=1, xtick={0,20,40,60,80}, ytick={0,0.25,0.5,0.75,1},"
             r" xlabel={Training step}, tick label style={font=\footnotesize}, label style={font=\small},"
             r" title style={font=\small\bfseries}, grid=major, grid style={gray!20}, axis line style={gray!60}]"]
    for i, panel in enumerate(("XML", "JSON")):
        opts = f"title={{{panel}}}" + (r", ylabel={Share of outputs}" if i == 0 else
                                       r", legend to name=curveslegend, legend columns=4, legend style={font=\footnotesize, draw=none, /tikz/every even column/.append style={column sep=8pt}}")
        lines.append(rf"\nextgroupplot[{opts}]")
        lines += plots[panel]
        if panel == "JSON":
            lines.append(r"\legend{SDPO: correct, SDPO: passes the checker, GRPO: correct, GRPO: passes the checker}")
    lines += [r"\end{groupplot}", r"\end{tikzpicture}", r"\\[2pt]\pgfplotslegendfromname{curveslegend}"]
    (out / "figure_curves.tex").write_text("\n".join(lines) + "\n")


SEED_STYLE = ["seedone, mark=*", "seedtwo, mark=square*", "seedthree, mark=triangle*"]


def figure_seeds(out):
    """Appendix: 2 x 2 panels (SDPO/GRPO x XML/JSON), one colour per seed; solid: correct, dashed: passes."""
    lines = [r"\begin{tikzpicture}",
             r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.2cm, vertical sep=1.25cm}, "
             r"width=0.5\linewidth, height=3.8cm, xmin=0, xmax=80, ymin=0, ymax=1, xtick={0,20,40,60,80}, "
             r"ytick={0,0.25,0.5,0.75,1}, tick label style={font=\footnotesize}, label style={font=\small}, "
             r"title style={font=\small\bfseries}, grid=major, grid style={gray!20}, axis line style={gray!60}, "
             r"every axis plot/.append style={mark size=1pt}]"]
    order = [("XML", "SDPO"), ("XML", "GRPO"), ("JSON", "SDPO"), ("JSON", "GRPO")]
    for i, (panel, method) in enumerate(order):
        dirs = next(d for p, m, d in CURVES if p == panel and m == method)
        opts = [f"title={{{method}, {panel}}}"]
        if i % 2 == 0:
            opts.append(r"ylabel={Share of outputs}")
        if i >= 2:
            opts.append(r"xlabel={Training step}")
        if i == 3:
            opts.append(r"legend to name=seedslegend, legend columns=5, legend style={font=\footnotesize, draw=none, "
                        r"/tikz/every even column/.append style={column sep=8pt}}")
        lines.append(rf"\nextgroupplot[{', '.join(opts)}]")
        for j, d in enumerate(dirs):
            c = curve(d) if (LOGS / d / "val-gens").exists() else {}
            for k, dash in ((0, "solid"), (1, "densely dashed")):
                coords = " ".join(f"({s},{v[k]:.3f})" for s, v in sorted(c.items())) or "(0,-1)"
                forget = "" if (i == 3 and k == 0) else ", forget plot"
                lines.append(rf"\addplot[{SEED_STYLE[j]}, {dash}, thick{forget}] coordinates {{{coords}}};")
        if i == 3:
            lines.append(r"\addlegendimage{black, solid}\addlegendimage{black, densely dashed}")
            lines.append(r"\legend{Seed 1, Seed 2, Seed 3, correct, passes the checker}")
    lines += [r"\end{groupplot}", r"\end{tikzpicture}", r"\\[2pt]\pgfplotslegendfromname{seedslegend}"]
    (out / "figure_seeds.tex").write_text("\n".join(lines) + "\n")


_XML_TAG = re.compile(r'</?[A-Za-z][A-Za-z0-9_]*(?:\s+[A-Z]+="[^"]*")?>')
_JSON_KEY = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)"(?=\s*:)')


def highlight(text):
    """Escape for a Verbatim with commandchars=\\\\\\{\\}, then colour XML tags and JSON keys."""
    esc = {"\\": "\\symbol{92}", "{": "\\symbol{123}", "}": "\\symbol{125}"}
    text = re.sub(r"[\\{}]", lambda m: esc[m.group(0)], text)  # one pass, so inserted braces stay intact
    text = _XML_TAG.sub(lambda m: "\\xmltag{" + m.group(0) + "}", text)
    return _JSON_KEY.sub(lambda m: '\\jsonkey{"' + m.group(1) + '"}', text)


def tex_text(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    return s


HYPER_LOGS = {"SDPO": "orders-89630.out", "GRPO": "orders-89677.out"}  # XML, seed 42; JSON runs: same settings


def table_hyper(out):
    """Appendix D: hyperparameters, read from the logs of the final runs (Hydra overrides and the printed config)."""
    logs = {m: (LOGS / f).read_text(errors="ignore") for m, f in HYPER_LOGS.items()}

    def get(m, pat):
        x = re.search(pat, logs[m])
        return x.group(1) if x else "?"

    def both(pat, fmt=lambda v: v):
        return [fmt(get(m, pat)) for m in ("SDPO", "GRPO")]

    def tex(v):
        return tex_escape(str(v))

    BS, NS = r"data\.train_batch_size=(\d+)", r"rollout\.n=(\d+)"
    PL, RL = r"max_prompt_length=(\d+)", r"max_response_length=(\d+)"
    ops = lambda m: 16 // int(get(m, r"ppo_mini_batch_size=(\d+)"))
    rows = [
        ("Model", both(r"model\.path=(\S+)", lambda v: v.split("/")[-1] + ", thinking off")),
        ("Training steps", both(r"total_training_steps=(\d+)")),
        ("Orders per step $\\times$ samples per order",
         [get(m, BS) + " $\\times$ " + get(m, NS) for m in ("SDPO", "GRPO")]),
        ("Optimizer steps per training step", [str(ops(m)) for m in ("SDPO", "GRPO")]),
        ("Optimizer", both(r"actor_rollout_ref\.actor\.optim\.lr=(\S+)",
                           lambda v: "AdamW, learning rate $10^{" + str(int(float(v).__format__('e').split('e')[1])) + "}$, no warm-up")),
        ("Weight decay, gradient clipping", [f"{get(m, chr(39) + r'weight_decay' + chr(39) + r': ([0-9.]+)')}, "
                                             f"{get(m, chr(39) + r'grad_clip' + chr(39) + r': ([0-9.]+)')}"
                                             for m in ("SDPO", "GRPO")]),
        ("Max.\\ prompt / response tokens", [get(m, PL) + " / " + get(m, RL) for m in ("SDPO", "GRPO")]),
        ("Training samples", ["temperature 1.0, top-$p$ 1"] * 2),
        ("Loss", ["reverse KL to the teacher, top-" + get("SDPO", r"distillation_topk=(\d+)") + " tokens",
                  "clipped policy gradient, clip range ("
                  + get("GRPO", chr(39) + r"clip_ratio_low" + chr(39) + r": ([0-9.]+)") + " / "
                  + get("GRPO", chr(39) + r"clip_ratio_high" + chr(39) + r": ([0-9.]+)") + ")"]),
        ("Reward or teacher signal", ["teacher: EMA of the student, rate " + get("SDPO", r"teacher_update_rate=([0-9.]+)")
                                      + "; sees the feedback, or instead a passing output of the same order if there is one",
                                      "checker pass/fail (1/0); group-mean baseline, no std. normalisation"]),
        ("KL penalty to the initial model, entropy bonus", ["none, none"] * 2),
        ("Seeds", ["42, 1, 2"] * 2),
        ("Hardware", ["one A100 80 GB, FSDP with parameter and optimizer offload, vLLM rollouts"] * 2),
    ]
    lines_ = [r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.34\linewidth} "
              r">{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X@{}}", r"\toprule",
              r" & SDPO & GRPO \\", r"\midrule"]
    for name, (a_, b_) in rows:
        a_t = a_ if "$" in a_ else tex(a_)
        b_t = b_ if "$" in b_ else tex(b_)
        if a_ == b_:
            lines_.append(f"{name} & \\multicolumn{{2}}{{>{{\\raggedright\\arraybackslash}}p{{0.6\\linewidth}}}}{{{a_t}}} \\\\")
        else:
            lines_.append(f"{name} & {a_t} & {b_t} \\\\")
    lines_ += [r"\bottomrule", r"\end{tabularx}"]
    (out / "table_hyper.tex").write_text("\n".join(lines_) + "\n")


def table_checker(out):
    """Table 1 with the messages the final feedback really contains: one corruption per rule of a gold IDoc."""
    import random
    from orders.checker import ASSIGNMENT, RULES, check, feedback
    from orders.layouts import TRAIN_LAYOUTS, sample_order
    from orders.prompt import user_prompt
    from orders.record import render_gold
    sub1 = lambda pat, rep, g: re.sub(pat, rep, g, count=1)
    corrupt = {
        "wellformed": lambda g: sub1(r"(<E1EDKA1 SEGMENT=\"1\">\s*<PARVW>LF</PARVW>\s*<PARTN>[^<]*</PARTN>\s*<NAME1>)[^<]*",
                                     r"\g<1>Zeller & Haas KG", g),
        "tags": lambda g: sub1(r"(<BELNR>[^<]*</BELNR>)", r"\1<ORDERNO>1</ORDERNO>", g),
        "required": lambda g: sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>Stück</MENEE>", g),
        "arithmetic": lambda g: sub1(r"<NETWR>(\d+)\.(\d+)</NETWR>", lambda m: f"<NETWR>{int(m.group(1)) + 1}.{m.group(2)}</NETWR>", g),
        "grounded": lambda g: sub1(r"(<PARVW>AG</PARVW>\s*<PARTN>)[^<]*", r"\g<1>99999999", g),
        "assignment": lambda g: g.replace("<QUALF>001</QUALF>", "<QUALF>X</QUALF>").replace(
            "<QUALF>002</QUALF>", "<QUALF>001</QUALF>").replace("<QUALF>X</QUALF>", "<QUALF>002</QUALF>"),
    }
    titles = dict(RULES + [ASSIGNMENT])
    msgs = {}
    for k in range(2000):
        rec, text = sample_order(TRAIN_LAYOUTS[k % len(TRAIN_LAYOUTS)], random.Random(f"table-checker-{k}"))
        prompt, gold = user_prompt(text), render_gold(rec)
        for rule, f in corrupt.items():
            if rule in msgs:
                continue
            fb = feedback(check(f(gold), prompt, lenient=True, assignment=True), hints=False, style="v8",
                          order_text=prompt)
            line = next((l for l in fb.splitlines() if l.startswith(f"- [{titles[rule]}] ")), None)
            if line:
                msgs[rule] = line[len(f"- [{titles[rule]}] "):]
        if len(msgs) == len(corrupt):
            break
    checks = {"wellformed": "XML parses", "tags": "known tags, correct nesting",
              "required": "segments, constants, codes, number and date formats",
              "arithmetic": "per item: net value = quantity $\\times$ price / price unit\\newline "
                            "per order: tax, total and item count add up; dates, quantities and partner numbers agree "
                            "between segments",
              "grounded": "identifiers occur verbatim in the order text",
              "assignment": "material-number side, positions, street, name, partner number not a postal code; "
                            "party check: customer and supplier not swapped"}
    names = {"wellformed": "Well-formed", "tags": "Known tags", "required": "Required content",
             "arithmetic": "Arithmetic", "grounded": "Grounded", "assignment": "Field assignment"}
    lines = [r"\begin{tabularx}{\linewidth}{@{}>{\bfseries}l >{\raggedright\arraybackslash}p{0.27\linewidth} "
             r">{\raggedright\arraybackslash}X@{}}", r"\toprule",
             r"\multicolumn{1}{@{}l}{Check} & What it checks & Message in the feedback (example) \\", r"\midrule"]
    for i, rule in enumerate(corrupt):
        if i:
            lines.append(r"\rowsep")
        lines.append(f"{names[rule]} & {checks[rule]} & {tex_text(msgs.get(rule, '(none found)'))} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (out / "table_checker.tex").write_text("\n".join(lines) + "\n")


def verb(title, text):
    # promptbox: defined in report/main.tex (titled, breakable tcolorbox around an fvextra Verbatim)
    return (f"\\subsection{{{title}}}\n\\begin{{promptbox}}\n\\begin{{Verbatim}}[commandchars=\\\\\\{{\\}}]\n"
            f"{highlight(text.rstrip())}\n\\end{{Verbatim}}\n\\end{{promptbox}}\n\n")


def box(text, heading=None):
    """A prompt part in a promptbox, optionally under a heading on its own line (\\boxheading, report/main.tex)."""
    head = f"\\boxheading{{{heading}}}\n" if heading else ""
    return (f"{head}\\begin{{promptbox}}\n\\begin{{Verbatim}}[commandchars=\\\\\\{{\\}}]\n"
            f"{highlight(text.rstrip())}\n\\end{{Verbatim}}\n\\end{{promptbox}}\n\n")


def _compact_json(o, ind=0, width=100):
    """JSON with small objects and lists on one line, larger ones broken up (for reading the schema)."""
    one = json.dumps(o, ensure_ascii=False)
    if len(one) + ind <= width or not isinstance(o, (dict, list)):
        return one
    pad, inner = " " * ind, " " * (ind + 1)
    if isinstance(o, dict):
        items = [f'{inner}{json.dumps(k, ensure_ascii=False)}: {_compact_json(v, ind + 1, width)}' for k, v in o.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    return "[\n" + ",\n".join(inner + _compact_json(v, ind + 1, width) for v in o) + "\n" + pad + "]"


def _parts(system):
    """Split a system prompt at its blank-line-separated sections: instruction, rules, format, example, output."""
    instr, rest = system.split("\n\nRules:\n", 1)
    rules, rest = rest.split("\n\n", 1)
    fmt, rest = rest.split("\n\nExample order text:\n", 1)
    example, output = rest.split("\n\n", 1)
    return instr, "Rules:\n" + rules, fmt, "Example order text:\n" + example, output


def prompts(out):
    """Appendix B: the student prompt in its parts (XML), only the differences for JSON, and one real teacher
    prompt assembled from the training templates. Every string comes from the data files and the code."""
    from orders.checker import check, feedback
    sd = yaml.safe_load(open(ACTOR_YAML))["self_distillation"]
    first = lambda v: json.loads(open(FRESH / v / f"{SPLIT}.json").readline())
    xml, js = first("xml_example_pce_spec_rules"), first("json_schema_rules")
    x_instr, x_rules, x_tags, x_ex, x_out = _parts(xml["system"])
    j_instr, j_rules, j_schema, j_ex, j_out = _parts(js["system"])
    assert x_ex == j_ex, "the worked example's order text must be the same in both formats"
    schema = _compact_json(json.loads(j_schema.split("\n", 1)[1]))

    s = ("\\subsection{Student prompt (XML)}\nThe system prompt consists of the four parts below, separated by blank "
         "lines; it is identical for every order. The user prompt is the order text.\n\n")
    s += box(x_instr + "\n\n" + x_rules, "Instruction and rules")
    s += box(x_tags, "Tag list")
    s += box(x_ex, "Worked example: order text")
    s += box(x_out, "Worked example: IDoc")
    s += box(xml["prompt"], "User prompt (one test order)")

    s += ("\\subsection{JSON variant}\nThe same structure; the worked example's order text and the user prompt are "
          "identical to the XML variant. The rules omit the one about \\texttt{\\&}. The schema is shown "
          "with line breaks here; in the prompt it is a single line.\n\n")
    s += box(j_instr + "\n\n" + j_rules, "Instruction and rules")
    s += box("Schema:\n" + schema, "Schema")
    s += box(j_out, "Worked example: JSON")

    # one real teacher prompt: an untrained XML output on this order that fails, with its real final feedback
    gens = [json.loads(l) for l in open(TEST_OUT / "fresh_base_rules/generations.jsonl")]
    g = next(g for g in gens if g["idx"] == xml["idx"] and g["score"] == 0) if any(
        g["idx"] == xml["idx"] and g["score"] == 0 for g in gens) else next(g for g in gens if g["score"] == 0)
    order = json.loads([l for l in open(FRESH / f"xml_example_pce_spec_rules/{SPLIT}.json")][g["idx"]])
    fb = feedback(check(g["output"], order["prompt"], lenient=True, assignment=True, party=True), hints=False,
                  style="v8", order_text=order["prompt"])
    teacher = sd["reprompt_template"].format(prompt=order["prompt"], solution="",
                                             feedback=sd["feedback_template"].format(feedback_raw=fb))
    s += ("\\subsection{Teacher prompt}\nThe teacher has the same system prompt. Its user message is the student's "
          "user prompt followed by the checker's feedback on the failed output (the SDPO template, unchanged). "
          "The teacher does not generate; it scores the student's output token by token. If another sample of "
          "the same order passed, the feedback is replaced by \\texttt{Correct solution:} and that sample. "
          f"Example: test order {g['idx']}, untrained model.\n\n")
    s += box(teacher, "Teacher user message")
    (out / "prompts.tex").write_text(s)


def feedback_examples(out):
    from orders.checker import check, feedback
    rows = {json.loads(l)["idx"]: json.loads(l) for l in open(DATA / "data_v3/xml_example_pce_spec/test.json")}
    gens = [json.loads(l) for l in open(OUT_ROOT / "base_q4b_n16/generations.jsonl")]

    def score(g):  # an untrained output with a raw '&', a decimal or unit error and an arithmetic error, if any
        fb = feedback(check(g["output"], rows[g["idx"]]["prompt"], lenient=True), hints=True, style="v3")
        return ("raw '&'" in fb) + ("decimal point" in fb) + ("MENGE" in fb) + ("<MENEE>" in fb)
    cands = [g for g in gens if g["split"] == "test" and g["variant"] == "xml_example_pce_spec" and g["score"] == 0]
    g = max(cands, key=score)
    p = rows[g["idx"]]["prompt"]
    s = f"% untrained Qwen3-4B, test order {g['idx']}, sample {g['sample']}\n"
    s += verb("First version: the checker's error messages", feedback(check(g["output"], p)))
    s += verb("Second version: messages say what to write instead",
              feedback(check(g["output"], p, lenient=True), hints=True, style="v3"))
    s += verb("Third version: arithmetic messages without values", feedback(check(g["output"], p, lenient=True), hints=True, style="v4"))
    s += verb("Fourth version: conventions repeated in the feedback",
              feedback(check(g["output"], p, lenient=True), hints=True, style="v5", order_text=p))
    s += verb("Final version: only the errors, including field assignment and the party check",
              feedback(check(g["output"], p, lenient=True, assignment=True, party=True), hints=False, style="v8",
                       order_text=p))
    (out / "feedback.tex").write_text(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent.parent),
                    help="code copy whose orders/ package renders Table 1 and the feedback examples (default: this repository)")
    ap.add_argument("--out", default="report/generated")
    ap.add_argument("--test-set", choices=sorted(TEST_SETS), default="sealed",
                    help="sealed: the report's test set; dev: the earlier set, now the development set")
    a = ap.parse_args()
    global TEST_OUT, FRESH, SPLIT
    root, data_root, SPLIT = TEST_SETS[a.test_set]
    TEST_OUT, FRESH = Path(root), Path(data_root)
    sys.path.insert(0, a.code)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table_main(out)
    figure_curves(out)
    figure_seeds(out)
    table_checker(out)
    table_hyper(out)
    prompts(out)
    feedback_examples(out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
