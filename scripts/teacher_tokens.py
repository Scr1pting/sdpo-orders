"""Token-level SDPO signal at known error positions.

SDPO trains on A_t = log pi(y_t | x, f, y_<t) - log pi(y_t | x, y_<t): the teacher (same model, prompt
plus checker feedback f) re-scores the student's own tokens. This script asks: at the first token
where a known error in an untrained-model output differs from its correction, does the teacher put
less mass on the wrong token and more on the fix than the student does?

Error types (in base xml_example outputs; cap per type, round-robin over orders):
  unit           <MENEE>X</MENEE>, X not in {PCE, MTR, KGM}; fix = gold MENEE of the same item
  decimal        ',' in <VPREI>/<NETWR>/<MENGE>/<MWSBT>/<SUMME>; fix = '.'
  ampersand      first raw '&' in an output, inside an element value; fix = '&amp;'
  copied_number  <SNDPRN> or AG <PARTN> == 75538486 (worked example) while gold differs; fix = gold
Conditions (prompt + same output tokens, chat template, enable_thinking=False, as in training):
  S    student: system + order
  T    SDPO teacher with feedback(check(output, order)) (current feedback, hints=False)
  Th   same with feedback(..., hints=True), if checker.feedback has a `hints` parameter
  T0   teacher template with empty feedback: "{order}\n\nCorrectly solve the original question."
One forward pass per (output, condition) gives the log-probs at all error positions of that output.

  python scripts/teacher_tokens.py --out outputs/teacher_tokens [--dry-run]
  python scripts/teacher_tokens.py --out outputs/teacher_tokens --summary-only
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orders import checker as _checker  # noqa: E402
from orders.checker import check, extract_xml, feedback  # noqa: E402

WORK = os.environ.get("WORK", f"/scratch/{os.environ.get('USER', '')}")  # see README: SDPO/, orders-demo/, sdpo-logs/
ACTOR_YAML = f"{WORK}/SDPO/verl/trainer/config/actor/actor.yaml"
DATA = f"{WORK}/orders-demo/data/xml_example"
BASE = f"{WORK}/orders-demo/outputs/base/generations.jsonl"
TYPES = ["unit", "decimal", "ampersand", "copied_number"]  # + "peinh" (select with --types)
ALL_TYPES = TYPES + ["peinh", "amp_kept"]
RULES_IN_PROMPT = False  # v9 gate: system prompt with the rules block (variant xml_example_pce_spec_rules), all conditions
VAL_GENS = None  # training val-gens jsonl (input, output, gts, score, feedback) used as student outputs
CONDS = None  # restrict teacher conditions (styles), e.g. T4 T5
CONTEXT = {}  # extra counts for meta.json
VARIANT = "xml_example"
UNITS = {"PCE", "MTR", "KGM"}
EXAMPLE_NR = "75538486"
RAW_AMP = re.compile(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)")
HAS_HINTS = "hints" in inspect.signature(feedback).parameters
HAS_V3 = "style" in inspect.signature(feedback).parameters  # T3: feedback v3 (lenient check, hints, name the fix)
HAS_V4 = hasattr(_checker, "_rewrite_v4")  # T4: feedback v4 (v3, arithmetic messages name no value)
HAS_V5 = hasattr(_checker, "reminders")  # T5: feedback v5 (v4 + standing reminders from the order text)
HAS_V8 = hasattr(_checker, "_rewrite_v8")  # T8: feedback v8 (cleaned text, no hints; rule 6 not used here)
HAS_V6 = hasattr(_checker, "_rewrite_v6")  # T6: feedback v6 (v5, arithmetic message localises the field via the order text)
AMP_REMINDER = "Write every '&' inside values as '&amp;'."


# ------------------------------------------------------------------ error instances

def _items(xml: str) -> list[str]:
    """Text of each <E1EDP01> block, in order (regex: outputs with a raw '&' do not parse)."""
    parts = xml.split("<E1EDP01")[1:]
    return [p.split("</E1EDP01>")[0] for p in parts]


def _ag_partn(xml: str):
    """(start, end, value) span of the AG partner's PARTN value, or None."""
    for m in re.finditer(r"<E1EDKA1\b[^>]*>(.*?)</E1EDKA1>", xml, re.S):
        if re.search(r"<PARVW>\s*AG\s*</PARVW>", m.group(1)):
            p = re.search(r"<PARTN>([^<]*)</PARTN>", m.group(1))
            if p:
                return m.start(1) + p.start(1), m.start(1) + p.end(1), p.group(1).strip()
    return None


def find_errors(out: str, gold: str) -> list[dict]:
    """Error instances in one output: dict(type, start, end, repl, detail)."""
    errs = []
    gold_units = [(re.search(r"<MENEE>([^<]*)</MENEE>", it) or [None, None])[1] for it in _items(gold)]
    for m in re.finditer(r"<MENEE>([^<]*)</MENEE>", out):
        x = m.group(1).strip()
        if x in UNITS:
            continue
        item = out[: m.start()].count("<E1EDP01")  # 1-based item index
        if not 1 <= item <= len(gold_units) or not gold_units[item - 1]:
            continue
        errs.append(dict(type="unit", start=m.start(1), end=m.end(1), repl=gold_units[item - 1].strip(),
                         detail=dict(found=m.group(1), item=item)))
    for m in re.finditer(r"<(VPREI|NETWR|MENGE|MWSBT|SUMME)>([^<]*)</\1>", out):
        if "," in m.group(2):
            p = m.start(2) + m.group(2).index(",")
            errs.append(dict(type="decimal", start=p, end=p + 1, repl=".", detail=dict(tag=m.group(1), found=m.group(2))))
    m = RAW_AMP.search(out)
    if m and out.rfind(">", 0, m.start()) > out.rfind("<", 0, m.start()) and "<" in out[m.end():]:
        tag = re.search(r"<(\w+)[^<>]*>[^<]*$", out[: m.start()])
        errs.append(dict(type="ampersand", start=m.start(), end=m.end(), repl="&amp;",
                         detail=dict(tag=tag.group(1) if tag else None)))
    gold_pe = [(re.search(r"<PEINH>([^<]*)</PEINH>", it) or [None, None])[1] for it in _items(gold)]
    for m in re.finditer(r"<PEINH>([^<]*)</PEINH>", out):
        item = out[: m.start()].count("<E1EDP01")
        if (1 <= item <= len(gold_pe) and gold_pe[item - 1] and m.group(1).strip() == "100"
                and gold_pe[item - 1].strip() == "1"):
            errs.append(dict(type="peinh", start=m.start(1), end=m.end(1), repl="1", detail=dict(item=item, found="100")))
    # amp_kept: the output correctly wrote '&amp;' inside a value (gold has it there too); "fix" = the raw-'&'
    # path, i.e. the UNLEARNING direction: does the teacher pull the student back to a raw '&'?
    for m in re.finditer(r"&amp;", out):
        p = m.start()
        vs = out.rfind(">", 0, p) + 1
        if vs <= out.rfind("<", 0, p) + 1 or "<" not in out[m.end():]:
            continue
        tagm = re.search(r"<(\w+)[^<>]*>$", out[:vs])
        pre = out[vs: m.end()]
        if tagm and re.search(r"<" + tagm.group(1) + r"[^<>]*>" + re.escape(pre), gold):
            errs.append(dict(type="amp_kept", start=p, end=m.end(), repl="&", detail=dict(tag=tagm.group(1), value=pre)))
    g_snd = re.search(r"<SNDPRN>([^<]*)</SNDPRN>", gold).group(1).strip()
    m = re.search(r"<SNDPRN>([^<]*)</SNDPRN>", out)
    if m and m.group(1).strip() == EXAMPLE_NR and g_snd != EXAMPLE_NR:
        errs.append(dict(type="copied_number", start=m.start(1), end=m.end(1), repl=g_snd, detail=dict(tag="SNDPRN")))
    a, g = _ag_partn(out), _ag_partn(gold)
    if a and g and a[2] == EXAMPLE_NR and g[2] != EXAMPLE_NR:
        errs.append(dict(type="copied_number", start=a[0], end=a[1], repl=g[2], detail=dict(tag="PARTN")))
    return errs


def fb_line(e: dict, out: str, fb: str, v3: bool = False):
    """The feedback line that refers to this error instance, or None."""
    lines = fb.splitlines()
    t, d = e["type"], e["detail"]
    if t == "amp_kept":  # the output is right here, so no line names it; report a line about '&' if any
        hit = [l for l in lines if "&amp;" in l or "'&'" in l]
        return hit[0] if hit else None
    if t == "peinh":  # item arithmetic message of this item (all styles)
        hit = [l for l in lines if f"Item {d['item']}:" in l and ("MENGE * VPREI / PEINH" in l or "<MENGE> * <VPREI> / <PEINH>" in l)]
        return hit[0] if hit else None
    if v3:  # v3 messages name the fix instead of quoting the wrong value
        if t == "unit":
            hit = [l for l in lines if "<MENEE>" in l]
        elif t == "decimal":
            hit = [l for l in lines if f"<{d['tag']}>" in l and "must be a" in l and "number" in l]
        elif t == "ampersand":
            hit = [l for l in lines if "raw '&'" in l]
        else:
            hit = [l for l in lines if f"<{d['tag']}>" in l and "does not appear" in l]
        return hit[0] if hit else None
    if t == "unit":
        hit = [l for l in lines if "<MENEE>" in l and f"found '{d['found'].strip()[:27]}" in l]
    elif t == "decimal":
        hit = [l for l in lines if f"<{d['tag']}>" in l and "must be a number" in l and f"found '{d['found'].strip()[:20]}" in l]
    elif t == "ampersand":
        s = extract_xml(out)
        off = out.find(s)
        line = s[: e["start"] - off].count("\n") + 1 if off >= 0 else -1
        hit = [l for l in lines if "not well-formed" in l and f"at line {line}," in l]
    else:
        hit = [l for l in lines if f"<{d['tag']}>" in l and f"'{EXAMPLE_NR}'" in l]
    return hit[0] if hit else None


# ------------------------------------------------------------------ selection + tokenization

def select(tok, cap: int, log):
    sd = yaml.safe_load(open(ACTOR_YAML))["self_distillation"]
    rows = {}
    for split in ("test", "test_id"):
        if not (Path(DATA) / f"{split}.json").exists():
            continue
        for line in open(Path(DATA) / f"{split}.json"):
            r = json.loads(line)
            rows[(split, r["idx"])] = r
    if VAL_GENS:  # training validation generations: match each to its order by the gold IDoc
        by_gold = {r["gold_idoc"]: k for k, r in rows.items() if k[0] == "test"}
        base, n_per = [], defaultdict(int)
        for line in open(VAL_GENS):
            v = json.loads(line)
            k = by_gold[v["gts"]]
            assert rows[k]["prompt"] in v["input"] and rows[k]["system"] in v["input"], k
            base.append(dict(variant=VARIANT, split=k[0], idx=k[1], sample=n_per[k], output=v["output"],
                             score=v["score"], input=v["input"], train_feedback=v.get("feedback")))
            n_per[k] += 1
        log(f"{len(base)} val outputs from {VAL_GENS} matched to {len(n_per)} orders; "
            f"{sum(b['score'] == 0 for b in base)} failing (score 0)")
    else:
        base = [json.loads(l) for l in open(BASE)]
        base = [b for b in base if b["variant"] == VARIANT and (b["split"], b["idx"]) in rows]

    cand = defaultdict(lambda: defaultdict(list))  # type -> order -> [(base_i, err)]
    for bi, b in enumerate(base):
        errs = find_errors(b["output"], rows[(b["split"], b["idx"])]["gold_idoc"])
        if b.get("score", 0) != 0:  # passing outputs get no teacher in SDPO
            n = sum(e["type"] == "amp_kept" for e in errs)
            CONTEXT["passing_outputs_with_amp_kept"] = CONTEXT.get("passing_outputs_with_amp_kept", 0) + (n > 0)
            CONTEXT["passing_amp_kept_instances"] = CONTEXT.get("passing_amp_kept_instances", 0) + n
            errs = [e for e in errs if e["type"] != "amp_kept"]
        for e in errs:
            cand[e["type"]][(b["split"], b["idx"])].append((bi, e))
    if CONTEXT:
        log(f"context: {CONTEXT}")

    styles = ((["T", "Th"] if HAS_HINTS else ["T"]) + (["T3"] if HAS_V3 else []) + (["T4"] if HAS_V4 else [])
              + (["T5"] if HAS_V5 else []) + (["T6"] if HAS_V6 else []) + (["T8", "T8r"] if HAS_V8 else []))
    if CONDS:
        styles = [s for s in styles if s in CONDS]
    tok_cache, fb_cache = {}, {}
    skips = defaultdict(lambda: defaultdict(int))

    def make(t, bi, e):
        """Instance dict for error e in output bi, or a skip reason (str)."""
        out = base[bi]["output"]
        if bi not in tok_cache:
            enc = tok(out, add_special_tokens=False, return_offsets_mapping=True)
            tok_cache[bi] = (enc["input_ids"], enc["offset_mapping"])
        ids_o, offs = tok_cache[bi]
        corr = out[: e["start"]] + e["repl"] + out[e["end"]:]
        ids_c = tok(corr, add_special_tokens=False)["input_ids"]
        cpos = next((i for i, (a, b2) in enumerate(zip(out, corr)) if a != b2), min(len(out), len(corr)))
        d = next((i for i, (a, b2) in enumerate(zip(ids_o, ids_c)) if a != b2), None)
        if d is None:
            return "no_token_diff"
        tstart = offs[d][0]
        if tstart > cpos:
            return "diff_token_after_edit"
        if tok(out[:tstart], add_special_tokens=False)["input_ids"] != ids_o[:d]:
            return "prefix_tokenizes_differently"
        b = base[bi]
        r = rows[(b["split"], b["idx"])]
        if bi not in fb_cache:
            res = check(out, r["prompt"])
            fb_cache[bi] = {"T": feedback(res)}
            if HAS_HINTS:
                fb_cache[bi]["Th"] = feedback(res, hints=True)
            if HAS_V3:
                fb_cache[bi]["T3"] = feedback(check(out, r["prompt"], lenient=True), hints=True, style="v3")
            if HAS_V4:
                fb_cache[bi]["T4"] = feedback(check(out, r["prompt"], lenient=True), hints=True, style="v4")
            if HAS_V5:
                fb_cache[bi]["T5"] = feedback(check(out, r["prompt"], lenient=True), hints=True, style="v5",
                                              order_text=r["prompt"])
            if HAS_V8:
                fb_cache[bi]["T8"] = feedback(check(out, r["prompt"], lenient=True), hints=False, style="v8",
                                              order_text=r["prompt"])
                fb_cache[bi]["T8r"] = feedback(check(out, r["prompt"], lenient=True), hints=False, style="v8r",
                                               order_text=r["prompt"])
            if HAS_V6:
                fb_cache[bi]["T6"] = feedback(check(out, r["prompt"], lenient=True), hints=True, style="v6",
                                              order_text=r["prompt"])
            if b.get("train_feedback") is not None and HAS_V4:
                CONTEXT["train_feedback_equals_T4"] = CONTEXT.get("train_feedback_equals_T4", 0) + (
                    b["train_feedback"].strip() == fb_cache[bi]["T4"].strip())
                CONTEXT["train_feedback_compared"] = CONTEXT.get("train_feedback_compared", 0) + 1
        if not any(fb_cache[bi].values()):
            return "output_passes_checker"
        inst = dict(type=t, base_i=bi, split=b["split"], idx=b["idx"], sample=b.get("sample"), d=d,
                    char=cpos, orig_id=ids_o[d], fix_id=ids_c[d], orig_tok=tok.decode([ids_o[d]]),
                    fix_tok=tok.decode([ids_c[d]]), detail=e["detail"], repl=e["repl"],
                    context=out[max(0, e["start"] - 40): e["end"] + 20],
                    fb_line={s: fb_line(e, out, fb_cache[bi][s], v3=(s in ("T3", "T4", "T5", "T6", "T8", "T8r"))) for s in styles})
        if t == "amp_kept" and "T5" in fb_cache[bi]:
            inst["reminder_T5"] = AMP_REMINDER in fb_cache[bi]["T5"]
        # if the wrong token is a strict prefix of the fix token (e.g. '>' vs '>P' before 'ST' vs 'PCE'),
        # the '>' mass also covers the correct path; also measure one token later, where the value starts
        if inst["fix_tok"].startswith(inst["orig_tok"]) and inst["fix_tok"] != inst["orig_tok"] and d + 1 < len(ids_o):
            c0 = offs[d + 1][0]
            if c0 <= cpos:
                nxt = tok(corr[c0:], add_special_tokens=False)["input_ids"][0]
                if nxt != ids_o[d + 1]:
                    inst["next"] = dict(d=d + 1, orig_id=ids_o[d + 1], fix_id=nxt,
                                        orig_tok=tok.decode([ids_o[d + 1]]), fix_tok=tok.decode([nxt]))
        return inst

    def round_robin(queues, cap, keep, count_skips):
        chosen = []
        while len(chosen) < cap and any(queues):
            for q in queues:
                while q and len(chosen) < cap:
                    inst = make(t, *q.pop(0))
                    if isinstance(inst, str):
                        skips[t][inst] += count_skips
                    elif keep(inst):
                        chosen.append(inst)
                        break
        return chosen

    instances = []
    for t in TYPES:
        # primary sample: round-robin over orders so the cap prefers distinct orders
        queues = [list(v) for _, v in sorted(cand[t].items())]
        n_found = sum(len(q) for q in queues)
        chosen = round_robin(queues, cap, lambda i: True, 1)
        for c in chosen:
            c["primary"] = True
        # supplementary sample: instances whose feedback (current style) names the error, up to cap in total
        have = {(c["base_i"], c["char"]) for c in chosen}
        n_m = sum(c["fb_line"].get("T") is not None for c in chosen)
        extra = round_robin([list(v) for _, v in sorted(cand[t].items())], cap - n_m,
                            lambda i: i["fb_line"].get("T") is not None and (i["base_i"], i["char"]) not in have, 0)
        for c in extra:
            c["primary"] = False
        log(f"{t}: {n_found} candidate instances in {len(cand[t])} orders; primary {len(chosen)} from "
            f"{len({(c['split'], c['idx']) for c in chosen})} orders ({n_m} named in feedback); +{len(extra)} "
            f"extra named-in-feedback; @next for {sum('next' in c for c in chosen + extra)}; skips {dict(skips[t])}")
        instances += chosen + extra

    # prompts per output (S, T, Th, T0), exactly as SDPO's _build_teacher_message
    if RULES_IN_PROMPT:
        from orders.layouts import TRAIN_LAYOUTS, sample_order
        from orders.prompt import example_for, system_prompt
        rules_system = system_prompt("xml_example_pce_spec_rules",
                                     *example_for("xml_example_pce_spec_rules", TRAIN_LAYOUTS, sample_order))

    def ids_for(r, user):
        msgs = [{"role": "system", "content": rules_system if RULES_IN_PROMPT else r["system"]},
                {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)

    outputs = {}
    for inst in instances:
        bi = inst["base_i"]
        if bi in outputs:
            continue
        b = base[bi]
        r = rows[(b["split"], b["idx"])]
        up = r["prompt"]
        users = {"S": up,
                 "T0": sd["reprompt_template"].format(prompt=up, solution="", feedback="")}
        for s in styles:
            users[s] = sd["reprompt_template"].format(
                prompt=up, solution="", feedback=sd["feedback_template"].format(feedback_raw=fb_cache[bi][s]))
        outputs[bi] = dict(out_ids=tok_cache[bi][0], prompts={c: ids_for(r, u) for c, u in users.items()},
                           users=users, feedback=fb_cache[bi], split=b["split"], idx=b["idx"],
                           input=b.get("input"), score=b.get("score"))
        for c, p in outputs[bi]["prompts"].items():
            if c != "S" and len(p) > sd.get("max_reprompt_len", 10**9):
                log(f"WARNING base_i={bi} {c} prompt has {len(p)} tokens > max_reprompt_len (training would truncate)")
    return instances, outputs, styles, dict({t: dict(v) for t, v in skips.items()})


# ------------------------------------------------------------------ scoring

def score(model, prompt_ids, out_ids, positions, torch, chunk=512):
    """Log-probs of every output token; full-distribution stats at the given output positions.
    Returns (lp_sampled[list], {pos: (logprob_row_cpu)})."""
    dev = next(model.parameters()).device
    P = len(prompt_ids)
    x = torch.tensor([prompt_ids + out_ids], device=dev)
    with torch.no_grad():
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
        hs = h[P - 1: P - 1 + len(out_ids)]  # row j predicts out_ids[j]
        tgt = torch.tensor(out_ids, device=dev)
        lp_s, rows = [], {}
        for a in range(0, len(out_ids), chunk):
            lsm = torch.log_softmax(model.lm_head(hs[a: a + chunk]).float(), dim=-1)
            lp_s.append(lsm.gather(1, tgt[a: a + chunk, None])[:, 0])
            for p in positions:
                if a <= p < a + chunk:
                    rows[p] = lsm[p - a].cpu()
        return torch.cat(lp_s).cpu(), rows


def run(args, log):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    instances, outputs, styles, skips = select(tok, args.cap, log)
    conds = ["S"] + styles + ["T0"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(model=args.model, student_model=args.student_model or args.model, val_gens=VAL_GENS, context=CONTEXT,
                dtype=args.dtype, styles=styles, has_hints=HAS_HINTS, cap=args.cap, skips=skips,
                checker_sha1=hashlib.sha1(open(ROOT / "orders" / "checker.py", "rb").read()).hexdigest()[:10],
                n_instances={t: sum(i["type"] == t for i in instances) for t in TYPES}, n_outputs=len(outputs))
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    # the student prompt must reproduce the training prompt (val-gens 'input' = prompt decoded without specials)
    n_in = [o for o in outputs.values() if o.get("input")]
    if n_in:
        ok = sum(tok.decode(o["prompts"]["S"], skip_special_tokens=True) == o["input"] for o in n_in)
        log(f"student prompt matches training input for {ok}/{len(n_in)} outputs")

    if args.dry_run:
        for t in TYPES:
            for inst in [i for i in instances if i["type"] == t][:2]:
                log(f"[{t}] {inst['split']}/{inst['idx']} d={inst['d']} orig={inst['orig_tok']!r} fix={inst['fix_tok']!r} "
                    f"ctx={inst['context']!r}\n    fb_line={inst['fb_line']} next={inst.get('next')}")
            sub = [i for i in instances if i["type"] == t]
            for s in styles:
                log(f"[{t}] fb mentions error ({s}): {sum(i['fb_line'][s] is not None for i in sub)}/{len(sub)}")
        s_ex = styles[-1]  # T may be excluded via --conds
        lens = [len(o["prompts"][s_ex]) + len(o["out_ids"]) for o in outputs.values()]
        log(f"{len(outputs)} outputs; teacher seq len mean {statistics.mean(lens):.0f} max {max(lens)}")
        ex = next(iter(outputs.values()))
        log(f"example {s_ex} user message tail:\n" + ex["users"][s_ex][-1500:])
        if HAS_HINTS and "Th" in ex["feedback"]:
            log("example Th feedback:\n" + ex["feedback"]["Th"])
        return

    dtype = dict(float32=torch.float32, bfloat16=torch.bfloat16, float16=torch.float16)[args.dtype]

    def load(path):
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").cuda().eval()
        log(f"loaded {path} ({args.dtype}) on {torch.cuda.get_device_name()}")
        return m

    s_cache = {}  # base_i -> (lp, rows) of condition S scored with the student model
    if args.student_model:  # score all S passes with the student first, then free it and load the teacher
        student = load(args.student_model)
        for bi, o in outputs.items():
            pos = sorted({i["d"] for i in instances if i["base_i"] == bi}
                         | {i["next"]["d"] for i in instances if i["base_i"] == bi and "next" in i})
            s_cache[bi] = score(student, o["prompts"]["S"], o["out_ids"], pos, torch)
        log(f"student S passes done for {len(s_cache)} outputs")
        del student
        torch.cuda.empty_cache()
    model = load(args.model)

    by_out = defaultdict(list)
    for inst in instances:
        by_out[inst["base_i"]].append(inst)
    # process outputs type by type so each type's summary can be written as soon as it is complete
    order, seen = [], set()
    for t in TYPES:
        for inst in instances:
            if inst["type"] == t and inst["base_i"] not in seen:
                seen.add(inst["base_i"])
                order.append(inst["base_i"])
        order.append(("done", t))

    f_inst = open(out_dir / "instances.jsonl", "w")
    f_out = open(out_dir / "outputs.jsonl", "w")
    t0 = time.time()
    n_done = 0
    for item in order:
        if isinstance(item, tuple):
            summarize(out_dir, log)
            continue
        bi = item
        o = outputs[bi]
        insts = by_out[bi]
        pos = sorted({i["d"] for i in insts} | {i["next"]["d"] for i in insts if "next" in i})
        lp, rows = {}, {}
        for c in conds:
            if c == "S" and bi in s_cache:
                lp[c], rows[c] = s_cache[bi]
            else:
                lp[c], rows[c] = score(model, o["prompts"][c], o["out_ids"], pos, torch)
        A = {c: (lp[c] - lp["S"]) for c in conds if c != "S"}
        absA = {c: A[c].abs() for c in A}
        f_out.write(json.dumps(dict(
            base_i=bi, split=o["split"], idx=o["idx"], n_tokens=len(o["out_ids"]),
            prompt_len={c: len(p) for c, p in o["prompts"].items()},
            mean_lp={c: lp[c].mean().item() for c in conds},
            mean_absA={c: absA[c].mean().item() for c in A}, mean_A={c: A[c].mean().item() for c in A},
            feedback=o["feedback"])) + "\n")
        def stats(c, d, oi, fi):
            row = rows[c][d]
            top = torch.topk(row, 5)
            st = dict(lp_orig=row[oi].item(), lp_fix=row[fi].item(),
                      rank_fix=int((row > row[fi]).sum().item()) + 1,
                      rank_orig=int((row > row[oi]).sum().item()) + 1,
                      top5=[(tok.decode([int(k)]), round(v.item(), 3)) for v, k in zip(top.values, top.indices)])
            if c != "S":
                st["absA_pct"] = (absA[c] < absA[c][d]).float().mean().item()  # percentile of |A| at d in output
            return st

        for inst in insts:
            rec = dict(inst)
            for c in conds:
                rec[c] = stats(c, inst["d"], inst["orig_id"], inst["fix_id"])
                if "next" in inst:
                    n = inst["next"]
                    rec["next"][c] = stats(c, n["d"], n["orig_id"], n["fix_id"])
            f_inst.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f_inst.flush()
        f_out.flush()
        n_done += 1
        if n_done <= 3 or n_done % 20 == 0:
            o_rec = {c: round(lp[c].mean().item(), 3) for c in conds}
            log(f"{n_done}/{len(outputs)} outputs, {time.time() - t0:.0f}s; mean sampled lp {o_rec}; "
                f"seq len {styles[-1]} {len(o['prompts'][styles[-1]]) + len(o['out_ids'])}")
    f_inst.close()
    f_out.close()
    summarize(out_dir, log)


# ------------------------------------------------------------------ summary

def _mean(xs):
    return statistics.mean(xs) if xs else float("nan")


def summarize(out_dir: Path, log):
    """Summary table from instances.jsonl (works on a partial file). subset 'all' = primary sample;
    'mentioned' = primary + extra instances whose error is named in the feedback that condition saw."""
    insts = [json.loads(l) for l in open(out_dir / "instances.jsonl")]
    outs = {json.loads(l)["base_i"]: json.loads(l) for l in open(out_dir / "outputs.jsonl")}
    meta = json.load(open(out_dir / "meta.json"))
    conds = ["S"] + meta["styles"] + ["T0"]
    for i in list(insts):  # derived '@next' instances: one token later, where the value itself starts
        if "next" in i:
            insts.append({**i, **{k: v for k, v in i["next"].items()}, "type": i["type"] + "@next"})
    types = [t for b in TYPES for t in (b, b + "@next") if any(i["type"] == t for i in insts)]
    table, lines = [], []
    hdr = (f"{'type':18s} {'subset':9s} {'cond':4s} {'n':>4s} {'lp(orig)':>9s} {'lp(fix)':>8s} {'A(orig)':>8s} "
           f"{'A(fix)':>7s} {'p_fix>p_orig':>12s} {'med_rank_fix':>12s} {'|A|@err':>8s} {'|A|pct':>7s} {'medA(o)':>8s} {'medA(f)':>8s} {'|A|all':>7s}")
    lines.append(hdr)
    for t in types:
        sub_all = [i for i in insts if i["type"] == t]
        for subset in ("all", "mentioned"):
            for c in conds:
                if subset == "all":
                    sub = [i for i in sub_all if i["primary"]]
                else:  # error is named in the feedback this condition saw (T for S/T0)
                    s = c if c in meta["styles"] else "T"
                    sub = [i for i in sub_all if i["fb_line"].get(s)]
                if not sub:
                    continue
                g = dict(type=t, subset=subset, cond=c, n=len(sub),
                         lp_orig=_mean([i[c]["lp_orig"] for i in sub]), lp_fix=_mean([i[c]["lp_fix"] for i in sub]),
                         share_fix_gt_orig=_mean([float(i[c]["lp_fix"] > i[c]["lp_orig"]) for i in sub]),
                         median_rank_fix=statistics.median(i[c]["rank_fix"] for i in sub))
                if c != "S":
                    g["A_orig"] = _mean([i[c]["lp_orig"] - i["S"]["lp_orig"] for i in sub])
                    g["A_fix"] = _mean([i[c]["lp_fix"] - i["S"]["lp_fix"] for i in sub])
                    g["medA_orig"] = statistics.median(i[c]["lp_orig"] - i["S"]["lp_orig"] for i in sub)
                    g["medA_fix"] = statistics.median(i[c]["lp_fix"] - i["S"]["lp_fix"] for i in sub)
                    g["absA_err"] = _mean([abs(i[c]["lp_orig"] - i["S"]["lp_orig"]) for i in sub])
                    g["absA_pct_err"] = _mean([i[c]["absA_pct"] for i in sub])
                    bis = {i["base_i"] for i in sub}
                    tot = sum(outs[b]["n_tokens"] for b in bis)
                    g["absA_all_tokens"] = sum(outs[b]["mean_absA"][c] * outs[b]["n_tokens"] for b in bis) / tot
                if "T0" in conds and c in meta["styles"]:
                    g["T_minus_T0_orig"] = _mean([i[c]["lp_orig"] - i["T0"]["lp_orig"] for i in sub])
                    g["T_minus_T0_fix"] = _mean([i[c]["lp_fix"] - i["T0"]["lp_fix"] for i in sub])
                table.append(g)
                f = lambda k, w, p=3: f"{g[k]:>{w}.{p}f}" if k in g else " " * w  # noqa: E731
                lines.append(f"{t:18s} {subset:9s} {c:4s} {g['n']:>4d} {f('lp_orig', 9)} {f('lp_fix', 8)} "
                             f"{f('A_orig', 8)} {f('A_fix', 7)} {g['share_fix_gt_orig']:>12.2f} "
                             f"{g['median_rank_fix']:>12.1f} {f('absA_err', 8)} {f('absA_pct_err', 7, 2)} {f('medA_orig', 8)} {f('medA_fix', 8)} {f('absA_all_tokens', 7)}")
    # context: |A| over all tokens of the outputs with instances
    ctx = {c: sum(o["mean_absA"][c] * o["n_tokens"] for o in outs.values()) / max(1, sum(o["n_tokens"] for o in outs.values()))
           for c in conds if c != "S"}
    lines.append(f"mean |A| over all sampled tokens of {len(outs)} outputs: " + ", ".join(f"{c}={v:.4f}" for c, v in ctx.items()))
    json.dump(dict(meta=meta, table=table, absA_all_tokens=ctx), open(out_dir / "summary.json", "w"), indent=1)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--types", nargs="+", default=None, help=f"subset of {ALL_TYPES} (default: the original four)")
    ap.add_argument("--data", default=None, help="data dir with test/test_id.json (default data/xml_example)")
    ap.add_argument("--base", default=None, help="eval generations.jsonl with the student outputs")
    ap.add_argument("--variant", default=None, help="prompt variant of the base outputs (default xml_example)")
    ap.add_argument("--val-gens", default=None, help="training val-gens jsonl to use as student outputs instead of --base")
    ap.add_argument("--student-model", default=None, help="model for condition S (teachers keep --model)")
    ap.add_argument("--conds", nargs="+", default=None, help="teacher conditions to score (default: all available)")
    ap.add_argument("--rules-in-prompt", action="store_true", help="system prompt with the rules block (v9), all conditions")
    args = ap.parse_args()
    global TYPES, DATA, BASE, VARIANT, VAL_GENS, CONDS, RULES_IN_PROMPT
    if args.types:
        TYPES = args.types
    DATA = args.data or DATA
    BASE = args.base or BASE
    VARIANT = args.variant or VARIANT
    VAL_GENS, CONDS = args.val_gens, args.conds
    RULES_IN_PROMPT = args.rules_in_prompt
    log = lambda m: print(m, flush=True)  # noqa: E731
    if args.summary_only:
        summarize(Path(args.out), log)
    else:
        run(args, log)


if __name__ == "__main__":
    main()
