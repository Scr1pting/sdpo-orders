import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.checker import check, feedback  # noqa: E402
from orders.fields import compare  # noqa: E402
from orders.record import render_gold, sample_record  # noqa: E402
from reward import EXPECTED_KEYS, compute_score  # noqa: E402


def gold(seed: int = 0, n_items: int = 2) -> str:
    rng = random.Random(seed)
    return render_gold(sample_record(rng, pos_step=10, n_items=n_items))


def sub1(pattern: str, repl, s: str) -> str:
    out, n = re.subn(pattern, repl, s, count=1, flags=re.S)
    assert n == 1, f"pattern not found: {pattern}"
    return out


def status(out: str) -> dict:
    return {r.rule: r.passed for r in check(out).rules}


def msgs(out: str, rule: str) -> str:
    return "\n".join(check(out).by_name(rule).messages)


# ------------------------------------------------------------- gold passes

@pytest.mark.parametrize("seed", range(300))
def test_gold_passes(seed):
    rng = random.Random(seed)
    rec = sample_record(rng, pos_step=rng.choice([1, 10]), same_delivery=rng.random() < 0.5)
    res = check(render_gold(rec))
    assert res.all_passed, [(r.rule, r.messages) for r in res.rules]


def test_code_fence_is_accepted():
    assert check("```xml\n" + gold() + "```").all_passed


# ------------------------------------------------------------- rule 1

def test_missing_closing_tag():
    out = sub1(r"</NETWR>", "", gold())
    s = status(out)
    assert s == {"wellformed": False, "tags": None, "required": None, "arithmetic": None, "grounded": None}
    m = msgs(out, "wellformed")
    assert "mismatched tag" in m and "line" in m


def test_text_before_root():
    out = "Here is the IDoc:\n" + gold()
    assert status(out)["wellformed"] is False
    assert "text before the XML root" in msgs(out, "wellformed")


def test_text_after_root():
    out = gold() + "\nI hope this helps."
    assert status(out)["wellformed"] is False
    assert "text after the closing root tag" in msgs(out, "wellformed")


def test_empty_output():
    assert "empty" in msgs("   ", "wellformed")


def test_unescaped_ampersand():
    out = sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>Kessler & Vogt GmbH</NAME1>", gold())
    assert status(out)["wellformed"] is False
    assert "not well-formed" in msgs(out, "wellformed")


# ------------------------------------------------------------- rule 2

def test_invented_tag():
    out = sub1(r"(<POSEX>[^<]*</POSEX>)", r"\1<ARTNR>123</ARTNR>", gold())
    s = status(out)
    assert s["tags"] is False and s["wellformed"] is True
    assert "Unknown tag <ARTNR> inside <E1EDP01> in item 1" in msgs(out, "tags")


def test_wrong_nesting_segment():
    seg = '<E1EDP19 SEGMENT="1"><QUALF>001</QUALF><IDTNR>X1</IDTNR></E1EDP19>'
    out = sub1(r"(<E1EDK01 SEGMENT=\"1\">)", r"\1" + seg, gold())
    assert status(out)["tags"] is False
    assert "<E1EDP19> is not allowed inside <E1EDK01>; it belongs inside <E1EDP01>" in msgs(out, "tags")


def test_wrong_nesting_leaf():
    # NETWR moved from E1EDP01 into E1EDP20 of item 1
    g = gold()
    netwr = re.search(r"<NETWR>[^<]*</NETWR>", g).group(0)
    out = sub1(re.escape(netwr), "", g)
    out = sub1(r"(<E1EDP20 SEGMENT=\"1\">)", r"\1" + netwr, out)
    s = status(out)
    assert s["tags"] is False and s["required"] is False
    assert "<NETWR> is not allowed inside <E1EDP20> in item 1; it belongs inside <E1EDP01>" in msgs(out, "tags")
    assert "<E1EDP01> in item 1 is missing <NETWR>" in msgs(out, "required")


# ------------------------------------------------------------- rule 3

def test_wrong_constant():
    out = sub1(r"<IDOCTYP>ORDERS05</IDOCTYP>", "<IDOCTYP>ORDERS</IDOCTYP>", gold())
    s = status(out)
    assert s["required"] is False and s["tags"] is True
    assert "<IDOCTYP> must be ORDERS05, found 'ORDERS'" in msgs(out, "required")


def test_wrong_qualifier_pair():
    out = sub1(r"<QUALF>002</QUALF>", "<QUALF>001</QUALF>", gold())
    assert status(out)["required"] is False
    assert "QUALF value 001, 002 must occur exactly once" in msgs(out, "required")
    assert "item 1" in msgs(out, "required")


def test_missing_segment():
    out = sub1(r"<E1EDK04 SEGMENT=\"1\">.*?</E1EDK04>", "", gold())
    assert status(out)["required"] is False
    assert "<IDOC> is missing <E1EDK04>" in msgs(out, "required")


def test_missing_attribute():
    out = sub1(r'<E1EDK03 SEGMENT="1">', "<E1EDK03>", gold())
    assert 'needs the attribute SEGMENT="1"' in msgs(out, "required")


def test_decimal_comma():
    out = sub1(r"<VPREI>(\d+)\.(\d+)</VPREI>", r"<VPREI>\1,\2</VPREI>", gold())
    assert status(out)["required"] is False
    assert "<VPREI> in item 1 must be a number (use '.' as decimal point" in msgs(out, "required")


def test_wrong_date_format():
    out = sub1(r"<CREDAT>(\d{4})(\d{2})(\d{2})</CREDAT>", r"<CREDAT>\1-\2-\3</CREDAT>", gold())
    assert "<CREDAT> must be a date in the form YYYYMMDD" in msgs(out, "required")


def test_unknown_unit_code():
    out = sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>ST</MENEE>", gold())
    assert "<MENEE> in item 1 must be one of PCE, MTR, KGM; found 'ST'" in msgs(out, "required")


# ------------------------------------------------------------- rule 4

def _bump(m):
    return f"<NETWR>{float(m.group(1)) + 1:.2f}</NETWR>"


def test_wrong_net_value():
    out = sub1(r"<NETWR>([\d.]+)</NETWR>", _bump, gold())
    s = status(out)
    assert s["arithmetic"] is False and s["required"] is True
    m = msgs(out, "arithmetic")
    assert "Item 1: MENGE * VPREI / PEINH" in m and "but <NETWR> is" in m


def test_wrong_total():
    out = sub1(r"(<SUMID>002</SUMID>\s*<SUMME>)([\d.]+)", lambda m: f"{m.group(1)}{float(m.group(2)) + 10:.2f}", gold())
    assert "Total: sum of NETWR" in msgs(out, "arithmetic")


def test_wrong_tax():
    out = sub1(r"<MWSBT>([\d.]+)</MWSBT>", lambda m: f"<MWSBT>{float(m.group(1)) + 5:.2f}</MWSBT>", gold())
    assert "Tax: sum of NETWR" in msgs(out, "arithmetic")


def test_wrong_item_count():
    out = sub1(r"(<SUMID>001</SUMID>\s*<SUMME>)\d+", r"\g<1>7", gold())
    assert "must be the number of items (2 <E1EDP01> segments), found 7" in msgs(out, "arithmetic")


def test_dropped_item_is_inconsistent():
    out = sub1(r"<E1EDP01 SEGMENT=\"1\">.*?</E1EDP01>\s*", "", gold())
    assert status(out)["arithmetic"] is False


def test_sender_number_mismatch():
    out = sub1(r"<SNDPRN>\d+</SNDPRN>", "<SNDPRN>1</SNDPRN>", gold())
    assert "<SNDPRN> (1) must equal <PARTN> of the AG partner" in msgs(out, "arithmetic")


# ------------------------------------------------------------- feedback + reward

def test_feedback_empty_on_pass_and_capped():
    assert feedback(check(gold())) == ""
    bad = gold()
    for t in ["DOCREL", "IDOCTYP", "MESTYP", "STDMES", "SNDPRT", "SNDPFC", "RCVPRT", "RCVPFC", "IDDAT", "MWSKZ"]:
        bad = sub1(rf"<{t}>[^<]*</{t}>", f"<{t}>X</{t}>", bad)
    fb = feedback(check(bad))
    assert fb.count("\n- ") == 9 and "... and 2 more problems" in fb


def test_reward_keys_identical():
    g = gold()
    outputs = [g, sub1(r"</NETWR>", "", g), sub1(r"<IDOCTYP>ORDERS05", "<IDOCTYP>X", g), "", "not xml at all"]
    for o in outputs:
        r = compute_score("orders", o, g, {"problem": "order text"})
        assert set(r) == EXPECTED_KEYS
        assert (r["feedback"] == "") == (r["score"] == 1.0)


def test_score_ignores_ground_truth():
    g = gold(1)
    outputs = [g, sub1(r"</NETWR>", "", g), gold(2)]
    for o in outputs:
        a = compute_score("orders", o, g, {"problem": "x"})
        b = compute_score("orders", o, "<garbage", {"problem": "x"})
        c = compute_score("orders", o, None, {"problem": "x"})
        assert a["score"] == b["score"] == c["score"]
        assert a["feedback"] == b["feedback"] == c["feedback"]


def test_field_acc_and_swap():
    g = gold(3)
    assert compare(g, g)["field_acc"] == 1.0
    ids = re.findall(r"<IDTNR>([^<]*)</IDTNR>", g)
    swapped = g.replace(f"<IDTNR>{ids[0]}</IDTNR>", "<IDTNR>@@</IDTNR>", 1)
    swapped = swapped.replace(f"<IDTNR>{ids[1]}</IDTNR>", f"<IDTNR>{ids[0]}</IDTNR>", 1)
    swapped = swapped.replace("<IDTNR>@@</IDTNR>", f"<IDTNR>{ids[1]}</IDTNR>", 1)
    c = compare(g, swapped)
    assert c["swap_rate"] == 0.5 and c["field_acc"] < 1.0
    # the known loophole: a swapped (wrong) output is still self-consistent and passes
    assert check(swapped).all_passed
    # another self-consistent but wrong output (another order's gold) also passes
    assert check(gold(4)).all_passed and compare(g, gold(4))["field_acc"] < 0.5


# ------------------------------------------------------------- rule 5 (grounding)

from orders.layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order  # noqa: E402
from orders.prompt import pick_example, user_prompt  # noqa: E402

ALL_LAYOUTS = TRAIN_LAYOUTS + HELDOUT_LAYOUTS


@pytest.mark.parametrize("layout", ALL_LAYOUTS, ids=lambda l: l.name)
def test_gold_is_grounded_in_its_text(layout):
    for seed in range(30):
        rec, text = sample_order(layout, random.Random(f"g-{layout.name}-{seed}"))
        res = check(render_gold(rec), user_prompt(text))
        assert res.all_passed, (seed, res.by_name("grounded").messages)


def test_copying_the_example_fails_grounding():
    ex_rec, _ = pick_example(TRAIN_LAYOUTS, sample_order)
    rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random("other-order"))
    res = check(render_gold(ex_rec), user_prompt(text))
    assert res.by_name("grounded").passed is False and not res.all_passed
    assert "does not appear in the order text" in "\n".join(res.by_name("grounded").messages)


def test_copied_customer_number_fails_grounding():
    ex_rec, _ = pick_example(TRAIN_LAYOUTS, sample_order)
    rec, text = sample_order(TRAIN_LAYOUTS[1], random.Random("other-order-2"))
    g = render_gold(rec)
    n = rec["customer"]["number"]
    out = g.replace(f"<SNDPRN>{n}</SNDPRN>", f"<SNDPRN>{ex_rec['customer']['number']}</SNDPRN>")
    out = out.replace(f"<PARTN>{n}</PARTN>", f"<PARTN>{ex_rec['customer']['number']}</PARTN>")
    res = check(out, user_prompt(text))
    assert res.rules[3].passed is True  # still self-consistent
    assert res.by_name("grounded").passed is False
    assert "<SNDPRN> (customer number)" in "\n".join(res.by_name("grounded").messages)


def test_swap_still_passes_grounding():
    rec, text = sample_order(TRAIN_LAYOUTS[2], random.Random("swap"))
    it = rec["items"][0]
    it["customer_material"], it["vendor_material"] = it["vendor_material"], it["customer_material"]
    assert check(render_gold(rec), user_prompt(text)).all_passed  # known gap: needs gold or label semantics


def test_no_order_text_means_not_checked():
    res = check(gold())
    assert res.by_name("grounded").passed is None and res.all_passed


# ------------------------------------------------------------- feedback v2 (hints)

def test_hints_off_is_unchanged_and_on_adds_hints():
    out = sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>Kessler & Vogt GmbH</NAME1>", gold())
    res = check(out)
    assert "Hint" not in feedback(res)
    assert "write '&' as '&amp;'" in feedback(res, hints=True)


@pytest.mark.parametrize("corrupt,expected", [
    (lambda g: sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>STK</MENEE>", g), "PCE = piece (Stück"),
    (lambda g: sub1(r"<VPREI>(\d+)\.(\d+)</VPREI>", r"<VPREI>\1,\2</VPREI>", g), "e.g. 1634.73"),
    (lambda g: sub1(r"(<POSEX>[^<]*</POSEX>)", r"\1<ARTNR>1</ARTNR>", g), "Allowed inside <E1EDP01>: <POSEX>"),
    (lambda g: sub1(r"</NETWR>", "", g), "matching </TAG>"),
    (lambda g: sub1(r"(<SUMID>001</SUMID>\s*<SUMME>)\d+", r"\g<1>7", g), "SUMID 001 = number of items"),
    (lambda g: sub1(r"<QUALF>002</QUALF>", "<QUALF>001</QUALF>", g), "QUALF 002 = vendor material number"),
    (lambda g: sub1(r"<E1EDK04 SEGMENT=\"1\">.*?</E1EDK04>", "", g), "<IDOC> contains: <EDI_DC40>"),
    (lambda g: sub1(r"<NETWR>([\d.]+)</NETWR>", lambda m: f"<NETWR>{float(m.group(1)) + 1:.2f}</NETWR>", g),
     "NETWR = MENGE * VPREI / PEINH"),
])
def test_hint_per_error_type(corrupt, expected):
    assert expected in feedback(check(corrupt(gold())), hints=True)


def test_grounding_hint_and_dedup():
    ex_rec, _ = pick_example(TRAIN_LAYOUTS, sample_order)
    rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random("other-order"))
    fb = feedback(check(render_gold(ex_rec), user_prompt(text)), hints=True, max_messages=20)
    assert "belong to a different order" in fb
    assert fb.count("Hint:") == len(set(l.split("Hint: ")[1] for l in fb.splitlines() if "Hint: " in l))


def test_compute_score_hints_entry_point():
    from reward import compute_score_hints
    out = sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>STK</MENEE>", gold())
    r1 = compute_score("orders", out, None, {"problem": "x"})
    r2 = compute_score_hints("orders", out, None, {"problem": "x"})
    assert r1["score"] == r2["score"] and set(r1) == set(r2) == EXPECTED_KEYS
    assert "Hint" not in r1["feedback"] and "Hint" in r2["feedback"]


# ------------------------------------------------------------- feedback v3 (name the fix, lenient parse)

def fb3(out, text=None):
    return feedback(check(out, text, lenient=True), hints=False, style="v3")


@pytest.mark.parametrize("corrupt,expected,not_expected", [
    (lambda g: sub1(r"<VPREI>(\d+)\.(\d+)</VPREI>", r"<VPREI>\1,\2</VPREI>", g), "write ", "found"),
    (lambda g: sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>Stück</MENEE>", g), "write PCE", "Stück"),
    (lambda g: sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>ST</MENEE>", g), "write PCE", "'ST'"),
    (lambda g: sub1(r"<IDOCTYP>ORDERS05", "<IDOCTYP>ORDERS", g), "<IDOCTYP> must be ORDERS05.", "found"),
    (lambda g: sub1(r"<CREDAT>(\d{4})(\d{2})(\d{2})</CREDAT>", r"<CREDAT>\3.\2.\1</CREDAT>", g), "write 20", "found"),
    (lambda g: sub1(r"(<SUMID>001</SUMID>\s*<SUMME>)\d+", r"\g<1>7", g), "number of items: write 2", "found 7"),
    (lambda g: sub1(r"<NETWR>([\d.]+)</NETWR>", lambda m: f"<NETWR>{float(m.group(1)) + 1:.2f}</NETWR>", g),
     "<NETWR> must be MENGE * VPREI / PEINH", "but <NETWR> is"),
])
def test_v3_names_fix_not_wrong_value(corrupt, expected, not_expected):
    fb = fb3(corrupt(gold()))
    line = next(l for l in fb.splitlines() if l.startswith("- ["))
    assert expected in fb and not_expected not in line, fb


def test_v3_decimal_fix_value():
    g = gold()
    v = re.search(r"<VPREI>(\d+)\.(\d+)</VPREI>", g)
    out = g.replace(v.group(0), f"<VPREI>{v.group(1)},{v.group(2)}</VPREI>", 1)
    assert f"write {v.group(1)}.{v.group(2)}." in fb3(out)


def test_v3_ampersand_fix_and_lenient_reveals_other_errors():
    out = sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>Kessler & Vogt GmbH</NAME1>", gold())
    out = sub1(r"<MENEE>[A-Z]+</MENEE>", "<MENEE>STK</MENEE>", out)
    strict = check(out)
    assert strict.rules[0].passed is False and strict.rules[2].passed is None
    lenient = check(out, lenient=True)
    assert lenient.rules[0].passed is False and lenient.rules[2].passed is False and not lenient.all_passed
    fb = fb3(out)
    assert "Kessler &amp; Vogt GmbH" in fb and "write PCE" in fb and "could not be checked" not in fb
    # v1 unchanged: only the parse error, plus the 'could not be checked' line
    fb1 = feedback(strict)
    assert "could not be checked" in fb1 and "MENEE" not in fb1


def test_v3_grounding_does_not_quote_number():
    ex_rec, _ = pick_example(TRAIN_LAYOUTS, sample_order)
    rec, text = sample_order(TRAIN_LAYOUTS[1], random.Random("other-order-2"))
    n = rec["customer"]["number"]
    bad = ex_rec["customer"]["number"]
    out = render_gold(rec).replace(f"<SNDPRN>{n}</SNDPRN>", f"<SNDPRN>{bad}</SNDPRN>")
    out = out.replace(f"<PARTN>{n}</PARTN>", f"<PARTN>{bad}</PARTN>")
    fb = fb3(out, user_prompt(text))
    assert "<SNDPRN> (customer number) does not appear in the order text" in fb and bad not in fb


def test_compute_score_v3_same_score_and_keys():
    from reward import compute_score_v3
    g = gold()
    outs = [g, sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>A & B</NAME1>", g), sub1(r"</NETWR>", "", g), ""]
    for o in outs:
        a = compute_score("orders", o, g, {"problem": "x"})
        b = compute_score_v3("orders", o, g, {"problem": "x"})
        assert set(a) == set(b) == EXPECTED_KEYS
        assert {k: v for k, v in a.items() if k != "feedback"} == {k: v for k, v in b.items() if k != "feedback"}
        assert (a["feedback"] == "") == (b["feedback"] == "")


# ------------------------------------------------------------- feedback v4 (arithmetic names no value)

def fb4(out, text=None):
    return feedback(check(out, text, lenient=True), hints=False, style="v4")


def test_v4_item_arithmetic_names_no_value():
    g = gold()
    m = re.search(r"<MENGE>([^<]*)</MENGE>\s*<MENEE>[^<]*</MENEE>\s*<VPREI>([^<]*)</VPREI>\s*<PEINH>1</PEINH>", g)
    assert m, "gold item with PEINH 1 expected for seed 0"
    out = g.replace(m.group(0), m.group(0).replace("<PEINH>1</PEINH>", "<PEINH>100</PEINH>"), 1)
    fb = fb4(out)
    line = next(l for l in fb.splitlines() if "MENGE * VPREI / PEINH" in l)
    assert "does not equal <NETWR>" in line and "PEINH is the price unit" in line
    assert not re.search(r"\d+\.\d+|= \d|/ 100", line), line          # no computed or quoted values
    assert "must be MENGE * VPREI / PEINH =" in fb3(out)                # v3 still prescribes a value


def test_v4_tax_total_count_name_no_value():
    out = sub1(r"<NETWR>([\d.]+)</NETWR>", lambda m: f"<NETWR>{float(m.group(1)) + 1:.2f}</NETWR>", gold())
    out = sub1(r"(<SUMID>001</SUMID>\s*<SUMME>)\d+", r"\g<1>7", out)
    fb = fb4(out)
    for l in fb.splitlines():
        if "[arithmetic" in l:
            assert not re.search(r"\d+\.\d+", l), l
    assert "number of <E1EDP01> segments" in fb and "write 2" not in fb


def test_v4_other_messages_as_v3():
    out = sub1(r"<VPREI>(\d+)\.(\d+)</VPREI>", r"<VPREI>\1,\2</VPREI>", gold())
    assert fb4(out) == fb3(out)


def test_compute_score_v4_same_score_and_keys():
    from reward import compute_score_v4
    g = gold()
    for o in [g, sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>A & B</NAME1>", g), sub1(r"</NETWR>", "", g), ""]:
        a = compute_score("orders", o, g, {"problem": "x"})
        b = compute_score_v4("orders", o, g, {"problem": "x"})
        assert set(a) == set(b) == EXPECTED_KEYS
        assert {k: v for k, v in a.items() if k != "feedback"} == {k: v for k, v in b.items() if k != "feedback"}


# ------------------------------------------------------------- feedback v5 (reminders from the order text)

def test_v5_reminders_present_even_when_not_violated():
    rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random("v5"), allow_amp=True)
    while "&" not in text:  # need an order with '&'
        rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random(f"v5-{random.random()}"))
    out = render_gold(rec)  # correct '&amp;'
    out = sub1(r"<IDOCTYP>ORDERS05", "<IDOCTYP>ORDERS", out)  # fails for an unrelated reason
    fb = feedback(check(out, user_prompt(text), lenient=True), hints=True, style="v5", order_text=user_prompt(text))
    assert "Always follow these rules for this order" in fb and "'&amp;'" in fb
    assert "PEINH is the price unit: 1" in fb
    # v4 for the same output does not mention '&'
    assert "&amp;" not in feedback(check(out, user_prompt(text), lenient=True), hints=True, style="v4")


def test_v5_no_reminders_without_failure_and_no_amp_rule_without_amp():
    rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random("v5b"), allow_amp=False)
    g = render_gold(rec)
    assert feedback(check(g, user_prompt(text)), style="v5", order_text=user_prompt(text)) == ""
    bad = sub1(r"<IDOCTYP>ORDERS05", "<IDOCTYP>ORDERS", g)
    fb = feedback(check(bad, user_prompt(text)), style="v5", order_text=user_prompt(text))
    assert "&amp;" not in fb


def test_compute_score_v5_same_score_and_keys():
    from reward import compute_score_v5
    g = gold()
    for o in [g, sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>A & B</NAME1>", g), sub1(r"</NETWR>", "", g), ""]:
        a = compute_score("orders", o, g, {"problem": "Order text: A & B, 1,5 Stück"})
        b = compute_score_v5("orders", o, g, {"problem": "Order text: A & B, 1,5 Stück"})
        assert set(a) == set(b) == EXPECTED_KEYS
        assert {k: v for k, v in a.items() if k != "feedback"} == {k: v for k, v in b.items() if k != "feedback"}
        if b["feedback"]:
            assert "Write every '&' inside values as '&amp;'." in b["feedback"]


# ------------------------------------------------------------- feedback v6 (localise the wrong field via the order text)

from decimal import Decimal  # noqa: E402

from orders.checker import _rewrite_v6, order_numbers, peinh_reminder  # noqa: E402

ALL_ONE = "All prices in this order are per 1 unit"


def _orders(n=40):
    for layout in ALL_LAYOUTS:
        for s in range(n):
            rec, text = sample_order(layout, random.Random(f"v6-{layout.name}-{s}"))
            yield layout, rec, user_prompt(text)


def test_v6_peinh_reminder_never_claims_all_one_wrongly():
    n_all_one = n_eligible = 0
    for layout, rec, text in _orders():
        has_pe = any(it["price_unit"] != 1 for it in rec["items"])
        r = peinh_reminder(text)
        if has_pe:
            assert not r.startswith(ALL_ONE), (layout.name, rec["order_number"])
        else:
            n_eligible += 1
            n_all_one += r.startswith(ALL_ONE)
    assert n_all_one > 0.3 * n_eligible  # informative for a good share of all-1 orders


def _item_msg(rec, k, pe_out, net_out=None):
    it = rec["items"][k - 1]
    q, p = it["quantity"], it["price"]
    n = it["net_value"] if net_out is None else net_out
    calc = q * p / pe_out
    return f"Item {k}: MENGE * VPREI / PEINH = {q} * {p} / {pe_out} = {calc:.2f}, but <NETWR> is {n}."


def test_v6_names_the_correct_price_unit_and_never_a_wrong_one():
    named = total = 0
    for layout, rec, text in _orders():
        for k, it in enumerate(rec["items"], 1):
            for wrong in (1, 10, 100):
                if wrong == it["price_unit"] or abs(it["quantity"] * it["price"] / wrong - it["net_value"]) <= Decimal("0.01"):
                    continue
                total += 1
                out = _rewrite_v6(_item_msg(rec, k, wrong), text)
                m = re.search(r"<PEINH> must be (\d+)", out)
                if m:
                    named += 1
                    assert int(m.group(1)) == it["price_unit"], (layout.name, out)
                # the student's wrong price unit is never quoted or prescribed
                assert not re.search(rf"/ {wrong}\b|must be {wrong}\b", out), out
    assert named > 0.8 * total, (named, total)


def test_v6_names_a_net_value_that_is_not_in_the_order():
    rec, text = next((r, t) for _, r, t in _orders(5))
    it = rec["items"][0]
    bad_net = it["net_value"] + Decimal("1.00")
    assert bad_net not in order_numbers(text)
    out = _rewrite_v6(_item_msg(rec, 1, it["price_unit"], bad_net), text)
    assert "<NETWR> does not appear in the order text" in out


def test_order_numbers_parses_german_formats():
    nums = order_numbers("Nettopreis 1.634,73 100ST 16,35 Menge 12,000 ST am 09.05.2026, Pos 10")
    assert {Decimal("1634.73"), Decimal("16.35"), Decimal("12"), Decimal("10"), Decimal("100")} <= nums
    assert Decimal("9.05") not in nums and Decimal("2026") not in nums


def test_compute_score_v6_same_score_and_keys():
    from reward import compute_score_v6
    g = gold()
    for o in [g, sub1(r"<NAME1>[^<]*</NAME1>", "<NAME1>A & B</NAME1>", g), sub1(r"</NETWR>", "", g), ""]:
        a = compute_score("orders", o, g, {"problem": "Order text: A & B, 1,5 Stück"})
        b = compute_score_v6("orders", o, g, {"problem": "Order text: A & B, 1,5 Stück"})
        assert set(a) == set(b) == EXPECTED_KEYS
        assert {k: v for k, v in a.items() if k != "feedback"} == {k: v for k, v in b.items() if k != "feedback"}
