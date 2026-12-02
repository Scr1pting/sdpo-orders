"""Reward and feedback for the JSON run (reward.compute_score_json, orders/jsonfeedback.py)."""
import copy
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.assignment import decisions  # noqa: E402
from orders.checker import check  # noqa: E402
from orders.jsoncontrol import json_to_idoc  # noqa: E402
from orders.layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order  # noqa: E402
from orders.prompt import record_to_json, user_prompt  # noqa: E402
from orders.record import render_gold  # noqa: E402
from orders.spec import SPEC  # noqa: E402
from reward import EXPECTED_KEYS_JSON, EXPECTED_KEYS_V7, compute_score_json  # noqa: E402

TAG = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(SPEC, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
ANY_TAG = re.compile(r"</?[A-Z][A-Z0-9_]*>")
PRICE_UNIT = "price_unit is the price unit"


def _orders(n=40):
    for layout in TRAIN_LAYOUTS + HELDOUT_LAYOUTS:
        for s in range(n):
            rec, text = sample_order(layout, random.Random(f"json-{layout.name}-{s}"))
            yield layout, rec, user_prompt(text), render_gold(rec)


def score(obj_or_str, prompt, gold):
    s = obj_or_str if isinstance(obj_or_str, str) else json.dumps(obj_or_str, ensure_ascii=False, indent=1)
    return compute_score_json("orders", s, gold, {"problem": prompt})


def assert_clean(r):
    fb = r["feedback"]
    assert set(r) == EXPECTED_KEYS_JSON
    assert not TAG.search(fb) and not ANY_TAG.search(fb), fb
    assert "IDoc" not in fb, fb
    assert fb.count(PRICE_UNIT) <= 1 and fb.count("unit code") + fb.count("Unit codes") <= 1, fb
    assert fb.count("YYYYMMDD") <= 1, fb
    if r["score"] == 1.0:
        assert fb == ""
    else:
        assert fb.startswith("Automatic check of your JSON found these problems:\n- ["), fb
        problems = fb.split("\nAlways follow these rules for this order:")[0].splitlines()[1:]
        assert 1 <= len(problems) <= 9, fb


# ------------------------------------------------------------- gold: zero false rejections

def test_gold_json_scores_1():
    for layout, rec, prompt, gold in _orders():
        obj = record_to_json(rec)
        assert json_to_idoc(obj) == gold
        for s in (json.dumps(obj, ensure_ascii=False, indent=1), json.dumps(obj)):
            r = compute_score_json("orders", s, gold, {"problem": prompt})
            assert r["score"] == 1.0 and r["feedback"] == "", (layout.name, r["feedback"])
            assert r["r_json"] == 1.0 and r["field_acc"] == 1.0 and r["swap_rate"] == 0.0
            assert set(r) == EXPECTED_KEYS_JSON
        bad = [(c, m) for c, ok, m in decisions(ET.fromstring(gold), prompt, party=True) if not ok]
        assert not bad, (layout.name, bad)


# ------------------------------------------------------------- keys

def _swap_parties(obj):
    o = copy.deepcopy(obj)
    o["customer"], o["supplier"] = o["supplier"], o["customer"]
    return o


def test_key_set_identical():
    layout, rec, prompt, gold = next(_orders(1))
    obj = record_to_json(rec)
    wrong = copy.deepcopy(obj)
    wrong["items"][0]["quantity"] = wrong["items"][0]["quantity"] + 1
    cases = [json.dumps(obj), json.dumps(obj)[:-3], json.dumps(wrong), json.dumps(_swap_parties(obj)), "",
             "```json\n" + json.dumps(obj, indent=1) + "\n```", "Here is the JSON:\n" + json.dumps(obj), "[1, 2]",
             json.dumps({**obj, "order_date": "09.05.2026"}), "[" * 5000,
             # inputs that made the checker raise before value_problems existed
             json.dumps(obj).replace(json.dumps(obj["customer"]["city"]), '"\\ud800"', 1),
             json.dumps({**obj, "tax_rate": 1e30}),
             json.dumps({**obj, "items": [{**obj["items"][0], "quantity": 1e30}] + obj["items"][1:]}),
             json.dumps({**obj, "items": [{**obj["items"][0], "price": 1e300}] + obj["items"][1:]})]
    scores = []
    for c in cases:
        r = compute_score_json("orders", c, gold, {"problem": prompt})
        assert set(r) == EXPECTED_KEYS_JSON == EXPECTED_KEYS_V7 | {"r_json"}
        assert all(isinstance(r[k], float) for k in r if k != "feedback") and isinstance(r["feedback"], str)
        assert_clean(r)
        scores.append(r["score"])
    assert scores[0] == 1.0 and scores[5] == 1.0  # a ```json fence is fine
    assert all(s == 0.0 for i, s in enumerate(scores) if i not in (0, 3, 5)), scores
    assert compute_score_json("orders", None, gold, {"problem": prompt})["score"] == 0.0


def test_checker_crash_scores_0(monkeypatch):
    import reward
    layout, rec, prompt, gold = next(_orders(1))

    def boom(*a, **k):
        raise ArithmeticError("boom")
    monkeypatch.setattr(reward, "check", boom)
    r = compute_score_json("orders", json.dumps(record_to_json(rec)), gold, {"problem": prompt})
    assert set(r) == EXPECTED_KEYS_JSON and r["score"] == 0.0 and r["r_json"] == 1.0
    assert r["feedback"].startswith("Automatic check of your JSON found these problems:\n- [JSON] ")


# ------------------------------------------------------------- party check

def test_party_swap_is_caught():
    caught, total = defaultdict(int), defaultdict(int)
    for layout, rec, prompt, gold in _orders():
        r = score(_swap_parties(record_to_json(rec)), prompt, gold)
        assert_clean(r)
        total[layout.name] += 1
        if "Customer and supplier are swapped" in r["feedback"]:
            caught[layout.name] += 1
            assert r["score"] == 0.0 and r["r_assignment"] == 0.0
    for name in total:
        print(f"party swap caught: {name:16s} {caught[name]}/{total[name]}")
    assert sum(caught.values()) > 0


def test_party_flag_is_opt_in():
    layout, rec, prompt, gold = next(o for o in _orders() if o[0].name == "item_kv_blocks")
    swapped = json_to_idoc(_swap_parties(record_to_json(rec)))
    assert not any(c == "party" for c, _, _ in decisions(ET.fromstring(swapped), prompt))
    assert any(c == "party" and not ok for c, ok, _ in decisions(ET.fromstring(swapped), prompt, party=True))
    a, b = check(swapped, prompt, assignment=True), check(swapped, prompt, assignment=True, party=False)
    assert [(x.rule, x.passed, x.messages) for x in a.rules] == [(x.rule, x.passed, x.messages) for x in b.rules]
    assert a.all_passed and not check(swapped, prompt, assignment=True, party=True).all_passed


# ------------------------------------------------------------- feedback text

def _perturbations(obj, rec):
    it0 = obj["items"][0]

    def mod(f):
        o = copy.deepcopy(obj)
        f(o)
        return o

    def swap_mats(o):
        for it in o["items"]:
            it["customer_material"], it["vendor_material"] = it["vendor_material"], it["customer_material"]

    return {
        "quantity": mod(lambda o: o["items"][0].update(quantity=it0["quantity"] * 3 + 1)),
        "price_unit_100": mod(lambda o: o["items"][0].update(price_unit=100 if it0["price_unit"] == 1 else 1)),
        "price_unit_0": mod(lambda o: o["items"][0].update(price_unit=0)),
        "unit": mod(lambda o: o["items"][0].update(unit="Stück")),
        "currency": mod(lambda o: o.update(currency="€")),
        "country": mod(lambda o: o["supplier"].update(country="Deutschland")),
        "position_neg": mod(lambda o: o["items"][0].update(position=-1)),
        "name_empty": mod(lambda o: o["customer"].update(name="")),
        "material_empty": mod(lambda o: o["items"][0].update(vendor_material="")),
        "items_empty": mod(lambda o: o.update(items=[])),
        "tax": mod(lambda o: o.update(tax_amount=o["tax_amount"] + 5)),
        "total": mod(lambda o: o.update(total=o["total"] + 5)),
        "materials_swapped": mod(swap_mats),
        "parties_swapped": _swap_parties(obj),
        "positions": mod(lambda o: [it.update(position=it["position"] + 7) for it in o["items"]]),
        "street_name": mod(lambda o: o["customer"].update(street=o["customer"]["name"] + " | " + o["customer"]["street"])),
        "name_heading": mod(lambda o: o["supplier"].update(name="Bestellung")),
        "postal_number": mod(lambda o: o["customer"].update(number=o["customer"]["postal_code"])),
        "order_number": mod(lambda o: o.update(order_number="4500000000")),
        "material_ungrounded": mod(lambda o: o["items"][-1].update(customer_material="ZZ-999999")),
        "date": mod(lambda o: o.update(order_date="09.05.2026")),
        "delivery_date": mod(lambda o: o["items"][0].update(delivery_date="2026-13-45")),
        "infinity": mod(lambda o: o.update(tax_rate=float("inf"))),
        "control_char": mod(lambda o: o["customer"].update(city="Ulm\x01")),
        "surrogate": mod(lambda o: o["supplier"].update(street="Hafenstr. \ud800 4")),
        "huge": mod(lambda o: o["items"][0].update(quantity=1e30)),
        "string_number": mod(lambda o: o["items"][0].update(quantity=str(it0["quantity"]))),
        "missing_key": mod(lambda o: o.pop("total")),
        "unknown_key": mod(lambda o: o.update(net_total=1)),
    }


MUST_FAIL = {"quantity", "price_unit_0", "unit", "currency", "country", "position_neg", "name_empty",
             "material_empty", "items_empty", "tax", "total", "street_name", "name_heading", "order_number",
             "material_ungrounded", "date", "delivery_date", "infinity", "control_char", "string_number",
             "missing_key", "unknown_key", "surrogate", "huge"}


def test_feedback_is_json_only():
    seen = defaultdict(set)
    for k, (layout, rec, prompt, gold) in enumerate(_orders(4)):
        obj = record_to_json(rec)
        for name, o in _perturbations(obj, rec).items():
            r = score(o, prompt, gold)
            assert_clean(r)
            if name in MUST_FAIL:
                assert r["score"] == 0.0, (name, layout.name)
            seen[name].add(r["feedback"].split("\n")[1] if r["feedback"] else "")
        # several errors at once, also with a raw '&' in a name (irrelevant in JSON: no '&amp;' reminder)
        o = copy.deepcopy(obj)
        o["customer"]["name"] = "Zeller & Haas KG"
        o["items"][0]["price_unit"] = 100 if o["items"][0]["price_unit"] == 1 else 1
        o["items"][0]["unit"] = "Stk"
        o["tax_amount"] += 1
        r = score(o, prompt + " Stück", gold)
        assert_clean(r)
        assert "&amp;" not in r["feedback"]
        assert r["feedback"].count(PRICE_UNIT) == 1  # stated once, in the reminders
    for name in ("quantity", "tax", "total", "materials_swapped", "string_number", "missing_key", "date"):
        print(name, "->", sorted(seen[name])[:2])


def test_specific_translations():
    layout, rec, prompt, gold = next(o for o in _orders() if o[0].name == "item_kv_blocks")
    obj = record_to_json(rec)
    p = _perturbations(obj, rec)
    fb = {k: score(v, prompt, gold)["feedback"] for k, v in p.items()}
    assert "- [arithmetic] items[0]: quantity * price / price_unit does not equal net_value." in fb["quantity"]
    assert "- [arithmetic] tax_amount does not equal" in fb["tax"]
    assert "- [arithmetic] total does not equal" in fb["total"]
    assert "- [arithmetic] items[0].price_unit is 0; the price unit must be at least 1." in fb["price_unit_0"]
    assert "- [values] items[0].unit must be a unit code: write PCE." in fb["unit"] or \
        "- [values] items[0].unit must be one of" in fb["unit"]
    assert "- [values] currency must be a three-letter ISO currency code" in fb["currency"]
    assert "- [values] supplier.country must be a two-letter ISO country code" in fb["country"]
    assert "customer.country" not in fb["country"]
    assert "- [values] customer.name is empty." in fb["name_empty"] and "supplier.name" not in fb["name_empty"]
    assert "- [values] items[0].vendor_material is empty." in fb["material_empty"]
    assert "- [values] items is empty" in fb["items_empty"]
    assert "- [values] items[0].position must be a whole number" in fb["position_neg"]
    assert "- [field assignment] customer.street must contain only the street" in fb["street_name"]
    assert "- [field assignment] supplier.name must be the company name" in fb["name_heading"]
    assert "- [field assignment] Customer and supplier are swapped" in fb["parties_swapped"]
    assert "put it in vendor_material." in fb["materials_swapped"] or "put it in customer_material." in fb["materials_swapped"]
    assert "- [taken from the order text] order_number does not appear in the order text" in fb["order_number"]
    assert f"- [taken from the order text] items[{len(obj['items']) - 1}].customer_material does not appear" in fb["material_ungrounded"]
    assert "- [JSON] order_date must be a date YYYYMMDD: write 20260509." in fb["date"]
    assert "- [JSON] items[0].delivery_date must be a date YYYYMMDD" in fb["delivery_date"]
    assert "- [JSON] tax_rate must be a finite number." in fb["infinity"]
    assert "- [JSON] customer.city contains a control character" in fb["control_char"]
    assert "- [JSON] supplier.street contains a control character or invalid Unicode" in fb["surrogate"]
    assert "- [JSON] items[0].quantity is far too large" in fb["huge"]
    assert "- [JSON] items[0].quantity must be a number (no quotes" in fb["string_number"]
    assert "- [JSON] total is missing." in fb["missing_key"]
    assert "- [JSON] net_total is not a field of the schema; remove it." in fb["unknown_key"]
    assert "position (of each item, in order) must be the position numbers printed in the order: 10" in fb["positions"]
    # grounded: an ungrounded customer number is reported once, as customer.number (no role-less partner line)
    o = copy.deepcopy(obj)
    o["customer"]["number"] = "99999999"
    f = score(o, prompt, gold)["feedback"]
    assert f.count("customer.number does not appear in the order text") == 1 and "partner number" not in f, f
    # reminders: unit codes only if the order says Stück/St/Stk; dates and price unit always; no '&amp;'
    f = fb["tax"]
    rem = f.split("Always follow these rules for this order:\n")[1]
    assert PRICE_UNIT in rem and "YYYYMMDD" in rem and "&amp;" not in f
    assert ("Unit codes" in rem) == bool(re.search(r"(?i)\b(stück|stk|st|stck)\b", prompt))
    # stage-1 messages
    r = compute_score_json("orders", "", gold, {"problem": prompt})
    assert "- [JSON] The output is empty; expected one JSON object." in r["feedback"] and r["r_json"] == 0.0
    r = compute_score_json("orders", "Here is the JSON:\n" + json.dumps(obj), gold, {"problem": prompt})
    assert "- [JSON] There is text before the JSON object. Output only the JSON." in r["feedback"]
    r = compute_score_json("orders", json.dumps(obj) + "\nDone.", gold, {"problem": prompt})
    assert "- [JSON] There is text after the JSON object (line 2). Output only the JSON." in r["feedback"]
    r = compute_score_json("orders", json.dumps(obj, indent=1).replace('"total"', '"total",', 1), gold, {"problem": prompt})
    assert "- [JSON] The output is not valid JSON:" in r["feedback"] and "line" in r["feedback"]
    # at most 8 problem lines plus the '... and N more' line
    o = copy.deepcopy(obj)
    for role in ("customer", "supplier"):
        o[role] = {k: 1 for k in o[role]}
    r = score(o, prompt, gold)
    lines = r["feedback"].split("\nAlways follow")[0].splitlines()[1:]
    assert len(lines) == 9 and lines[-1].startswith("- ... and "), r["feedback"]


def test_errors_only_variant_has_no_reminders_and_same_score():
    from reward import compute_score_json, compute_score_json_errors_only
    import json as _json
    import random as _random
    from orders.layouts import TRAIN_LAYOUTS as _TL, sample_order as _so
    from orders.prompt import record_to_json as _rtj, user_prompt as _up
    from orders.record import render_gold as _rg
    rec, text = _so(_TL[0], _random.Random("nr-0"))
    obj = _rtj(rec)
    obj["items"][0]["price_unit"] = 100 if obj["items"][0]["price_unit"] == 1 else 1
    a = compute_score_json("orders", _json.dumps(obj), _rg(rec), {"problem": _up(text)})
    b = compute_score_json_errors_only("orders", _json.dumps(obj), _rg(rec), {"problem": _up(text)})
    assert a["score"] == b["score"] == 0.0 and set(a) == set(b)
    assert "Always follow" in a["feedback"] and "Always follow" not in b["feedback"]
