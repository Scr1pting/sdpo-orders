"""Rule 6 'field assignment' (feedback v7). The rule itself must not use generator internals; the tests may."""
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.assignment import _postal_only, decisions, expected_positions, material_side, order_body  # noqa: E402
from orders.checker import check  # noqa: E402
from orders.layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order  # noqa: E402
from orders.prompt import user_prompt  # noqa: E402
from orders.record import render_gold  # noqa: E402
from reward import EXPECTED_KEYS, EXPECTED_KEYS_V7, compute_score, compute_score_v5, compute_score_v7  # noqa: E402


def _orders(n=40):
    for layout in TRAIN_LAYOUTS + HELDOUT_LAYOUTS:
        for s in range(n):
            rec, text = sample_order(layout, random.Random(f"v7-{layout.name}-{s}"))
            yield layout, rec, user_prompt(text), render_gold(rec)


def test_gold_never_fails_rule6():
    for layout, rec, prompt, gold in _orders():
        bad = [(c, m) for c, ok, m in decisions(ET.fromstring(gold), prompt) if not ok]
        assert not bad, (layout.name, bad)
        assert check(gold, prompt, assignment=True).all_passed, layout.name


def test_rule6_catches_swapped_material_numbers_somewhere():
    caught = total = 0
    for layout, rec, prompt, gold in _orders(10):
        swapped = gold.replace("<QUALF>001</QUALF>", "<QUALF>XXX</QUALF>").replace(
            "<QUALF>002</QUALF>", "<QUALF>001</QUALF>").replace("<QUALF>XXX</QUALF>", "<QUALF>002</QUALF>")
        total += 1
        caught += any(c == "material" and not ok for c, ok, _ in decisions(ET.fromstring(swapped), prompt))
    assert caught > 0.3 * total, (caught, total)


def test_unit_cases():
    t = "Pos Menge\n10 5 Stück\n   Ihre Art.-Nr.: M7000706\n   <Unsere Artikelnummer: 34474121>\n20 3 m\n"
    assert material_side("M7000706", t)[0] == "002"
    assert material_side("34474121", t)[0] == "001"
    assert material_side("4711", "Artikelnummer: 4711")[0] is None
    assert expected_positions(t, 2) == [10, 20]
    assert expected_positions("1 Stück\n10 Stück\n", 1) is None  # ambiguous -> not checked
    assert _postal_only("70173", "Anschrift: Bahnhofring 6, D-70173 Stuttgart")
    assert _postal_only("36037", "Kirchpark 75\n36037 Fulda\n")
    assert not _postal_only("17477", "Lief.-Nr.: 17477 Kd.-Nr.: 7171")
    assert order_body("Example:\n<<<\nA\n>>>\nOrder text:\n<<<\nB\n>>>") == "B"


def test_v7_keys_consistent_and_old_entry_points_unchanged():
    layout, rec, prompt, gold = next(_orders(1))
    swapped = re.sub(r"<POSEX>(\d+)</POSEX>", lambda m: f"<POSEX>{int(m.group(1)) + 7}</POSEX>", gold)
    for out in [gold, swapped, gold.replace("</NETWR>", ""), "", "<ORDERS05>"]:
        a = compute_score_v7("orders", out, gold, {"problem": prompt})
        assert set(a) == EXPECTED_KEYS_V7
        b = compute_score_v5("orders", out, gold, {"problem": prompt})
        assert set(b) == EXPECTED_KEYS and set(compute_score("orders", out, gold, {"problem": prompt})) == EXPECTED_KEYS
        assert len(check(out, prompt).rules) == 5


# ------------------------------------------------------------- feedback v8 (cleaned text)

def test_v8_feedback_is_clean():
    from reward import compute_score_v8
    layout, rec, prompt, gold = next(_orders(1))
    cases = [
        re.sub(r"<PEINH>1</PEINH>", "<PEINH>100</PEINH>", gold, count=1),         # arithmetic
        re.sub(r"<NAME1>[^<]*</NAME1>", "<NAME1>Zeller & Haas KG - Mühlenstr. 4</NAME1>", gold, count=1),  # raw &
        re.sub(r"<VPREI>([\d]+)\.(\d+)</VPREI>", r"<VPREI>\1,\2</VPREI>", gold, count=1),  # decimal comma
    ]
    for out in cases:
        r = compute_score_v8("orders", out, gold, {"problem": prompt + " & 1,5 Stück"})
        fb = r["feedback"]
        assert set(r) == EXPECTED_KEYS_V7
        assert "Hint:" not in fb
        assert fb.count("price unit") <= 1, fb
        assert fb.count("'&amp;'") <= 1 and fb.count("decimal point") <= 1, fb
        assert not re.search(r"(?<![<\w/])(MENGE|VPREI|PEINH|NETWR|QUALF)(?![\w>])", fb), fb
        assert "Mühlenstr" not in fb, fb  # the '&' message does not carry the rest of the line
        rem = fb.split("Always follow these rules for this order:")[-1]
        assert not ("'&amp;'" in rem and "raw '&'" in fb), fb  # a convention is stated once


def test_v9_errors_only_and_checker_ignores_appended_rules():
    from reward import compute_score_v8, compute_score_v9
    layout, rec, prompt, gold = next(_orders(1))
    for out in [gold, re.sub(r"<PEINH>1</PEINH>", "<PEINH>100</PEINH>", gold, count=1),
                re.sub(r"<NAME1>[^<]*</NAME1>", "<NAME1>A & B</NAME1>", gold, count=1), ""]:
        a = compute_score_v9("orders", out, gold, {"problem": prompt})
        b = compute_score_v8("orders", out, gold, {"problem": prompt})
        assert set(a) == EXPECTED_KEYS_V7
        assert {k: v for k, v in a.items() if k != "feedback"} == {k: v for k, v in b.items() if k != "feedback"}
        assert "Always follow" not in a["feedback"] and "Hint:" not in a["feedback"]


def test_v9p_same_keys_party_check_fires_on_swapped_names():
    from reward import compute_score_v9, compute_score_v9p
    n_fired = 0
    for layout, rec, prompt, gold in _orders(5):
        names = re.findall(r"<NAME1>([^<]*)</NAME1>", gold)
        swapped = gold.replace(names[0], "@@").replace(names[1], names[0]).replace("@@", names[1])
        for out in (gold, swapped, ""):
            a = compute_score_v9p("orders", out, gold, {"problem": prompt})
            assert set(a) == EXPECTED_KEYS_V7
        assert compute_score_v9p("orders", gold, gold, {"problem": prompt})["score"] == 1.0
        assert compute_score_v9("orders", swapped, gold, {"problem": prompt})["score"] == 1.0  # v9 does not see it
        n_fired += compute_score_v9p("orders", swapped, gold, {"problem": prompt})["score"] == 0.0
    assert n_fired > 0
