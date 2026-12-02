"""Every value the gold IDoc needs must be recoverable from each layout's text."""
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.layouts import (  # noqa: E402
    COUNTRY_PREFIX, CUST_MAT_LABELS, CUST_NO_LABELS, HELDOUT_LAYOUTS, MONTHS, SUPP_NO_LABELS,
    TRAIN_LAYOUTS, VEND_MAT_LABELS,
    date_long, date_month, date_short, money, qty, render_text, sample_order,
)
from orders.record import UNITS  # noqa: E402

ALL = TRAIN_LAYOUTS + HELDOUT_LAYOUTS
SEEDS = range(30)
COUNTRY_WORDS = {"DE": ["Deutschland", "Germany"], "AT": ["Österreich"], "CH": ["Schweiz"]}
ALL_UNITS = sorted({u for v in UNITS.values() for u in v}, key=len, reverse=True)


def num_re(s: str) -> str:
    """A number not glued to further digits (531,53 must not match 531,533/3)."""
    return r"(?<![\d.,])" + re.escape(s) + r"(?!\d|[.,]\d)"


def ident_re(s: str) -> str:
    """An identifier not embedded in a longer token (123-4567 vs 0123-4567)."""
    return r"(?<![\w.\-])" + re.escape(s) + r"(?![\w\-]|[.,]\d)"


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def date_re(d) -> str:
    return "|".join(num_re(f(d)) for f in (date_long, date_short)) + "|" + num_re(date_month(d))


def qty_unit_re(q, unit: str) -> str:
    forms = {qty(q)} | {qty(q, k) for k in (1, 2, 3)}
    units = "|".join(re.escape(u) for u in sorted(UNITS[unit], key=len, reverse=True))
    return r"(?:" + "|".join(num_re(f) for f in forms) + r")\s*(?:" + units + r")(?![A-Za-zäöüß])"


def price_unit_re(pe: int) -> str:
    """Markers like 'per 100', 'je 10 m', 'PE 100', '/100 St', '1.634,73 100ST',
    or a PE table column right after the price column."""
    p = str(pe)
    units = "|".join(re.escape(u) for u in ALL_UNITS)
    return (r"(?:\b(?:per|je|pro|PE|Preiseinheit):?\s*|/)" + p + r"(?![\d,])"
            r"|\d,\d\d\s+" + p + r"(?:\s?(?:" + units + r")(?![A-Za-zäöüß])|\s{2,})")


def country_ok(p: dict, text: str) -> bool:
    if has(ident_re(f"{COUNTRY_PREFIX[p['country']]}-{p['postal_code']}") + re.escape(f" {p['city']}"), text):
        return True
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if f"{p['postal_code']} {p['city']}" in line:
            near = line + " " + (lines[i + 1] if i + 1 < len(lines) else "")
            if any(w in near for w in COUNTRY_WORDS[p["country"]]):
                return True
    return False


def check_recoverable(rec: dict, text: str) -> list[str]:
    errs = []

    def need(ok: bool, what: str):
        if not ok:
            errs.append(what)

    need(has(ident_re(rec["order_number"]), text), "order number")
    need(has(date_re(rec["order_date"]), text), "order date")
    cu, su = rec["customer"], rec["supplier"]
    need(has(r"(?:" + "|".join(map(re.escape, CUST_NO_LABELS)) + r"):?\s*" + ident_re(cu["number"]), text),
         "labelled customer number")
    need(has(r"(?:" + "|".join(map(re.escape, SUPP_NO_LABELS)) + r"):?\s*" + ident_re(su["number"]), text),
         "labelled supplier number")
    for role, p in (("customer", cu), ("supplier", su)):
        for f in ("name", "street"):
            need(p[f] in text, f"{role} {f}")
        need(f"{p['postal_code']} {p['city']}" in text, f"{role} postal code + city")
        need(country_ok(p, text), f"{role} country")
    for it in rec["items"]:
        pos = it["position"]
        need(has(ident_re(it["customer_material"]), text), f"pos {pos} customer material")
        need(has(ident_re(it["vendor_material"]), text), f"pos {pos} vendor material")
        need(it["description"] in text, f"pos {pos} description")
        need(has(qty_unit_re(it["quantity"], it["unit"]), text), f"pos {pos} quantity+unit")
        need(has(num_re(money(it["price"])), text), f"pos {pos} price")
        need(has(num_re(money(it["net_value"])), text), f"pos {pos} net value")
        need(has(date_re(it["delivery_date"]), text), f"pos {pos} delivery date")
    for pe in (10, 100):
        expected = sum(it["price_unit"] == pe for it in rec["items"])
        found = len(re.findall(price_unit_re(pe), text))
        need(found == expected, f"price unit {pe}: {found} markers, {expected} items")
    need(has(num_re(money(rec["net_total"])), text), "net total")
    need(has(num_re(money(rec["tax_amount"])), text), "tax amount")
    need(has(num_re(money(rec["total"])), text), "total")
    need(has(r"(?<![\d,])" + str(int(rec["tax_rate"])) + r"(?:,0+)?\s?%", text), "tax rate")
    return errs


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_values_recoverable(layout):
    for seed in SEEDS:
        rec, text = sample_order(layout, random.Random(seed))
        assert rec["items"][0]["position"] == layout.pos_step
        errs = check_recoverable(rec, text)
        assert not errs, f"{layout.name} seed {seed}: {errs}\n{text}"


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
@pytest.mark.parametrize("n_items", [1, 3])
def test_size(layout, n_items):
    for seed in SEEDS:
        _, text = sample_order(layout, random.Random(seed), n_items=n_items)
        lines = text.count("\n")
        assert 15 <= lines <= 110, f"{layout.name} seed {seed}: {lines} lines"
        assert len(text) <= 1700, f"{layout.name} seed {seed}: {len(text)} chars"


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_deterministic(layout):
    for seed in range(5):
        a = sample_order(layout, random.Random(seed))
        b = sample_order(layout, random.Random(seed))
        assert a == b
        rec = a[0]
        assert render_text(layout, rec, random.Random(99)) == render_text(layout, rec, random.Random(99))


def test_heldout_differs_from_train():
    for seed in SEEDS:
        rec, _ = sample_order(TRAIN_LAYOUTS[0], random.Random(seed))
        train = {render_text(lay, rec, random.Random(seed)) for lay in TRAIN_LAYOUTS}
        for lay in HELDOUT_LAYOUTS:
            assert render_text(lay, rec, random.Random(seed)) not in train


def _month_date(text: str) -> bool:
    return has(r"\b\d{1,2}\. (?:" + "|".join(MONTHS) + r") \d{4}\b", text)


def _wide_row(rec: dict, text: str) -> bool:
    """Some line holds both material numbers, the quantity and the price."""
    for it in rec["items"]:
        for line in text.splitlines():
            if (it["customer_material"] in line and it["vendor_material"] in line
                    and money(it["price"]) in line and has(qty_unit_re(it["quantity"], it["unit"]), line)):
                return True
    return False


def test_heldout_arrangements_unseen_in_train():
    by_name = {lay.name: lay for lay in HELDOUT_LAYOUTS}
    for seed in SEEDS:
        for lay in TRAIN_LAYOUTS:
            rec, text = sample_order(lay, random.Random(seed))
            assert not _month_date(text), f"{lay.name} uses month-name dates"
            assert not _wide_row(rec, text), f"{lay.name} has a wide one-line row"
            assert "Position:" not in text, f"{lay.name} uses 'Position:' key-value items"
        rec, text = sample_order(by_name["item_kv_blocks"], random.Random(seed))
        assert _month_date(text) and "Position:" in text
        rec, text = sample_order(by_name["wide_table"], random.Random(seed))
        assert _wide_row(rec, text)


def _labels_re(labels: list[str]) -> str:
    return r"(?:" + "|".join(map(re.escape, labels)) + r"):?\s*"


def binding_errors(rec: dict, text: str) -> list[str]:
    """The label is the only thing telling customer from vendor material
    numbers, so check that each number sits under / after the right label."""
    errs = []
    lines = text.splitlines()
    for it in rec["items"]:
        cm, vm, pos = it["customer_material"], it["vendor_material"], it["position"]
        # inline 'Label: number' must never pair a number with the other side's label
        if has(_labels_re(VEND_MAT_LABELS) + ident_re(cm), text):
            errs.append(f"pos {pos}: customer material after a vendor label")
        if has(_labels_re(CUST_MAT_LABELS) + ident_re(vm), text):
            errs.append(f"pos {pos}: vendor material after a customer label")
        inline_c = has(_labels_re(CUST_MAT_LABELS) + ident_re(cm), text)
        inline_v = has(_labels_re(VEND_MAT_LABELS) + ident_re(vm), text)
        # padded tables: header cell above the number carries the label
        header = next((ln for ln in lines if ln.startswith("Pos  ")), None)
        if header is not None:
            heads = re.split(r"\s{2,}", header.strip())
            for ln in lines:
                cells = re.split(r"\s{2,}", ln.strip())
                if cells[0] != str(pos) or len(cells) < 4:
                    continue
                for value, family, inline in ((cm, CUST_MAT_LABELS, inline_c), (vm, VEND_MAT_LABELS, inline_v)):
                    if value in cells:
                        if heads[cells.index(value)] not in family:
                            errs.append(f"pos {pos}: {value} under column '{heads[cells.index(value)]}'")
                    elif not inline:
                        errs.append(f"pos {pos}: {value} neither in a labelled column nor labelled inline")
            continue
        # table_carryover: 'Pos MengeEinheit <label> Preis Betrag EUR'
        m = next((re.match(r"Pos MengeEinheit (.+) Preis Betrag EUR$", ln) for ln in lines
                  if ln.startswith("Pos MengeEinheit ")), None)
        if m is not None:
            row = next(ln for ln in lines if ln.startswith(f"{pos} ") and money(it["net_value"]) in ln)
            in_col, family = (cm, CUST_MAT_LABELS) if has(ident_re(cm), row) else (vm, VEND_MAT_LABELS)
            if m.group(1) not in family:
                errs.append(f"pos {pos}: {in_col} under column '{m.group(1)}'")
            if not (inline_c or inline_v):
                errs.append(f"pos {pos}: second material number not labelled inline")
            continue
        if not (inline_c and inline_v):
            errs.append(f"pos {pos}: material numbers not labelled inline")
    return errs


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_material_labels_bound_correctly(layout):
    for seed in SEEDS:
        rec, text = sample_order(layout, random.Random(seed))
        errs = binding_errors(rec, text)
        assert not errs, f"{layout.name} seed {seed}: {errs}\n{text}"


def test_binding_check_catches_swapped_labels():
    rec, text = sample_order(TRAIN_LAYOUTS[0], random.Random(0))
    it = rec["items"][0]
    swapped = text.replace(it["customer_material"], "@@").replace(it["vendor_material"], it["customer_material"])
    swapped = swapped.replace("@@", it["vendor_material"])
    assert binding_errors(rec, swapped)


def test_glued_total_alone_is_not_enough():
    """'1.585,822/2' must not count as the total; the clean copy is required."""
    lay = TRAIN_LAYOUTS[0]
    for seed in SEEDS:
        rec, text = sample_order(lay, random.Random(seed))
        if "Bestellwert brutto" in text:
            stripped = "\n".join(ln for ln in text.splitlines() if not ln.startswith("Bestellwert brutto"))
            assert any(ln.startswith(f"Gesamtbetrag {money(rec['total'])}") for ln in stripped.splitlines())
            assert "total" in check_recoverable(rec, stripped)
            return
    pytest.fail("no glued total in 30 seeds")
