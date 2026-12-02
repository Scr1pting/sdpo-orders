"""Field accuracy of a model IDoc against the gold IDoc (evaluation only)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from .checker import extract_xml, parse_number

HEADER = {  # field name -> path below IDOC
    "order_number": "E1EDK01/BELNR",
    "currency": "E1EDK01/CURCY",
    "order_date": "E1EDK03/DATUM",
    "tax_rate": "E1EDK04/MSATZ",
    "tax_amount": "E1EDK04/MWSBT",
}
PARTNER = ["PARTN", "NAME1", "STRAS", "ORT01", "PSTLZ", "LAND1"]
ITEM = {
    "position": "POSEX", "quantity": "MENGE", "unit": "MENEE", "price": "VPREI",
    "price_unit": "PEINH", "net_value": "NETWR", "delivery_date": "E1EDP20/EDATU",
}
NUMERIC = {"tax_rate", "tax_amount", "position", "quantity", "price", "price_unit", "net_value", "total", "n_items"}


def _txt(el: ET.Element | None, path: str) -> str | None:
    if el is None:
        return None
    v = el.findtext(path)
    return " ".join(v.split()) if v is not None else None


def extract(xml: str) -> dict | None:
    """Flat field dict, or None if the XML does not parse / has no IDOC."""
    try:
        root = ET.fromstring(extract_xml(xml))
    except ET.ParseError:
        return None
    idoc = root.find("IDOC") if root.tag == "ORDERS05" else None
    if idoc is None:
        return None
    f: dict = {k: _txt(idoc, p) for k, p in HEADER.items()}
    for p in idoc.findall("E1EDKA1"):
        role = {"AG": "customer", "LF": "supplier"}.get((p.findtext("PARVW") or "").strip())
        if role:
            for t in PARTNER:
                f[f"{role}.{t}"] = _txt(p, t)
    sums = {(s.findtext("SUMID") or "").strip(): _txt(s, "SUMME") for s in idoc.findall("E1EDS01")}
    f["total"] = sums.get("002")
    items = []
    for it in idoc.findall("E1EDP01"):
        d = {k: _txt(it, p) for k, p in ITEM.items()}
        mats = {(m.findtext("QUALF") or "").strip(): _txt(m, "IDTNR") for m in it.findall("E1EDP19")}
        d["customer_material"] = mats.get("001")
        d["vendor_material"] = mats.get("002")
        items.append(d)
    f["items"] = items
    f["n_items"] = str(len(items))
    return f


def _eq(name: str, a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    if name.split(".")[-1] in NUMERIC:
        x, y = parse_number(a), parse_number(b)
        return x is not None and y is not None and abs(x - y) < 0.005
    return a.casefold() == b.casefold()


def compare(gold_xml: str, out_xml: str) -> dict:
    """Returns field_acc (share of gold fields reproduced), swap_rate (share of
    gold items whose customer/vendor material numbers are exchanged), parsed,
    and the list of wrong field names."""
    gold = extract(gold_xml)
    assert gold is not None, "gold IDoc must parse"
    out = extract(out_xml)
    n_gold_items = len(gold["items"])
    scalar = [k for k in gold if k != "items"]
    n_fields = len(scalar) + n_gold_items * (len(ITEM) + 2)
    if out is None:
        return {"field_acc": 0.0, "swap_rate": 0.0, "parsed": False, "wrong": ["<unparseable>"], "n_fields": n_fields}
    wrong = [k for k in scalar if not _eq(k, gold[k], out.get(k))]
    swaps = 0
    for i, g in enumerate(gold["items"]):
        o = out["items"][i] if i < len(out["items"]) else {}
        for k in [*ITEM, "customer_material", "vendor_material"]:
            if not _eq(k, g[k], o.get(k)):
                wrong.append(f"item{i + 1}.{k}")
        if o and _eq("m", g["customer_material"], o.get("vendor_material")) and _eq("m", g["vendor_material"], o.get("customer_material")):
            swaps += 1
    return {
        "field_acc": 1 - len(wrong) / n_fields,
        "swap_rate": swaps / n_gold_items,
        "parsed": True,
        "wrong": wrong,
        "n_fields": n_fields,
    }
