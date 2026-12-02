"""Writer for the gold ORDERS05 IDoc (segments: see NOTES.md).

The IDoc is built as a tree of (tag, attributes, value-or-children) and printed with two-space
indentation. Values are XML-escaped with markupsafe (so '&' becomes '&amp;').
"""
from __future__ import annotations

from markupsafe import escape

SEG = ' SEGMENT="1"'


def _leaf(tag: str, value) -> tuple:
    return (tag, "", str(value))


def _seg(tag: str, *children: tuple, attrs: str = SEG) -> tuple:
    return (tag, attrs, list(children))


def _partner(role: str, p: dict) -> tuple:
    return _seg("E1EDKA1", _leaf("PARVW", role), _leaf("PARTN", p["number"]), _leaf("NAME1", p["name"]),
                _leaf("STRAS", p["street"]), _leaf("ORT01", p["city"]), _leaf("PSTLZ", p["postal_code"]),
                _leaf("LAND1", p["country"]))


def _item(it: dict) -> tuple:
    return _seg("E1EDP01",
                _leaf("POSEX", it["position"]), _leaf("MENGE", it["quantity"]), _leaf("MENEE", it["unit"]),
                _leaf("VPREI", it["price"]), _leaf("PEINH", it["price_unit"]), _leaf("NETWR", it["net_value"]),
                _seg("E1EDP20", _leaf("WMENG", it["quantity"]), _leaf("EDATU", it["delivery_date"])),
                _seg("E1EDP19", _leaf("QUALF", "001"), _leaf("IDTNR", it["customer_material"])),
                _seg("E1EDP19", _leaf("QUALF", "002"), _leaf("IDTNR", it["vendor_material"])))


def tree(v: dict) -> tuple:
    """v: formatted order view (see orders.record.render_gold)."""
    control = _seg("EDI_DC40",
                   _leaf("DOCREL", 756), _leaf("IDOCTYP", "ORDERS05"), _leaf("MESTYP", "ORDERS"),
                   _leaf("STDMES", "ORDERS"), _leaf("SNDPRT", "KU"), _leaf("SNDPFC", "AG"),
                   _leaf("SNDPRN", v["customer"]["number"]), _leaf("RCVPRT", "LI"), _leaf("RCVPFC", "LF"),
                   _leaf("RCVPRN", v["supplier"]["number"]), _leaf("CREDAT", v["order_date"]))
    header = [
        _seg("E1EDK01", _leaf("CURCY", v["currency"]), _leaf("BELNR", v["order_number"])),
        _seg("E1EDK03", _leaf("IDDAT", "022"), _leaf("DATUM", v["order_date"])),
        _seg("E1EDK04", _leaf("MWSKZ", "W1"), _leaf("MSATZ", v["tax_rate"]), _leaf("MWSBT", v["tax_amount"])),
        _partner("AG", v["customer"]),
        _partner("LF", v["supplier"]),
    ]
    summary = [_seg("E1EDS01", _leaf("SUMID", "001"), _leaf("SUMME", len(v["items"]))),
               _seg("E1EDS01", _leaf("SUMID", "002"), _leaf("SUMME", v["total"]))]
    idoc = _seg("IDOC", control, *header, *[_item(it) for it in v["items"]], *summary, attrs=' BEGIN="1"')
    return ("ORDERS05", "", [idoc])


def _lines(node: tuple, depth: int) -> list[str]:
    tag, attrs, body = node
    pad = "  " * depth
    if isinstance(body, str):
        return [f"{pad}<{tag}{attrs}>{escape(body)}</{tag}>"]
    out = [f"{pad}<{tag}{attrs}>"]
    for child in body:
        out += _lines(child, depth + 1)
    return out + [f"{pad}</{tag}>"]


def write(v: dict) -> str:
    return "\n".join(_lines(tree(v), 0)) + "\n"
