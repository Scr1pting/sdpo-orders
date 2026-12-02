"""Format spec of the compact ORDERS05 IDoc written by orders/idoc.py.

Every tag name occurs under exactly one parent, so the spec is keyed by tag.
`Seg` = element with child elements, `Leaf` = element holding a value.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Seg:
    parent: str | None
    children: dict[str, tuple[int, int | None]]  # child tag -> (min, max); max None = unbounded
    attrs: dict[str, str] = field(default_factory=dict)
    meaning: str = ""


@dataclass(frozen=True)
class Leaf:
    parent: str
    kind: str  # const | number | int | date | text | code
    value: str | None = None          # for const
    allowed: tuple[str, ...] = ()     # for code
    pattern: str | None = None        # for code given as regex
    meaning: str = ""


SEG = {"SEGMENT": "1"}

SPEC: dict[str, Seg | Leaf] = {
    "ORDERS05": Seg(None, {"IDOC": (1, 1)}),
    "IDOC": Seg("ORDERS05", {
        "EDI_DC40": (1, 1), "E1EDK01": (1, 1), "E1EDK03": (1, 1), "E1EDK04": (1, 1),
        "E1EDKA1": (2, 2), "E1EDP01": (1, None), "E1EDS01": (2, 2),
    }, {"BEGIN": "1"}),

    # control record
    "EDI_DC40": Seg("IDOC", {t: (1, 1) for t in [
        "DOCREL", "IDOCTYP", "MESTYP", "STDMES", "SNDPRT", "SNDPFC", "SNDPRN",
        "RCVPRT", "RCVPFC", "RCVPRN", "CREDAT"]}, SEG, "control record"),
    "DOCREL": Leaf("EDI_DC40", "const", "756"),
    "IDOCTYP": Leaf("EDI_DC40", "const", "ORDERS05"),
    "MESTYP": Leaf("EDI_DC40", "const", "ORDERS"),
    "STDMES": Leaf("EDI_DC40", "const", "ORDERS"),
    "SNDPRT": Leaf("EDI_DC40", "const", "KU"),
    "SNDPFC": Leaf("EDI_DC40", "const", "AG"),
    "SNDPRN": Leaf("EDI_DC40", "text", meaning="customer number (sender)"),
    "RCVPRT": Leaf("EDI_DC40", "const", "LI"),
    "RCVPFC": Leaf("EDI_DC40", "const", "LF"),
    "RCVPRN": Leaf("EDI_DC40", "text", meaning="supplier number (receiver)"),
    "CREDAT": Leaf("EDI_DC40", "date", meaning="order date"),

    # header
    "E1EDK01": Seg("IDOC", {"CURCY": (1, 1), "BELNR": (1, 1)}, SEG, "header data"),
    "CURCY": Leaf("E1EDK01", "code", pattern=r"[A-Z]{3}", meaning="currency, ISO code"),
    "BELNR": Leaf("E1EDK01", "text", meaning="order number"),
    "E1EDK03": Seg("IDOC", {"IDDAT": (1, 1), "DATUM": (1, 1)}, SEG, "header date"),
    "IDDAT": Leaf("E1EDK03", "const", "022", meaning="qualifier: order date"),
    "DATUM": Leaf("E1EDK03", "date", meaning="order date"),
    "E1EDK04": Seg("IDOC", {"MWSKZ": (1, 1), "MSATZ": (1, 1), "MWSBT": (1, 1)}, SEG, "header taxes"),
    "MWSKZ": Leaf("E1EDK04", "const", "W1"),
    "MSATZ": Leaf("E1EDK04", "number", meaning="tax rate in percent"),
    "MWSBT": Leaf("E1EDK04", "number", meaning="tax amount"),

    # partners: one AG (customer), one LF (supplier)
    "E1EDKA1": Seg("IDOC", {t: (1, 1) for t in [
        "PARVW", "PARTN", "NAME1", "STRAS", "ORT01", "PSTLZ", "LAND1"]}, SEG, "partner"),
    "PARVW": Leaf("E1EDKA1", "code", allowed=("AG", "LF"), meaning="AG = customer, LF = supplier"),
    "PARTN": Leaf("E1EDKA1", "text", meaning="partner number"),
    "NAME1": Leaf("E1EDKA1", "text", meaning="name"),
    "STRAS": Leaf("E1EDKA1", "text", meaning="street and house number"),
    "ORT01": Leaf("E1EDKA1", "text", meaning="city"),
    "PSTLZ": Leaf("E1EDKA1", "text", meaning="postal code"),
    "LAND1": Leaf("E1EDKA1", "code", pattern=r"[A-Z]{2}", meaning="country, ISO code"),

    # items
    "E1EDP01": Seg("IDOC", {
        "POSEX": (1, 1), "MENGE": (1, 1), "MENEE": (1, 1), "VPREI": (1, 1), "PEINH": (1, 1),
        "NETWR": (1, 1), "E1EDP20": (1, 1), "E1EDP19": (2, 2),
    }, SEG, "item"),
    "POSEX": Leaf("E1EDP01", "int", meaning="position number"),
    "MENGE": Leaf("E1EDP01", "number", meaning="quantity"),
    "MENEE": Leaf("E1EDP01", "code", allowed=("PCE", "MTR", "KGM"), meaning="unit: PCE piece, MTR metre, KGM kilogram"),
    "VPREI": Leaf("E1EDP01", "number", meaning="net price per price unit"),
    "PEINH": Leaf("E1EDP01", "int", meaning="price unit (price is per this many units)"),
    "NETWR": Leaf("E1EDP01", "number", meaning="item net value = MENGE * VPREI / PEINH"),
    "E1EDP20": Seg("E1EDP01", {"WMENG": (1, 1), "EDATU": (1, 1)}, SEG, "schedule line"),
    "WMENG": Leaf("E1EDP20", "number", meaning="quantity, same as MENGE"),
    "EDATU": Leaf("E1EDP20", "date", meaning="delivery date"),
    "E1EDP19": Seg("E1EDP01", {"QUALF": (1, 1), "IDTNR": (1, 1)}, SEG, "material number"),
    "QUALF": Leaf("E1EDP19", "code", allowed=("001", "002"),
                  meaning="001 = customer material number, 002 = vendor material number"),
    "IDTNR": Leaf("E1EDP19", "text", meaning="material number"),

    # summary
    "E1EDS01": Seg("IDOC", {"SUMID": (1, 1), "SUMME": (1, 1)}, SEG, "summary"),
    "SUMID": Leaf("E1EDS01", "code", allowed=("001", "002"),
                  meaning="001 = number of items, 002 = total including tax"),
    "SUMME": Leaf("E1EDS01", "number", meaning="value"),
}

# Qualifier groups: within one parent, the code leaves of these segments must
# take each listed value exactly once.
GROUPS = [
    # (parent segment, repeated child segment, code leaf, required values)
    ("IDOC", "E1EDKA1", "PARVW", ("AG", "LF")),
    ("E1EDP01", "E1EDP19", "QUALF", ("001", "002")),
    ("IDOC", "E1EDS01", "SUMID", ("001", "002")),
]


def describe_format() -> str:
    """Compact, human-readable tag list derived from SPEC (for the prompt)."""
    lines: list[str] = []

    def walk(tag: str, depth: int) -> None:
        node = SPEC[tag]
        pad = "  " * depth
        if isinstance(node, Seg):
            attrs = " ".join(f'{k}="{v}"' for k, v in node.attrs.items())
            occ = ""
            if node.parent is not None:
                lo, hi = SPEC[node.parent].children[tag]
                occ = f" [{lo}..{'n' if hi is None else hi}]" if (lo, hi) != (1, 1) else ""
            head = f"<{tag}{' ' + attrs if attrs else ''}>{occ}"
            lines.append(f"{pad}{head}{'  ' + node.meaning if node.meaning else ''}")
            for child in node.children:
                walk(child, depth + 1)
        else:
            if node.kind == "const":
                desc = f"always {node.value}"
            elif node.kind == "code" and node.allowed:
                desc = node.meaning or " | ".join(node.allowed)
            elif node.kind == "date":
                desc = f"{node.meaning}, YYYYMMDD"
            else:
                desc = node.meaning
            lines.append(f"{pad}<{tag}>  {desc}".rstrip())

    walk("ORDERS05", 0)
    return "\n".join(lines)
