"""Rule 6, "field assignment" (feedback v7).

Checks that use only the order text and general knowledge of German purchase orders and addresses: no
gold, and nothing from the generator (orders/layouts.py was deliberately not consulted for the vocabulary).
Every check decides only when the text is unambiguous; otherwise it says nothing ("not checked"), because a
false rejection would push the teacher away from a correct token.

  material   The order is written by the customer, so a material number right after a label with
             "Ihre"/"Lieferanten"/"Hersteller" is the supplier's (QUALF 002); after "Unsere"/"Kunden"/"Kd."
             it is the customer's (QUALF 001). Bare "Artikelnummer"/"Material-Nr." decides nothing.
  position   POSEX must be the position numbers printed at the start of the item lines, if the text
             contains exactly one of the sequences 1, 2, ..., n or 10, 20, ..., 10n there.
  street     STRAS contains no company name / legal form and no '|', and contains a house number.
  name       NAME1 is not a document heading (Bestellung, Lieferant, ...).
  postal     A partner number does not occur in the text only as a postal code ("D-70173", "70173 Stuttgart").
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

ROLE = {"AG": "customer", "LF": "supplier"}

_VENDOR = re.compile(r"(?i)\b(?:ihre?|lieferanten\w*|lief\.?|hersteller\w*|herst\.?)")
_CUSTOMER = re.compile(r"(?i)\b(?:unsere?|kunden\w*|kd\.?|eigene)")
_NUMBER_WORD = re.compile(r"(?i)(?:art|mat|teil|nr|nummer|no\b|kennung|ident)")
_LEGAL = re.compile(r"(?i)\b(?:gmbh|mbh|ag|kg|se|ohg|gbr|e\.\s?k\.?|ug|co\.)(?![\wäöüß])")
_HEADINGS = {
    "bestellung", "besteller", "lieferant", "lieferanschrift", "lieferadresse", "rechnungsanschrift",
    "rechnungsadresse", "kunde", "auftraggeber", "empfänger", "warenempfänger", "absender", "einkauf",
    "bestellnummer", "bestellschein", "auftrag", "seite", "lieferung", "purchase order", "order",
}
_POS_LINE = re.compile(r"^\s*(?:pos(?:ition)?\.?\s*:?\s*)?(\d{1,4})(?![\d.,:/])\b", re.I)


def order_body(order_text: str) -> str:
    blocks = re.findall(r"<<<\n?(.*?)\n?>>>", order_text, re.S)  # last block: a full chat prompt also
    return blocks[-1] if blocks else order_text                    # contains the worked example's order


def _occurrences(value: str, text: str):
    """Positions of value in text (spaces in the value may be any whitespace), as whole tokens."""
    parts = [re.escape(p) for p in value.split()]
    if not parts:
        return []
    pat = r"(?<![0-9A-Za-z])" + r"\s+".join(parts) + r"(?![0-9A-Za-z])"
    return [m.start() for m in re.finditer(pat, text)]


def _label_before(text: str, start: int) -> str:
    """The label text directly before a number on the same line (cut at the previous digit)."""
    line_start = text.rfind("\n", 0, start) + 1
    before = text[line_start:start]
    before = re.split(r"\d", before)[-1]  # never reach across another number
    return before[-40:].strip(" \t:#(<-")


def material_side(idtnr: str, text: str) -> tuple[str | None, str]:
    """('001' | '002' | None, label) for a material number, from the label right before it."""
    sides = set()
    label = ""
    for s in _occurrences(idtnr, text):
        lab = _label_before(text, s)
        if not _NUMBER_WORD.search(lab):
            continue
        v = [m.end() for m in _VENDOR.finditer(lab)]
        c = [m.end() for m in _CUSTOMER.finditer(lab)]
        if not v and not c:
            continue
        side = "002" if (max(v) if v else -1) > (max(c) if c else -1) else "001"
        sides.add(side)
        label = lab
    if len(sides) == 1:
        return sides.pop(), label
    return None, ""


def expected_positions(text: str, n_items: int) -> list[int] | None:
    starts = [int(m.group(1)) for line in text.splitlines() if (m := _POS_LINE.match(line))]

    def present(seq):
        it = iter(starts)
        return all(any(x == y for y in it) for x in seq)

    cands = [seq for seq in ([i for i in range(1, n_items + 1)], [10 * i for i in range(1, n_items + 1)])
             if present(seq)]
    return cands[0] if len(cands) == 1 else None


def _postal_only(value: str, text: str) -> bool:
    """True if a 4-5 digit value occurs in the text, and only as a postal code."""
    if not re.fullmatch(r"\d{4,5}", value):
        return False
    occ = _occurrences(value, text)
    if not occ:
        return False
    for s in occ:
        line_start = text.rfind("\n", 0, s) + 1
        before = text[line_start:s]
        after = text[s + len(value):s + len(value) + 40]
        country = re.search(r"\b[A-Z]{1,3}-$", before) is not None
        city = re.match(r"[ \t]+[A-ZÄÖÜ][a-zäöüß]{2,}(?![\w.\-])", after) is not None
        line_head = before.strip() == "" or before.rstrip().endswith(",")
        if not (country or (city and line_head)):
            return False
    return True


def _norm(s: str | None) -> str:
    return " ".join((s or "").split())


# party side (feedback for the JSON run): the company named after a supplier label is the supplier, the one
# after a customer label the customer. General German order vocabulary; only labels followed by ':' count.
_SUPPLIER_LABEL = re.compile(r"(?im)^\s*(?:lieferant(?:in)?|auftragnehmer|an)\s*:\s*(.*)$")
_CUSTOMER_LABEL = re.compile(r"(?im)^\s*(?:besteller(?:in)?|auftraggeber(?:in)?)\s*:\s*(.*)$")


def _label_name(rx: re.Pattern, text: str) -> str | None:
    """Company name after a label (same line, or the next non-empty line); None if absent or ambiguous."""
    names = set()
    lines = text.splitlines()
    for m in rx.finditer(text):
        cand = m.group(1).strip()
        if not cand:
            k = text.count("\n", 0, m.end())
            cand = next((l.strip() for l in lines[k + 1:k + 3] if l.strip()), "")
        cand = re.split(r"\s{2,}", cand)[0].strip()  # a second column on the same line is not part of the name
        if cand and not re.match(r"[\d+(]", cand):
            names.add(_fold(cand))
    return names.pop() if len(names) == 1 else None


def _fold(s: str) -> str:
    return " ".join(s.replace("&amp;", "&").casefold().split())


def party_decisions(idoc: ET.Element, text: str) -> list[tuple[str, bool, str]]:
    """Fails only on a clear swap: the output's customer name is the company named after a supplier label
    (or the other way round)."""
    names = {_norm(p.findtext("PARVW")): _fold(_norm(p.findtext("NAME1"))) for p in idoc.findall("E1EDKA1")}
    raw = {_norm(p.findtext("PARVW")): _norm(p.findtext("NAME1")) for p in idoc.findall("E1EDKA1")}

    def swapped(why: str) -> str:
        # name the target: the output's two company names, each under its correct role (both come from the
        # output itself, so no value is invented)
        return (f"Customer and supplier are swapped ({why}): {raw.get('LF', '')} is the customer and "
                f"{raw.get('AG', '')} is the supplier. Put each company's name, street, city, postal code and "
                "country under its own role.")
    out = []
    for role, other, rx, label in (("LF", "AG", _SUPPLIER_LABEL, "supplier"), ("AG", "LF", _CUSTOMER_LABEL, "customer")):
        want = _label_name(rx, text)
        if want is None or role not in names or other not in names:
            continue
        if names[role] == want:
            out.append(("party", True, ""))
        elif names[other] == want:
            out.append(("party", False, swapped(f"the order names the {label} explicitly")))
    if not out:
        # letterhead: the sender of an order (the customer) heads the document. Decide only if exactly one of
        # the output's two company names occurs in the first three non-empty lines.
        head = _fold(" ".join([l for l in text.splitlines() if l.strip()][:3]))
        c, s = names.get("AG"), names.get("LF")
        if c and s and c != s and len(c) > 3 and len(s) > 3 and ((c in head) != (s in head)):
            out.append(("party", c in head, swapped("the company in the letterhead at the top of the order is "
                                                    "the sender, i.e. the customer")))
    fails = [d for d in out if not d[1]]
    return fails[:1] or out


def decisions(root: ET.Element, order_text: str, party: bool = False) -> list[tuple[str, bool, str]]:
    """All decisions the rule can make on an output: (check, ok, message). Undecidable cases are absent."""
    idoc = root.find("IDOC") if root.tag == "ORDERS05" else None
    if idoc is None:
        return []
    text = order_body(order_text)
    out: list[tuple[str, bool, str]] = []

    items = idoc.findall("E1EDP01")
    for k, it in enumerate(items, 1):
        for seg in it.findall("E1EDP19"):
            q, v = _norm(seg.findtext("QUALF")), _norm(seg.findtext("IDTNR"))
            if not v or q not in ("001", "002"):
                continue
            side, label = material_side(v, text)
            if side is None:
                continue
            kind = "vendor" if side == "002" else "customer"
            out.append(("material", q == side,
                        f"Item {k}: in the order, {v} follows the label '{label}', so it is the {kind} material "
                        f"number: put it in the <E1EDP19> with <QUALF>{side}</QUALF>."))

    exp = expected_positions(text, len(items))
    if exp is not None:
        got = [_norm(it.findtext("POSEX")).lstrip("0") for it in items]
        ok = got == [str(x) for x in exp]
        out.append(("position", ok, "<POSEX> must be the position numbers printed in the order: "
                    + ", ".join(map(str, exp)) + "."))

    for p in idoc.findall("E1EDKA1"):
        role = ROLE.get(_norm(p.findtext("PARVW")), "partner")
        name, street, partn = _norm(p.findtext("NAME1")), _norm(p.findtext("STRAS")), _norm(p.findtext("PARTN"))
        if street:
            bad = ("|" in street or _LEGAL.search(street) is not None
                   or (len(name) > 3 and name.casefold() in street.casefold()) or not re.search(r"\d", street))
            out.append(("street", not bad, f"<STRAS> of the {role} must contain only the street and house "
                        "number, not the company name."))
        if name:
            n = re.sub(r"[^a-zäöüß ]", "", name.casefold()).strip()
            out.append(("name", n not in _HEADINGS, f"<NAME1> of the {role} must be the company name, not a "
                        "heading of the order document."))
        if partn and _postal_only(partn, text):
            out.append(("postal", False, f"<PARTN> of the {role} is a postal code from an address; use the "
                        f"{role} number given in the order."))
    if party:
        out += party_decisions(idoc, text)
    for tag, role in (("SNDPRN", "customer"), ("RCVPRN", "supplier")):
        v = _norm(idoc.findtext(f"EDI_DC40/{tag}"))
        if v and _postal_only(v, text):
            out.append(("postal", False, f"<{tag}> is a postal code from an address; use the {role} number "
                        "given in the order."))
    return out
