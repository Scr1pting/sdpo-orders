"""Checker for model-generated ORDERS05 IDocs.

Uses only the model output (and, for a possible later rule, the order text);
never the gold IDoc. Rules:
  1 wellformed  - output is well-formed XML (parser line/column + message)
  2 tags        - only known tags, each under its allowed parent
  3 required    - required segments/fields present, counts, attributes,
                  constants, qualifier codes, value formats
  4 arithmetic  - item net values, quantities, item count, tax, total, and
                  cross-field consistency
  5 grounded    - identifiers (order number, partner numbers, material numbers)
                  occur verbatim in the order text. Added after run 89415 started
                  copying the worked example's customer number. Needs the order
                  text; without it the rule is "not checked" and does not count.
"""
from __future__ import annotations

import datetime as dt
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from .spec import GROUPS, SPEC, Leaf, Seg

RULES = [
    ("wellformed", "well-formed XML"),
    ("tags", "known tags and nesting"),
    ("required", "required segments, constants and value formats"),
    ("arithmetic", "arithmetic and consistency"),
    ("grounded", "values taken from the order text"),
]
# rule 6 (feedback v7 only, see orders/assignment.py); not part of RULES so v1-v6 keep their key set
ASSIGNMENT = ("assignment", "field assignment")
# identifiers that must occur verbatim in the order text: (path below IDOC, label)
GROUNDED = [
    ("E1EDK01/BELNR", "<BELNR> (order number)"),
    ("EDI_DC40/SNDPRN", "<SNDPRN> (customer number)"),
    ("EDI_DC40/RCVPRN", "<RCVPRN> (supplier number)"),
    ("E1EDKA1/PARTN", "<PARTN> (partner number)"),
    ("E1EDP01/E1EDP19/IDTNR", "<IDTNR> (material number)"),
]
TOL = Decimal("0.01")
_NUM = re.compile(r"-?\d+(\.\d+)?")
_INT = re.compile(r"\d+")
_FENCE = re.compile(r"```[a-zA-Z]*[ \t]*\n(.*?)\n?[ \t]*```", re.S)
_RAW_AMP = re.compile(r"&(?!amp;|lt;|gt;|quot;|apos;|#)")


@dataclass
class RuleResult:
    rule: str
    passed: bool | None  # None = not checked
    messages: list[str] = field(default_factory=list)


@dataclass
class CheckResult:
    rules: list[RuleResult]
    root: ET.Element | None = None

    @property
    def all_passed(self) -> bool:
        # rules 1-4 must pass; rule 5 (and rule 6, if checked) must not fail (None = not checked)
        return all(r.passed is True for r in self.rules[:4]) and all(r.passed is not False for r in self.rules[4:])

    def by_name(self, name: str) -> RuleResult:
        return next(r for r in self.rules if r.rule == name)


# ---------------------------------------------------------------- helpers

def extract_xml(output: str) -> str:
    """Strip surrounding whitespace and at most one Markdown code fence."""
    s = output.strip()
    m = _FENCE.fullmatch(s)
    return m.group(1).strip() if m else s


def parse_number(s: str | None) -> Decimal | None:
    if s is None:
        return None
    s = s.strip()
    if not _NUM.fullmatch(s):
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _fmt(x: Decimal) -> str:
    return format(x.quantize(Decimal("0.01")), "f")


def _short(s: str, n: int = 60) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


class _Ctx:
    """Human-readable location of an element, e.g. '<NETWR> in item 2'."""

    def __init__(self) -> None:
        self.item_index: dict[int, int] = {}

    def where(self, tag: str, item: int | None) -> str:
        return f"<{tag}> in item {item}" if item else f"<{tag}>"


def _add(msgs: list[str], m: str) -> None:
    if m not in msgs:
        msgs.append(m)


# ---------------------------------------------------------------- rules

def _rule_wellformed(output: str) -> tuple[RuleResult, ET.Element | None]:
    s = extract_xml(output)
    if not s:
        return RuleResult("wellformed", False, ["The output is empty; expected an <ORDERS05> XML document."]), None
    if not s.startswith("<"):
        return RuleResult("wellformed", False, [
            f"There is text before the XML root element: '{_short(s.splitlines()[0])}'. Output only the XML."]), None
    try:
        root = ET.fromstring(s)
    except ET.ParseError as e:
        line, col = e.position
        lines = s.splitlines()
        src = _short(lines[line - 1]) if 0 < line <= len(lines) else ""
        msg = str(e).split(":")[0]
        if msg.startswith("junk after document element"):
            text = f"There is text after the closing root tag (line {line}): '{src}'. Output only the XML."
        else:
            text = f"XML is not well-formed: {msg} at line {line}, column {col + 1}: '{src}'."
        return RuleResult("wellformed", False, [text]), None
    return RuleResult("wellformed", True), root


def _walk(root: ET.Element):
    """Yield (element, parent, item_number) for all elements below root."""
    stack = [(root, None, None)]
    while stack:
        el, parent, item = stack.pop()
        yield el, parent, item
        children = list(el)
        k = 0
        out = []
        for ch in children:
            ch_item = item
            if el.tag == "IDOC" and ch.tag == "E1EDP01":
                k += 1
                ch_item = k
            out.append((ch, el, ch_item))
        stack.extend(reversed(out))


def _rule_tags(root: ET.Element) -> RuleResult:
    msgs: list[str] = []
    if root.tag != "ORDERS05":
        _add(msgs, f"The root element must be <ORDERS05>, found <{root.tag}>.")
    for el, parent, item in _walk(root):
        if parent is None:
            continue
        node = SPEC.get(el.tag)
        loc = f" in item {item}" if item else ""
        if node is None:
            _add(msgs, f"Unknown tag <{el.tag}> inside <{parent.tag}>{loc}; this tag does not exist in ORDERS05.")
        elif node.parent != parent.tag:
            _add(msgs, f"<{el.tag}> is not allowed inside <{parent.tag}>{loc}; it belongs inside <{node.parent}>.")
        if isinstance(node, Leaf) and len(el):
            _add(msgs, f"<{el.tag}>{loc} must contain only a value, but contains <{el[0].tag}>.")
    return RuleResult("tags", not msgs, msgs)


def _check_leaf(el: ET.Element, node: Leaf, where: str, msgs: list[str]) -> None:
    v = (el.text or "").strip()
    if node.kind == "const":
        if v != node.value:
            _add(msgs, f"{where} must be {node.value}, found '{_short(v, 30)}'.")
    elif node.kind == "number":
        if parse_number(v) is None:
            hint = " (use '.' as decimal point, no thousands separator)" if re.search(r"\d,\d", v) else ""
            _add(msgs, f"{where} must be a number{hint}, found '{_short(v, 30)}'.")
    elif node.kind == "int":
        if not _INT.fullmatch(v):
            _add(msgs, f"{where} must be a whole number, found '{_short(v, 30)}'.")
    elif node.kind == "date":
        ok = bool(re.fullmatch(r"\d{8}", v))
        if ok:
            try:
                dt.date(int(v[:4]), int(v[4:6]), int(v[6:]))
            except ValueError:
                ok = False
        if not ok:
            _add(msgs, f"{where} must be a date in the form YYYYMMDD, found '{_short(v, 30)}'.")
    elif node.kind == "code":
        if node.allowed and v not in node.allowed:
            _add(msgs, f"{where} must be one of {', '.join(node.allowed)}; found '{_short(v, 30)}'.")
        elif node.pattern and not re.fullmatch(node.pattern, v):
            _add(msgs, f"{where} must be a code of the form {node.pattern}, found '{_short(v, 30)}'.")
    elif node.kind == "text":
        if not v:
            _add(msgs, f"{where} is empty.")


def _rule_required(root: ET.Element) -> RuleResult:
    msgs: list[str] = []
    ctx = _Ctx()
    if root.tag != "ORDERS05":
        return RuleResult("required", False, ["Required structure could not be checked: the root element is not <ORDERS05>."])
    for el, parent, item in _walk(root):
        node = SPEC.get(el.tag)
        # only check elements that sit at a valid position (rule 2 reports the rest)
        if node is None or (parent is None) != (node.parent is None):
            continue
        if parent is not None and node.parent != parent.tag:
            continue
        where = ctx.where(el.tag, item)
        if isinstance(node, Leaf):
            _check_leaf(el, node, where, msgs)
            continue
        for k, v in node.attrs.items():
            if el.get(k) != v:
                _add(msgs, f"<{el.tag}> needs the attribute {k}=\"{v}\".")
        counts: dict[str, int] = {}
        for ch in el:
            counts[ch.tag] = counts.get(ch.tag, 0) + 1
        for child, (lo, hi) in node.children.items():
            n = counts.get(child, 0)
            if n < lo:
                if n == 0:
                    _add(msgs, f"{where} is missing <{child}>.")
                else:
                    _add(msgs, f"{where} must contain <{child}> {lo} times, found {n}.")
            elif hi is not None and n > hi:
                _add(msgs, f"{where} must contain <{child}> {'exactly ' if lo == hi else 'at most '}{hi} time{'s' if hi > 1 else ''}, found {n}.")
    # qualifier groups
    idoc = root.find("IDOC")
    if idoc is not None:
        for parent_tag, seg, code, values in GROUPS:
            parents = [idoc] if parent_tag == "IDOC" else idoc.findall(parent_tag)
            for i, p in enumerate(parents, 1):
                found = [(s.findtext(code) or "").strip() for s in p.findall(seg)]
                if not found:
                    continue
                loc = f" in item {i}" if parent_tag == "E1EDP01" else ""
                for v in values:
                    if found.count(v) != 1 and all(f in values for f in found):
                        _add(msgs, f"Each {code} value {', '.join(values)} must occur exactly once among the <{seg}> segments{loc}; "
                                   f"found {', '.join(found)}.")
                        break
    return RuleResult("required", not msgs, msgs)


def _rule_arithmetic(root: ET.Element) -> RuleResult:
    msgs: list[str] = []
    idoc = root.find("IDOC") if root.tag == "ORDERS05" else None
    if idoc is None:
        return RuleResult("arithmetic", None, ["Arithmetic not checked: <IDOC> not found under <ORDERS05>."])

    items = idoc.findall("E1EDP01")
    net_sum = Decimal(0)
    net_ok = True
    for k, it in enumerate(items, 1):
        q, p, pe, n = (parse_number(it.findtext(t)) for t in ("MENGE", "VPREI", "PEINH", "NETWR"))
        if n is None:
            net_ok = False
        else:
            net_sum += n
        if None not in (q, p, pe, n):
            if pe == 0:
                _add(msgs, f"<PEINH> in item {k} is 0; the price unit must be at least 1.")
            else:
                calc = q * p / pe
                if abs(calc - n) > TOL:
                    _add(msgs, f"Item {k}: MENGE * VPREI / PEINH = {q} * {p} / {pe} = {_fmt(calc)}, but <NETWR> is {n}.")
        w = parse_number(it.findtext("E1EDP20/WMENG"))
        if q is not None and w is not None and w != q:
            _add(msgs, f"Item {k}: <WMENG> ({w}) must equal <MENGE> ({q}).")

    sums = {(s.findtext("SUMID") or "").strip(): parse_number(s.findtext("SUMME")) for s in idoc.findall("E1EDS01")}
    if sums.get("001") is not None and sums["001"] != len(items):
        _add(msgs, f"<SUMME> for SUMID 001 must be the number of items ({len(items)} <E1EDP01> segments), found {sums['001']}.")

    rate = parse_number(idoc.findtext("E1EDK04/MSATZ"))
    tax = parse_number(idoc.findtext("E1EDK04/MWSBT"))
    if net_ok and items:
        if rate is not None and tax is not None:
            calc = net_sum * rate / 100
            if abs(calc - tax) > TOL:
                _add(msgs, f"Tax: sum of NETWR {_fmt(net_sum)} * MSATZ {rate} / 100 = {_fmt(calc)}, but <MWSBT> is {tax}.")
        if tax is not None and sums.get("002") is not None:
            calc = net_sum + tax
            if abs(calc - sums["002"]) > TOL:
                _add(msgs, f"Total: sum of NETWR {_fmt(net_sum)} + MWSBT {tax} = {_fmt(calc)}, but <SUMME> for SUMID 002 is {sums['002']}.")

    credat = (idoc.findtext("EDI_DC40/CREDAT") or "").strip()
    datum = (idoc.findtext("E1EDK03/DATUM") or "").strip()
    if credat and datum and credat != datum:
        _add(msgs, f"<CREDAT> ({credat}) and <DATUM> in E1EDK03 ({datum}) must both be the order date.")
    partners = {(p.findtext("PARVW") or "").strip(): (p.findtext("PARTN") or "").strip() for p in idoc.findall("E1EDKA1")}
    for dc_tag, parvw in (("SNDPRN", "AG"), ("RCVPRN", "LF")):
        v = (idoc.findtext(f"EDI_DC40/{dc_tag}") or "").strip()
        if v and partners.get(parvw) and v != partners[parvw]:
            _add(msgs, f"<{dc_tag}> ({v}) must equal <PARTN> of the {parvw} partner ({partners[parvw]}).")
    return RuleResult("arithmetic", not msgs, msgs)


def _rule_grounded(root: ET.Element, order_text: str | None) -> RuleResult:
    if order_text is None:
        return RuleResult("grounded", None, ["Not checked: no order text given."])
    idoc = root.find("IDOC") if root.tag == "ORDERS05" else None
    if idoc is None:
        return RuleResult("grounded", None, ["Not checked: <IDOC> not found under <ORDERS05>."])
    text = " ".join(order_text.split())
    msgs: list[str] = []
    for path, label in GROUNDED:
        for el in idoc.findall(path):
            v = " ".join((el.text or "").split())
            if not v:
                continue  # empty values are reported by rule 3
            if not re.search(r"(?<![0-9A-Za-z])" + re.escape(v) + r"(?![0-9A-Za-z])", text):
                _add(msgs, f"{label} '{_short(v, 30)}' does not appear in the order text; copy it exactly from the order.")
    return RuleResult("grounded", not msgs, msgs)


# ---------------------------------------------------------------- entry points

def _rule_assignment(root: ET.Element, order_text: str | None, party: bool = False) -> RuleResult:
    from .assignment import decisions
    if order_text is None:
        return RuleResult("assignment", None, ["Not checked: no order text given."])
    ds = decisions(root, order_text, party=party)
    if not ds:
        return RuleResult("assignment", None)
    msgs: list[str] = []
    for _, ok, m in ds:
        if not ok:
            _add(msgs, m)
    return RuleResult("assignment", not msgs, msgs)


def check(output: str, order_text: str | None = None, lenient: bool = False,
          assignment: bool = False, party: bool = False) -> CheckResult:
    """lenient=True (for feedback v3): if the XML fails to parse but parses once raw '&' are
    escaped, rule 1 still fails, but rules 2-5 are checked on the escaped text, so the
    feedback can name the other errors too. Scores and metrics use the strict check.
    party=True (JSON run, opt-in): rule 6 also checks that customer and supplier are not swapped
    (orders.assignment.party_decisions); only has an effect with assignment=True."""
    r1, root = _rule_wellformed(output)
    if root is None and lenient:
        s = extract_xml(output)
        if s.startswith("<") and _RAW_AMP.search(s):
            try:
                root = ET.fromstring(_RAW_AMP.sub("&amp;", s))
            except ET.ParseError:
                root = None
    if root is None:
        rest = [RuleResult(name, None) for name, _ in RULES[1:]]
        if assignment:
            rest.append(RuleResult(ASSIGNMENT[0], None))
        return CheckResult([r1, *rest])
    rules = [r1, _rule_tags(root), _rule_required(root), _rule_arithmetic(root), _rule_grounded(root, order_text)]
    if assignment:
        rules.append(_rule_assignment(root, order_text, party=party))
    return CheckResult(rules, root)


def _hint(msg: str) -> str | None:
    """Instructive fix hint for a checker message (feedback v2), or None."""
    if msg.startswith("XML is not well-formed"):
        if _RAW_AMP.search(msg.split(": ", 1)[-1]):
            return "Inside values, write '&' as '&amp;'."
        return "Every <TAG> needs a matching </TAG>, closed in reverse order of opening; the document ends with </ORDERS05>."
    m = re.match(r"Unknown tag <(\w+)> inside <(\w+)>", msg)
    if m and isinstance(SPEC.get(m.group(2)), Seg):
        return f"Allowed inside <{m.group(2)}>: " + ", ".join(f"<{c}>" for c in SPEC[m.group(2)].children) + "."
    m = re.match(r"<(\w+)>.* is missing <(\w+)>", msg)
    if m and isinstance(SPEC.get(m.group(1)), Seg):
        return f"<{m.group(1)}> contains: " + ", ".join(f"<{c}>" for c in SPEC[m.group(1)].children) + "."
    if "must be a number" in msg:
        return "Numbers use '.' as decimal point and no thousands separator, e.g. 1634.73 for 1.634,73."
    if "must be a date" in msg:
        return "Dates are YYYYMMDD, e.g. 20260509 for 09.05.2026."
    if msg.startswith("<MENEE>"):
        return "PCE = piece (Stück, St, ST, Stk), MTR = metre (m), KGM = kilogram (kg)."
    if "SUMID" in msg or "<E1EDS01>" in msg:
        return "There are exactly two <E1EDS01>: SUMID 001 = number of items, SUMID 002 = total including tax."
    if "QUALF" in msg:
        return ("Each item has two <E1EDP19>: QUALF 001 = customer material number ('Unsere ...', 'Kunden...'), "
                "QUALF 002 = vendor material number ('Ihre ...', 'Hersteller...', 'Lieferanten...').")
    if "PARVW" in msg:
        return "There are two <E1EDKA1>: PARVW AG = customer (sender of the order), LF = supplier (addressee)."
    if "does not appear in the order text" in msg:
        return "Take these numbers from this order's text; the numbers in the worked example belong to a different order."
    if "MENGE * VPREI / PEINH" in msg or "<PEINH>" in msg:
        return "NETWR = MENGE * VPREI / PEINH, rounded to 2 decimals; PEINH is the price unit (100 if the price is per 100 pieces)."
    if msg.startswith("Tax:") or msg.startswith("Total:"):
        return "MWSBT = sum of NETWR * MSATZ / 100; SUMME for SUMID 002 = sum of NETWR + MWSBT."
    return None


_WHERE = r"(<\w+>(?: in item \d+)?)"
_UNIT_CODE = [(re.compile(r"(?i)^(st|stk|stck|stück|stueck|pce|pc|pcs)\.?$"), "PCE"),
              (re.compile(r"(?i)^(m|mtr|meter|metre)\.?$"), "MTR"),
              (re.compile(r"(?i)^(kg|kgm|kilogramm?)\.?$"), "KGM")]


def _to_dot_number(v: str) -> str | None:
    """'1.634,73' / '426,19' / '1 634,73' -> '1634.73'; None if not a German/English number."""
    v = v.strip().replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", v) or re.fullmatch(r"-?\d+,\d+", v):
        return v.replace(".", "").replace(",", ".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", v):
        return v.replace(",", "")
    return None


def _to_yyyymmdd(v: str) -> str | None:
    for pat, order in ((r"(\d{1,2})\.(\d{1,2})\.(\d{4})", "dmy"), (r"(\d{4})-(\d{2})-(\d{2})", "ymd"),
                       (r"(\d{1,2})\.(\d{1,2})\.(\d{2})", "dmy2")):
        m = re.fullmatch(pat, v.strip())
        if m:
            a, b, c = m.groups()
            y, mo, d = (a, b, c) if order == "ymd" else (c if order == "dmy" else "20" + c, b, a)
            try:
                return dt.date(int(y), int(mo), int(d)).strftime("%Y%m%d")
            except ValueError:
                return None
    return None


def _rewrite_v3(msg: str) -> str:
    """Feedback v3: name the fix instead of quoting the wrong value (the 1.7B teacher tends to
    copy quoted wrong values). Values are derived from the output itself, never from gold."""
    m = re.match(r"XML is not well-formed: .* at line (\d+), column \d+: '(.*)'\.$", msg)
    if m and _RAW_AMP.search(m.group(2)):
        return (f"XML is not well-formed at line {m.group(1)}: a raw '&' inside a value. "
                f"Write it as '&amp;': {_RAW_AMP.sub('&amp;', m.group(2))}")
    m = re.match(r"XML is not well-formed: (.*) at line (\d+), column (\d+): '.*'\.$", msg)
    if m:
        return f"XML is not well-formed: {m.group(1)} at line {m.group(2)}, column {m.group(3)}."
    if msg.startswith("There is text before the XML root element"):
        return "There is text before the XML root element <ORDERS05>. Output only the XML."
    if msg.startswith("There is text after the closing root tag"):
        return "There is text after the closing tag </ORDERS05>. Output only the XML."
    m = re.match(_WHERE + r" must be a number.*, found '(.*)'\.$", msg)
    if m:
        fix = _to_dot_number(m.group(2))
        return (f"{m.group(1)} must be a number with '.' as decimal point: write {fix}." if fix
                else f"{m.group(1)} must be a plain number with '.' as decimal point.")
    m = re.match(_WHERE + r" must be a whole number, found '(.*)'\.$", msg)
    if m:
        fix = _to_dot_number(m.group(2)) or m.group(2)
        ok = re.fullmatch(r"(\d+)(\.0+)?", fix or "")
        return (f"{m.group(1)} must be a whole number: write {ok.group(1)}." if ok
                else f"{m.group(1)} must be a whole number.")
    m = re.match(_WHERE + r" must be a date in the form YYYYMMDD, found '(.*)'\.$", msg)
    if m:
        fix = _to_yyyymmdd(m.group(2))
        return (f"{m.group(1)} must be a date YYYYMMDD: write {fix}." if fix
                else f"{m.group(1)} must be a date YYYYMMDD, e.g. 20260509.")
    m = re.match(_WHERE + r" must be one of (.*); found '(.*)'\.$", msg)
    if m:
        if m.group(1).startswith("<MENEE>"):
            code = next((c for p, c in _UNIT_CODE if p.match(m.group(3).strip())), None)
            if code:
                return f"{m.group(1)} must be a unit code: write {code}."
        return f"{m.group(1)} must be one of {m.group(2)}."
    m = re.match(_WHERE + r" must be a code of the form (.*), found '.*'\.$", msg)
    if m:
        return f"{m.group(1)} must be a code of the form {m.group(2)}."
    m = re.match(_WHERE + r" must be (\S+), found '.*'\.$", msg)
    if m:
        return f"{m.group(1)} must be {m.group(2)}."
    m = re.match(r"(<\w+> \([^)]*\)) '.*' does not appear in the order text; copy it exactly from the order\.$", msg)
    if m:
        return f"{m.group(1)} does not appear in the order text; take it from this order's text."
    m = re.match(r"Item (\d+): MENGE \* VPREI / PEINH = (.*) = (-?[\d.]+), but <NETWR> is .*\.$", msg)
    if m:
        return f"Item {m.group(1)}: <NETWR> must be MENGE * VPREI / PEINH = {m.group(2)} = {m.group(3)}."
    m = re.match(r"Item (\d+): <WMENG> \(.*\) must equal <MENGE> \((.*)\)\.$", msg)
    if m:
        return f"Item {m.group(1)}: <WMENG> must equal <MENGE>: write {m.group(2)}."
    m = re.match(r"<SUMME> for SUMID 001 must be the number of items \((\d+) <E1EDP01> segments\), found .*\.$", msg)
    if m:
        return f"<SUMME> for SUMID 001 must be the number of items: write {m.group(1)}."
    m = re.match(r"Tax: sum of NETWR (.*) \* MSATZ (.*) / 100 = (.*), but <MWSBT> is .*\.$", msg)
    if m:
        return f"<MWSBT> must be sum of NETWR {m.group(1)} * MSATZ {m.group(2)} / 100 = {m.group(3)}."
    m = re.match(r"Total: sum of NETWR (.*) \+ MWSBT (.*) = (.*), but <SUMME> for SUMID 002 is .*\.$", msg)
    if m:
        return f"<SUMME> for SUMID 002 must be sum of NETWR {m.group(1)} + MWSBT {m.group(2)} = {m.group(3)}."
    if msg.startswith("<CREDAT> ("):
        return "<CREDAT> and <DATUM> in E1EDK03 must both be the order date; they differ."
    m = re.match(r"<(SNDPRN|RCVPRN)> \(.*\) must equal <PARTN> of the (\w+) partner \(.*\)\.$", msg)
    if m:
        return f"<{m.group(1)}> must equal <PARTN> of the {m.group(2)} partner."
    return msg


def _rewrite_v4(msg: str) -> str:
    """Feedback v4 = v3, but arithmetic/consistency messages name no value. In v3 they prescribed a
    value computed from the other (possibly wrong) fields, e.g. 'NETWR must be 261 * 2.39 / 100 = 6.24'
    when PEINH=100 was the wrong field; the model then adjusted NETWR to the wrong PEINH (self-consistent
    but wrong). The checker cannot know which field is wrong, so v4 only names the inconsistency."""
    m = re.match(r"Item (\d+): MENGE \* VPREI / PEINH = .*, but <NETWR> is .*\.$", msg)
    if m:
        return (f"Item {m.group(1)}: MENGE * VPREI / PEINH does not equal <NETWR>. Take MENGE, VPREI, PEINH and "
                f"NETWR from the order text; PEINH is the price unit: 1, unless the order gives the price per 10 or per 100 units.")
    if msg.startswith("Tax: sum of NETWR"):
        return "<MWSBT> does not equal the sum of NETWR * MSATZ / 100. Take the tax rate and tax amount from the order text."
    if msg.startswith("Total: sum of NETWR"):
        return "<SUMME> for SUMID 002 does not equal the sum of NETWR + MWSBT. Take the total from the order text."
    if msg.startswith("<SUMME> for SUMID 001 must be the number of items"):
        return ("<SUMME> for SUMID 001 must equal the number of <E1EDP01> segments. "
                "Write exactly one <E1EDP01> per position of the order.")
    m = re.match(r"Item (\d+): <WMENG> \(.*\) must equal <MENGE> \(.*\)\.$", msg)
    if m:
        return f"Item {m.group(1)}: <WMENG> must equal <MENGE>; take the quantity from the order text."
    return _rewrite_v3(msg)


_DE_NUM = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d,]|\.\d)|(?<![\d.,])\d+(?:,\d+)?(?![\d,]|\.\d)")
# price-unit markers the layouts use ("Preis per 100 St", "je 10 m", "100ST", "PE 100", "EUR/100 ST", ...)
_PE_MARKER = re.compile(r"(?i)(?:\b(?:per|pro|je)\s+(?:10|100)\b|\bPE\s*:?\s*(?:10|100)\b|(?<![\d,.])(?:10|100)\s?(?:ST|Stk|St|Stück|M|Meter|KG)\b"
                        r"|/\s?(?:10|100)\s?(?:ST|Stk|St|Stück|m|kg)\b|Preiseinheit\s*:?\s*(?:10|100)\b)")
_PE_COLUMN = re.compile(r"(?m)(^|\s)PE(\s|$)")


def order_numbers(order_text: str | None) -> set[Decimal]:
    """All numbers in the order text (German format: '1.634,73', '426,19', '14'), as Decimals."""
    vals: set[Decimal] = set()
    for m in _DE_NUM.finditer(order_text or ""):
        try:
            vals.add(Decimal(m.group(0).replace(".", "").replace(",", ".")))
        except InvalidOperation:
            pass
    return vals


def _rewrite_v6(msg: str, order_text: str | None) -> str:
    """Feedback v6 = v4, but the item-arithmetic message localises the wrong field using the order text:
    values that occur in the order text are trusted. If MENGE, VPREI and NETWR all occur, the price unit that
    makes the item consistent is named; if exactly one of them does not occur, that field is named.
    Otherwise the neutral v4 message. No gold involved."""
    m = re.match(r"Item (\d+): MENGE \* VPREI / PEINH = (\S+) \* (\S+) / (\S+) = \S+, but <NETWR> is (\S+)\.$", msg)
    if not m or not order_text:
        return _rewrite_v4(msg)
    k = m.group(1)
    try:
        q, p, pe, n = (Decimal(x) for x in m.group(2, 3, 4, 5))
    except InvalidOperation:
        return _rewrite_v4(msg)
    nums = order_numbers(order_text)
    found = {"MENGE": q in nums, "VPREI": p in nums, "NETWR": n in nums}
    if all(found.values()) and n != 0:
        fits = [c for c in (1, 10, 100) if abs(q * p / c - n) <= TOL]
        if len(fits) == 1 and Decimal(fits[0]) != pe:
            return (f"Item {k}: <PEINH> must be {fits[0]}: MENGE, VPREI and NETWR are taken from the order, "
                    f"and MENGE * VPREI / PEINH = NETWR holds only with this price unit.")
    missing = [t for t, ok in found.items() if not ok]
    if len(missing) == 1:
        return (f"Item {k}: <{missing[0]}> does not appear in the order text, so MENGE * VPREI / PEINH does not "
                f"equal <NETWR>. Take <{missing[0]}> from the order.")
    return _rewrite_v4(msg)


def peinh_reminder(order_text: str | None) -> str:
    """v6: price-unit reminder conditioned on the order text. Says 'PEINH is 1 for every item' only when the
    text has no price-unit marker and no PE column (so it can never contradict a per-10/100 item)."""
    t = order_text or ""
    if _PE_MARKER.search(t):
        return "This order gives some prices per 10 or per 100 units: use that number as PEINH for those items and 1 for all others."
    if _PE_COLUMN.search(t):
        return "PEINH is the price unit given in the order for each item (1, 10 or 100)."
    return "All prices in this order are per 1 unit: PEINH is 1 for every item."


_BARE_TAG = re.compile(r"(?<![<\w/])(MENGE|VPREI|PEINH|NETWR|MWSBT|MSATZ|SUMME|SUMID|QUALF|WMENG)(?![\w>])")


def _tags(text: str) -> str:
    """v8: write tag names uniformly as <TAG>."""
    return _BARE_TAG.sub(r"<\1>", text)


def _rewrite_v8(msg: str) -> str:
    """Feedback v8 = v4 messages, cleaned: each convention is stated once (in the reminders, not repeated
    in the message), one wording per message type, and the '&' message quotes only the words around the
    '&' (the full corrected line could carry the student's other errors into the teacher's context)."""
    m = re.match(r"Item (\d+): MENGE \* VPREI / PEINH does not equal <NETWR>\.", msg)
    if m:
        return (f"Item {m.group(1)}: MENGE * VPREI / PEINH does not equal <NETWR>. "
                "Take MENGE, VPREI, PEINH and NETWR from the order text.")
    m = re.match(r"XML is not well-formed at line (\d+): a raw '&' inside a value\. Write it as '&amp;': (.*)$", msg)
    if m:
        frag = re.search(r"(\S+\s+)?&amp;(\s+\S+)?", re.sub(r"<[^>]+>", " ", m.group(2)))
        ex = f" as in '{frag.group(0).strip()}'" if frag else ""
        return f"XML is not well-formed at line {m.group(1)}: a raw '&' inside a value; write it as '&amp;'{ex}."
    m = re.match(r"(<\w+> \([^)]*\)) does not appear in the order text; take it from this order's text\.$", msg)
    if m:
        return f"{m.group(1)} does not appear in the order text; take it from this order's text, not from the worked example."
    return msg


def reminders(order_text: str | None, v6: bool = False) -> list[str]:
    """Feedback v5: conventions the order text calls for, stated for every failed output whether or
    not the output currently violates them. The EMA teacher stays close to the untrained model
    (rate 0.01 per training step), so without a reminder it pulls already-learned conventions
    (e.g. '&amp;') back to the untrained behaviour whenever the feedback is about other errors.
    Derived from the order text only, never from gold."""
    if not order_text:
        return []
    out = []
    if "&" in order_text:
        out.append("Write every '&' inside values as '&amp;'.")
    if re.search(r"(?i)\b(stück|stk|st|stck)\b", order_text):
        out.append("Unit codes: PCE = piece (Stück, St, ST, Stk), MTR = metre (m), KGM = kilogram (kg).")
    if re.search(r"\d,\d", order_text):
        out.append("Numbers use '.' as decimal point and no thousands separator.")
    out.append(peinh_reminder(order_text) if v6 else
               "PEINH is the price unit: 1, unless the order gives the price per 10 or per 100 units.")
    return out


def feedback(res: CheckResult, max_messages: int = 8, hints: bool = False, style: str = "v1",
             order_text: str | None = None) -> str:
    """Feedback string for the teacher prompt; '' if all rules pass.
    hints=True (feedback v2) appends a fix hint to a message, each hint at most once.
    style='v3' rewrites messages to name the fix instead of quoting the wrong value
    (combine with check(..., lenient=True) so a raw '&' does not hide the other errors)."""
    if res.all_passed:
        return ""
    titles = dict(RULES + [ASSIGNMENT])
    lines: list[str] = []
    n_total = 0
    used: set[str] = set()
    for r in res.rules:
        if r.passed is False:
            for m in r.messages:
                n_total += 1
                if len(lines) < max_messages:
                    h = _hint(m) if hints and r.rule != ASSIGNMENT[0] else None
                    if r.rule == ASSIGNMENT[0]:
                        pass  # rule-6 messages already name the fix
                    elif style == "v3":
                        m = _rewrite_v3(m)
                    elif style in ("v4", "v5", "v7"):
                        m = _rewrite_v4(m)
                    elif style in ("v8", "v8r"):
                        m = _rewrite_v8(_rewrite_v4(m))
                    elif style == "v6":
                        m = _rewrite_v6(m, order_text)
                    if h and h not in used:
                        used.add(h)
                        m = f"{m} Hint: {h}"
                    lines.append(f"- [{titles[r.rule]}] {m}")
    if n_total > max_messages:
        lines.append(f"- ... and {n_total - max_messages} more problems.")
    if res.rules[0].passed is False and res.rules[1].passed is None:
        lines.append("- The other rules (tags, required segments, arithmetic) could not be checked because the XML did not parse.")
    text = "Automatic check of your IDoc found these problems:\n" + "\n".join(lines)
    # v8 states only the errors of this output (no standing reminders); v8r = v8 + reminders, each once
    if style in ("v5", "v6", "v7", "v8r"):
        rem = reminders(order_text, v6=(style == "v6"))
        if style == "v8r":  # state each convention once: skip reminders a message above already states
            body = "\n".join(lines)
            rem = [x for x in rem if not (("'&amp;'" in x and "'&amp;'" in body)
                                          or ("decimal point" in x and "decimal point" in body)
                                          or (x.startswith("Unit codes") and "unit code" in body))]
        if rem:
            text += "\nAlways follow these rules for this order:\n" + "\n".join(f"- {x}" for x in rem)
    return _tags(text) if style in ("v8", "v8r") else text
