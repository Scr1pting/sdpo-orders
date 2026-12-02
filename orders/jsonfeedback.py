"""Feedback in JSON terms for the JSON run (reward.compute_score_json).

The model writes a JSON object (orders/prompt.py JSON_SCHEMA). Three stages, each with its own feedback:
  1 the output must parse as JSON and be schema-valid  -> problems with JSON paths (items[0].quantity, ...)
  2 the IDoc must be writable from it (orders.jsoncontrol.json_to_idoc; fails only on dates and
    non-finite numbers once the schema is valid)          -> problems with JSON paths
  3 the written IDoc is checked by orders.checker (rules 1-6, rule 6 with the party check). Its messages
    (rewritten as in feedback style v8r) are translated here so that no IDoc tag name remains: every tag
    becomes the JSON field it is written from. Messages that only hand-written XML can trigger (tags,
    constants, item count, CREDAT vs DATUM, ...) cannot occur for an IDoc written from JSON; if one does,
    it is still translated (generic fallback).
Reminders as in v8r: each convention stated once, skipped when a message already states it.
Uses the output and the order text only, never the gold.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

from .checker import ASSIGNMENT, CheckResult, _rewrite_v4, _rewrite_v8, _short, _to_yyyymmdd, extract_xml
from .spec import SPEC

HEADER_LINE = "Automatic check of your JSON found these problems:"
REMINDER_LINE = "Always follow these rules for this order:"
MAX_MESSAGES = 8

TITLES = {
    "json": "JSON", "wellformed": "JSON", "tags": "JSON", "required": "values",
    "arithmetic": "arithmetic", "grounded": "taken from the order text", ASSIGNMENT[0]: "field assignment",
}

# IDoc tag -> JSON field
HEADER = {"BELNR": "order_number", "CURCY": "currency", "CREDAT": "order_date", "DATUM": "order_date",
          "SNDPRN": "customer.number", "RCVPRN": "supplier.number", "MSATZ": "tax_rate", "MWSBT": "tax_amount"}
PARTNER = {"PARTN": "number", "NAME1": "name", "STRAS": "street", "ORT01": "city", "PSTLZ": "postal_code",
           "LAND1": "country"}
ITEM = {"POSEX": "position", "MENGE": "quantity", "WMENG": "quantity", "MENEE": "unit", "VPREI": "price",
        "PEINH": "price_unit", "NETWR": "net_value", "EDATU": "delivery_date"}
MATERIAL = {"001": "customer_material", "002": "vendor_material"}
# segments and constants (only in messages that cannot occur for an IDoc written from JSON)
OTHER = {"ORDERS05": "the JSON object", "IDOC": "the JSON object", "EDI_DC40": "the header",
         "E1EDK01": "the header", "E1EDK03": "order_date", "E1EDK04": "the tax fields", "E1EDKA1": "customer/supplier",
         "E1EDP01": "items", "E1EDP20": "the item", "E1EDP19": "material number (customer_material or vendor_material)",
         "E1EDS01": "total", "IDTNR": "material number (customer_material or vendor_material)",
         "QUALF": "material side (customer_material or vendor_material)", "SUMID": "total", "SUMME": "total",
         "PARVW": "customer/supplier"}
TAG_NAMES = sorted(SPEC, key=len, reverse=True)
TAG_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(TAG_NAMES) + r")(?![A-Za-z0-9_])")

# reminders (v8r style, JSON wording)
UNIT_REMINDER = "Unit codes: PCE = piece (Stück, St, ST, Stk), MTR = metre (m), KGM = kilogram (kg)."
PRICE_UNIT_REMINDER = "price_unit is the price unit: 1, unless the order gives the price per 10 or per 100 units."
DATE_REMINDER = "Dates (order_date, delivery_date) are written YYYYMMDD, e.g. 20260509 for 09.05.2026."
DECIMAL_REMINDER = "Numbers are JSON numbers: '.' as decimal point, no quotes, no thousands separator."
_XML_BAD_CHAR = re.compile("[^\t\n\r\x20-퟿-�\U00010000-\U0010ffff]")


def json_reminders(order_text: str | None) -> list[str]:
    if not order_text:
        return []
    out = []
    if re.search(r"(?i)\b(stück|stk|st|stck)\b", order_text):
        out.append(UNIT_REMINDER)
    if re.search(r"\d,\d", order_text):
        out.append(DECIMAL_REMINDER)
    out.append(PRICE_UNIT_REMINDER)
    out.append(DATE_REMINDER)
    return out


REMINDERS = True  # False: the feedback states only the errors of this output (compute_score_json_errors_only)


def compose(lines: list[tuple[str, str]], order_text: str | None) -> str:
    """lines: (title key, message) in order; deduplicated, capped at MAX_MESSAGES, then the reminders that no
    message already states."""
    seen: list[tuple[str, str]] = []
    for t, m in lines:
        if m and m not in (x for _, x in seen):
            seen.append((t, m))
    if not seen:  # cannot happen (a failed rule always has a message); never send an empty problem list
        seen = [("json", "The output does not pass the check.")]
    out = [f"- [{TITLES[t]}] {m}" for t, m in seen[:MAX_MESSAGES]]
    if len(seen) > MAX_MESSAGES:
        out.append(f"- ... and {len(seen) - MAX_MESSAGES} more problems.")
    body = "\n".join(out)
    text = HEADER_LINE + "\n" + body
    rem = [x for x in (json_reminders(order_text) if REMINDERS else [])
           if not ((x is UNIT_REMINDER and "unit code" in body)
                   or (x is PRICE_UNIT_REMINDER and "price_unit is the price unit" in body)
                   or (x is DATE_REMINDER and "YYYYMMDD" in body)
                   or (x is DECIMAL_REMINDER and "decimal point" in body))]
    if rem:
        text += "\n" + REMINDER_LINE + "\n" + "\n".join(f"- {x}" for x in rem)
    return text


# ---------------------------------------------------------------- stage 1: parse + schema

_TYPE_WORDS = {
    "number": "must be a number (no quotes, '.' as decimal point).",
    "integer": "must be a whole number (no quotes).",
    "string": "must be a string in double quotes.",
    "object": "must be an object { ... }.",
    "array": "must be a list [ ... ].",
}


def _path(p: str) -> str:
    return p[2:] if p.startswith("$.") else ("" if p == "$" else p)


def _join(p: str, k: str) -> str:
    return f"{p}.{k}" if p else k


def schema_messages(output: str, errors: list[str]) -> list[str]:
    """JSON-path messages for a JSON parse error or schema errors (orders.jsoncontrol.check_json)."""
    s = extract_xml(output or "")
    if errors and errors[0].startswith("JSON parse error"):
        if not s:
            return ["The output is empty; expected one JSON object."]
        try:
            json.loads(s)
        except json.JSONDecodeError as e:
            if e.msg == "Extra data":
                return [f"There is text after the JSON object (line {e.lineno}). Output only the JSON."]
            if not s.startswith(("{", "[")):
                if "{" in s:
                    return ["There is text before the JSON object. Output only the JSON."]
                return ["The output contains no JSON object. Output only the JSON object."]
            return [f"The output is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}."]
        except Exception:
            pass
        return ["The output is not valid JSON."]
    out = []
    for err in errors:
        m = re.fullmatch(r"(.*): missing '(.*)'", err)
        if m:
            out.append(f"{_join(_path(m.group(1)), m.group(2))} is missing.")
            continue
        m = re.fullmatch(r"(.*): unknown key '(.*)'", err)
        if m:
            out.append(f"{_join(_path(m.group(1)), m.group(2))} is not a field of the schema; remove it.")
            continue
        m = re.fullmatch(r"(.*): expected (\w+)", err)
        if m:
            p = _path(m.group(1))
            out.append(f"{p} {_TYPE_WORDS.get(m.group(2), 'has the wrong type.')}" if p
                       else "The output must be one JSON object { ... }.")
            continue
        out.append(err.replace("$.", ""))
    return out


# ---------------------------------------------------------------- stage 2: writing the IDoc

def _strings(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _strings(x, _join(path, k))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _strings(x, f"{path}[{i}]")
    else:
        yield path, v


MAX_NUMBER = 1e12  # far above any value of an order; larger values overflow the checker's decimal arithmetic
RENDER_FAILED = "The JSON could not be converted; give every value in the type and format the schema states."


def value_problems(obj: dict) -> list[str]:
    """Problems of a schema-valid object that stop the IDoc from being written or checked: dates that are not
    YYYYMMDD (exactly what json_to_idoc rejects), non-finite or absurdly large numbers, and characters an XML
    document cannot hold (control characters, lone surrogates). Empty list = fine."""
    out = []
    dates = [("order_date", obj.get("order_date"))]
    dates += [(f"items[{i}].delivery_date", it.get("delivery_date")) for i, it in enumerate(obj.get("items", []))]
    for p, v in dates:
        try:
            dt.datetime.strptime(str(v), "%Y%m%d")
        except ValueError:
            fix = _to_yyyymmdd(str(v))
            out.append(f"{p} must be a date YYYYMMDD: write {fix}." if fix
                       else f"{p} must be a date YYYYMMDD, e.g. 20260509.")
    for p, v in _strings(obj):
        if isinstance(v, bool):
            continue
        if isinstance(v, float) and not math.isfinite(v):
            out.append(f"{p} must be a finite number.")
        elif isinstance(v, (int, float)) and abs(v) > MAX_NUMBER:
            out.append(f"{p} is far too large; take the value from the order text.")
        elif isinstance(v, str) and _XML_BAD_CHAR.search(v):
            out.append(f"{p} contains a control character or invalid Unicode; write plain text only.")
    return out


# ---------------------------------------------------------------- stage 3: checker messages -> JSON terms

def _item(k: str | int) -> str:
    return f"items[{int(k) - 1}]"


def _nv(v) -> str:
    return " ".join(str(v).split())


def _quoted(raw: str) -> str | None:
    m = re.search(r"(?:found|\)) '(.*)'", raw)
    return m.group(1) if m else None


def _partner_roles(field: str, raw: str, obj: dict | None) -> list[str]:
    """Which party a role-less partner-field message is about, from the JSON object."""
    roles = ["customer", "supplier"]
    if not obj:
        return roles
    vals = {r: _nv((obj.get(r) or {}).get(field, "")) for r in roles}
    if raw.rstrip().endswith("is empty."):
        cand = [r for r in roles if not vals[r]]
    else:
        q = _quoted(raw)
        cand = [r for r in roles if q is not None and _short(vals[r], 30) == q]
    return cand or roles


def _material_paths(raw: str, obj: dict | None, k: str | None = None) -> list[str]:
    """JSON paths of the material number a message is about (by item and/or quoted value)."""
    if not obj:
        return []
    items = obj.get("items") or []
    idx = [int(k) - 1] if k else range(len(items))
    q = _quoted(raw)
    out = []
    for i in idx:
        if not (0 <= i < len(items)):
            continue
        for side in ("customer_material", "vendor_material"):
            v = _nv(items[i].get(side, ""))
            if (raw.rstrip().endswith("is empty.") and not v) or (q is not None and _short(v, 30) == q):
                out.append(f"items[{i}].{side}")
    return out


def _generic(msg: str) -> str:
    """Tag-by-tag translation for any remaining message (last resort; no IDoc tag name survives)."""
    s = msg
    s = re.sub(r"<SUMME> for SUMID 002", "total", s)
    s = re.sub(r"<SUMME> for SUMID 001", "the item count", s)
    s = re.sub(r"<QUALF>(00[12])</QUALF>", lambda m: MATERIAL[m.group(1)], s)
    s = re.sub(r"<(\w+)> in item (\d+)", lambda m: f"{_item(m.group(2))}.{ITEM.get(m.group(1)) or PARTNER.get(m.group(1)) or ('material number' if m.group(1) == 'IDTNR' else OTHER.get(m.group(1), 'a field'))}", s)
    s = re.sub(r"<(\w+)> of the (customer|supplier)", lambda m: f"{m.group(2)}.{PARTNER.get(m.group(1), 'number')}", s)
    s = re.sub(r"\b(?:Item|item) (\d+)\b", lambda m: _item(m.group(1)), s)

    def tag(m):
        t = m.group(1)
        if t in HEADER:
            return HEADER[t]
        if t in PARTNER:
            return f"customer.{PARTNER[t]} or supplier.{PARTNER[t]}"
        if t in ITEM:
            return ITEM[t]
        if t in OTHER:
            return OTHER[t]
        return "a fixed value"
    s = re.sub(r"</(\w+)>", "", s)
    s = re.sub(r"<(\w+)(?: [^>]*)?>", lambda m: tag(m) if m.group(1) in SPEC else m.group(0), s)
    s = TAG_RE.sub(tag, s)
    return s


def translate(rule: str, raw: str, obj: dict | None, has_role_number: bool = False) -> list[str]:
    """One checker message (raw, as in CheckResult) -> JSON-term messages (possibly none)."""
    msg = raw if rule == ASSIGNMENT[0] else _rewrite_v8(_rewrite_v4(raw))

    # rule 1: a rendered IDoc only fails to parse if a value holds a character XML cannot carry
    if rule == "wellformed":
        bad = [p for p, v in _strings(obj or {}) if isinstance(v, str) and _XML_BAD_CHAR.search(v)]
        if bad:
            return [f"{p} contains a control character or invalid Unicode; write plain text only." for p in bad]
        return ["A value contains a character that cannot be written; write plain text only."]

    # rule 6
    m = re.fullmatch(r"Item (\d+): in the order, (.*) follows the label '(.*)', so it is the (vendor|customer) "
                     r"material number: put it in the <E1EDP19> with <QUALF>00\d</QUALF>\.", msg)
    if m:
        k, v, label, kind = m.groups()
        return [f"{_item(k)}: in the order, {v} follows the label '{label}', so it is the {kind} material number: "
                f"put it in {kind}_material."]
    m = re.fullmatch(r"<(\w+)> of the (customer|supplier|partner) (.*)", msg)
    if m and m.group(1) in PARTNER:
        t, role, rest = m.groups()
        roles = [role] if role != "partner" else ["customer", "supplier"]
        return [f"{r}.{PARTNER[t]} {rest}" for r in roles]
    m = re.fullmatch(r"<POSEX> must be the position numbers printed in the order: (.*)", msg)
    if m:
        return [f"position (of each item, in order) must be the position numbers printed in the order: {m.group(1)}"]
    m = re.fullmatch(r"<(SNDPRN|RCVPRN)> is a postal code from an address; (.*)", msg)
    if m:
        return [f"{HEADER[m.group(1)]} is a postal code from an address; {m.group(2)}"]

    # rule 5
    m = re.fullmatch(r"<(\w+)> \(([^)]*)\) does not appear in the order text; (.*)", msg)
    if m:
        t, label, rest = m.groups()
        if t == "PARTN":
            if has_role_number:  # the same value is reported as customer.number / supplier.number
                return []
            return [f"a partner number (customer.number or supplier.number) does not appear in the order text; {rest}"]
        if t == "IDTNR":
            paths = _material_paths(raw, obj) or ["a material number (customer_material or vendor_material)"]
            return [f"{p} does not appear in the order text; {rest}" for p in paths]
        return [f"{HEADER.get(t) or _generic('<' + t + '>')} does not appear in the order text; {rest}"]

    # rule 4
    m = re.fullmatch(r"Item (\d+): MENGE \* VPREI / PEINH does not equal <NETWR>\. Take .* from the order text\.", msg)
    if m:
        return [f"{_item(m.group(1))}: quantity * price / price_unit does not equal net_value. "
                "Take quantity, price, price_unit and net_value from the order text."]
    if msg.startswith("<MWSBT> does not equal the sum of NETWR * MSATZ / 100."):
        return ["tax_amount does not equal (sum of net_value of all items) * tax_rate / 100. "
                "Take tax_rate and tax_amount from the order text."]
    if msg.startswith("<SUMME> for SUMID 002 does not equal the sum of NETWR + MWSBT."):
        return ["total does not equal (sum of net_value of all items) + tax_amount. Take the total from the order text."]
    if msg.startswith("<SUMME> for SUMID 001 must equal the number of"):
        return ["The item count does not match items; write exactly one entry in items per position of the order."]
    m = re.fullmatch(r"Item (\d+): <WMENG> must equal <MENGE>.*", msg)
    if m:
        return [f"{_item(m.group(1))}.quantity is inconsistent; take the quantity from the order text."]
    if msg.startswith("<CREDAT> and <DATUM>"):
        return ["order_date is inconsistent; take the order date from the order text."]
    m = re.fullmatch(r"<(SNDPRN|RCVPRN)> must equal <PARTN> of the \w+ partner\.", msg)
    if m:
        role = "customer" if m.group(1) == "SNDPRN" else "supplier"
        return [f"{role}.number is inconsistent; take the {role} number from the order text."]

    # rule 3
    if re.fullmatch(r"<IDOC> is missing <E1EDP01>\.", msg):
        return ["items is empty: write one entry per position of the order."]
    m = re.fullmatch(r"<IDTNR> in item (\d+) (.*)", msg)
    if m:
        paths = _material_paths(raw, obj, m.group(1)) or [f"{_item(m.group(1))}.customer_material or vendor_material"]
        return [f"{p} {m.group(2)}" for p in paths]
    m = re.fullmatch(r"<CURCY> must be a code of the form .*", msg)
    if m:
        return ["currency must be a three-letter ISO currency code, e.g. EUR."]
    m = re.fullmatch(r"<(\w+)> (.*)", msg)
    if m and m.group(1) in PARTNER:
        f = PARTNER[m.group(1)]
        rest = m.group(2)
        if f == "country" and rest.startswith("must be a code of the form"):
            rest = "must be a two-letter ISO country code, e.g. DE."
        return [f"{r}.{f} {_generic(rest)}" for r in _partner_roles(f, raw, obj)]
    return [_generic(msg)]


def check_messages(res: CheckResult, obj: dict | None) -> tuple[list[tuple[str, str]], int]:
    """(title key, JSON-term message) for every failed rule; and the raw message count."""
    out: list[tuple[str, str]] = []
    n_raw = 0
    for r in res.rules:
        if r.passed is not False:
            continue
        role_number = any(re.match(r"<(SNDPRN|RCVPRN)> \(", m) for m in r.messages)
        for raw in r.messages:
            n_raw += 1
            out += [(r.rule, m) for m in translate(r.rule, raw, obj, role_number)]
    return out, n_raw


def check_feedback(res: CheckResult, obj: dict | None, order_text: str | None) -> str:
    if res.all_passed:
        return ""
    lines, _ = check_messages(res, obj)
    return compose(lines, order_text)
