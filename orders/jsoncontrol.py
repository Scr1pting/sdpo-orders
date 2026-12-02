"""JSON control ("JSON + render the IDoc"): validity check against the schema, then the IDoc is written
from the JSON, so the same checker and gold comparison apply as for direct XML output."""
from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

from .checker import extract_xml
from .prompt import JSON_SCHEMA
from .record import render_gold

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
}


def validate(v, schema: dict, path: str = "$") -> list[str]:
    errs = []
    t = schema.get("type")
    if t and not _TYPES[t](v):
        return [f"{path}: expected {t}"]
    if t == "object":
        for k in schema.get("required", []):
            if k not in v:
                errs.append(f"{path}: missing '{k}'")
        props = schema.get("properties", {})
        for k, sub in props.items():
            if k in v:
                errs += validate(v[k], sub, f"{path}.{k}")
        for k in v:
            if k not in props:
                errs.append(f"{path}: unknown key '{k}'")
    elif t == "array":
        for i, x in enumerate(v):
            errs += validate(x, schema["items"], f"{path}[{i}]")
    return errs


def check_json(output: str) -> tuple[bool, bool, dict | None, list[str]]:
    """(parses, schema_valid, obj, errors)"""
    s = extract_xml(output)  # same whitespace / code-fence stripping as for XML
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as e:
        return False, False, None, [f"JSON parse error: {e}"]
    errs = validate(obj, JSON_SCHEMA)
    return True, not errs, obj, errs


def json_to_idoc(obj: dict) -> str:
    """Write the IDoc for a model's JSON object (orders/idoc.py). Raises on missing or malformed fields."""
    def d(s):
        return dt.datetime.strptime(str(s), "%Y%m%d").date()

    def party(p):
        return {k: str(p[k]) for k in ("number", "name", "street", "city", "postal_code", "country")}

    items = [{
        "position": it["position"], "quantity": Decimal(str(it["quantity"])), "unit": it["unit"],
        "price": Decimal(str(it["price"])), "price_unit": it["price_unit"],
        "net_value": Decimal(str(it["net_value"])), "delivery_date": d(it["delivery_date"]),
        "customer_material": str(it["customer_material"]), "vendor_material": str(it["vendor_material"]),
        "description": "",
    } for it in obj["items"]]
    rec = {
        "order_number": str(obj["order_number"]), "order_date": d(obj["order_date"]), "currency": obj["currency"],
        "customer": party(obj["customer"]), "supplier": party(obj["supplier"]),
        "items": items, "tax_rate": Decimal(str(obj["tax_rate"])),
        "tax_amount": Decimal(str(obj["tax_amount"])), "total": Decimal(str(obj["total"])),
    }
    return render_gold(rec)
