"""Prompts for the order -> IDoc task (and the JSON control).

The system message holds the instruction and one worked example (a synthetic
order from a train layout with its gold output); the user message holds the
order text. SDPO's teacher reprompt keeps the system message and appends the
sibling solution / feedback to the user message.

Variants:
  xml_example       instruction + worked example (no tag list)
  xml_example_spec  same + tag list derived from orders/spec.py
  xml_example_pce   like xml_example, but the worked example contains a PCE (piece) item
  xml_example_pce_spec  xml_example_pce + the tag list
  json_schema       JSON control: instruction + JSON schema + worked example
"""
from __future__ import annotations

import json
import random

from .record import render_gold
from .spec import describe_format

VARIANTS = ("xml_example", "xml_example_spec", "json_schema")

_XML_INSTRUCTION = (
    "You convert purchase orders into SAP IDocs. The order text was extracted from a PDF, "
    "so lines may be out of order and contain unrelated text. The sender of the order is the "
    "customer; the addressee is the supplier. Write the order as an ORDERS05 IDoc in XML, "
    "exactly in the format of the example. Output only the XML."
)
_JSON_INSTRUCTION = (
    "You convert purchase orders into JSON. The order text was extracted from a PDF, "
    "so lines may be out of order and contain unrelated text. The sender of the order is the "
    "customer; the addressee is the supplier. Write the order as one JSON object that follows "
    "the schema, exactly in the format of the example. Output only the JSON."
)

# JSON schema for the control experiment ("JSON + render the IDoc"): the same fields and the same
# descriptions as the IDoc tag list (orders/spec.py), so both formats get the same information.
def _party(role: str) -> dict:
    props = {"number": f"{role} number", "name": "name", "street": "street and house number", "city": "city",
             "postal_code": "postal code", "country": "country, ISO code"}
    return {"type": "object", "properties": {k: {"type": "string", "description": d} for k, d in props.items()},
            "required": list(props)}


_ITEM = {
    "position": ("integer", "position number"),
    "quantity": ("number", "quantity"),
    "unit": ("string", "unit: PCE piece, MTR metre, KGM kilogram"),
    "price": ("number", "net price per price unit"),
    "price_unit": ("integer", "price unit (price is per this many units)"),
    "net_value": ("number", "item net value = quantity * price / price_unit"),
    "delivery_date": ("string", "delivery date, YYYYMMDD"),
    "customer_material": ("string", "customer material number"),
    "vendor_material": ("string", "vendor material number"),
}
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "order_number": {"type": "string", "description": "order number"},
        "order_date": {"type": "string", "description": "order date, YYYYMMDD"},
        "currency": {"type": "string", "description": "currency, ISO code"},
        "customer": _party("customer"),
        "supplier": _party("supplier"),
        "tax_rate": {"type": "number", "description": "tax rate in percent"},
        "tax_amount": {"type": "number", "description": "tax amount"},
        "items": {"type": "array", "items": {
            "type": "object",
            "properties": {k: {"type": t, "description": d} for k, (t, d) in _ITEM.items()},
            "required": list(_ITEM)}},
        "total": {"type": "number", "description": "total including tax"},
    },
    "required": ["order_number", "order_date", "currency", "customer", "supplier", "tax_rate", "tax_amount",
                 "items", "total"],
}


def record_to_json(rec: dict) -> dict:
    def party(p):
        return {"number": p["number"], "name": p["name"], "street": p["street"], "city": p["city"],
                "postal_code": p["postal_code"], "country": p["country"]}

    def num(x):
        return int(x) if x % 1 == 0 else float(x)

    return {
        "order_number": rec["order_number"],
        "order_date": rec["order_date"].strftime("%Y%m%d"),
        "currency": rec["currency"],
        "customer": party(rec["customer"]),
        "supplier": party(rec["supplier"]),
        "tax_rate": num(rec["tax_rate"]),
        "tax_amount": float(rec["tax_amount"]),
        "items": [{
            "position": it["position"],
            "quantity": num(it["quantity"]),
            "unit": it["unit"],
            "price": float(it["price"]),
            "price_unit": it["price_unit"],
            "net_value": float(it["net_value"]),
            "delivery_date": it["delivery_date"].strftime("%Y%m%d"),
            "customer_material": it["customer_material"],
            "vendor_material": it["vendor_material"],
        } for it in rec["items"]],
        "total": float(rec["total"]),
    }


def pick_example(layouts, sample_order, need_pce: bool = False) -> tuple[dict, str]:
    """Deterministic worked example: 2 items, one priced per 100, not all pieces.
    Uses its own seed space ('example-k'), disjoint from train/test seeds.
    need_pce=True (variant xml_example_pce): one of the two items is in pieces (PCE),
    seed space 'example-pce-k'. The default example shows only KGM and MTR."""
    prefix = "example-pce" if need_pce else "example"
    for k in range(10_000):
        rng = random.Random(f"{prefix}-{k}")
        layout = layouts[k % len(layouts)]
        rec, text = sample_order(layout, rng)
        its = rec["items"]
        units = {i["unit"] for i in its}
        if (len(its) == 2 and any(i["price_unit"] == 100 for i in its)
                and len(units) == 2 and rec["supplier"]["country"] == "DE"
                and (not need_pce or "PCE" in units)):
            return rec, text
    raise RuntimeError("no example found")


def example_for(variant: str, layouts, sample_order) -> tuple[dict, str]:
    # the JSON control uses the same worked example as the main XML prompt (xml_example_pce_spec)
    return pick_example(layouts, sample_order,
                        need_pce=variant in ("xml_example_pce", "xml_example_pce_spec", "xml_example_pce_spec_rules",
                                             "json_schema", "json_schema_rules"))


# v9: the conventions are part of the task, stated in the system prompt for every order (same wording as the
# v5 reminders); the feedback then reports only the errors of an output
RULES = (
    "Write every '&' inside values as '&amp;'.",
    "Unit codes: PCE = piece (Stück, St, ST, Stk), MTR = metre (m), KGM = kilogram (kg).",
    "Numbers use '.' as decimal point and no thousands separator.",
    "PEINH is the price unit: 1, unless the order gives the price per 10 or per 100 units.",
)
# the same block for JSON output: same wording, without the '&' rule (not needed in JSON), field name price_unit
JSON_RULES = (RULES[1], RULES[2], RULES[3].replace("PEINH", "price_unit"))


def system_prompt(variant: str, example_rec: dict, example_text: str) -> str:
    if variant in ("json_schema", "json_schema_rules"):
        ex_out = json.dumps(record_to_json(example_rec), ensure_ascii=False, indent=1)
        rules = ("Rules:\n" + "\n".join(f"- {r}" for r in JSON_RULES) + "\n\n") if variant == "json_schema_rules" else ""
        return (f"{_JSON_INSTRUCTION}\n\n{rules}Schema:\n{json.dumps(JSON_SCHEMA, ensure_ascii=False)}\n\n"
                f"Example order text:\n<<<\n{example_text.strip()}\n>>>\n\nJSON for this example:\n{ex_out}")
    parts = [_XML_INSTRUCTION]
    if variant == "xml_example_pce_spec_rules":
        parts.append("Rules:\n" + "\n".join(f"- {r}" for r in RULES))
    if variant in ("xml_example_spec", "xml_example_pce_spec", "xml_example_pce_spec_rules"):
        parts.append("Tags of the IDoc, in this order and nesting:\n" + describe_format())
    elif variant not in ("xml_example", "xml_example_pce"):
        raise ValueError(variant)
    parts.append(f"Example order text:\n<<<\n{example_text.strip()}\n>>>")
    parts.append("IDoc for this example:\n" + render_gold(example_rec).strip())
    return "\n\n".join(parts)


def rules_prompt(prompt: str) -> str:
    """User prompt + the conventions this order calls for (orders.checker.reminders, derived from the order text
    only). Used for the prompt baseline and for v9, where the rules are part of the task, not of the feedback."""
    from .checker import reminders
    return prompt + "\n\nAlways follow these rules for this order:\n" + "\n".join(f"- {x}" for x in reminders(prompt))


def user_prompt(order_text: str) -> str:
    return f"Order text:\n<<<\n{order_text.strip()}\n>>>"
