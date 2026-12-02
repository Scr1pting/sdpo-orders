"""Synthetic order records and their gold IDoc rendering.

A record is a plain dict (see `sample_record`). Money is `Decimal`, dates are
`datetime.date`. The gold IDoc is written by `orders/idoc.py` from
`gold_view(rec)`. Text layouts (orders/layouts.py) render the same
record as messy German order text.
"""
from __future__ import annotations

import datetime as dt
import random
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")

# IDoc unit code -> how it may appear in German order text
UNITS = {
    "PCE": ["ST", "St", "Stk", "Stück", "STK"],
    "MTR": ["m", "M", "Meter"],
    "KGM": ["kg", "KG"],
}

COUNTRIES = {  # code -> (name in text, postal code digits)
    "DE": ("Deutschland", 5),
    "AT": ("Österreich", 4),
    "CH": ("Schweiz", 4),
}

_SURNAMES = [
    "Albrecht", "Baumann", "Brenner", "Dietrich", "Eckert", "Engel", "Falk", "Franke",
    "Graf", "Haas", "Hartung", "Heller", "Jansen", "Kessler", "Kramer", "Kuhn", "Lindner",
    "Lorenz", "Marquardt", "Neumeier", "Ostermann", "Pfeiffer", "Rauch", "Reuter",
    "Sauer", "Seidel", "Thalmann", "Ulrich", "Vogt", "Wagenknecht", "Winkler", "Zeller",
]
_BRANCHES = [
    "Antriebstechnik", "Elektrotechnik", "Maschinenbau", "Kunststofftechnik", "Automation",
    "Anlagenbau", "Steuerungstechnik", "Fluidtechnik", "Metallbau", "Verbindungstechnik",
    "Schaltanlagenbau", "Industrietechnik",
]
_STREET_STEMS = [
    "Industrie", "Gewerbe", "Linden", "Mühlen", "Hafen", "Bahnhof", "Werk", "Kirch",
    "Garten", "Ahorn", "Birken", "Feld", "Wiesen", "Schiller", "Goethe", "Uhland",
]
_STREET_SUFFIX = ["straße", "str.", "weg", "ring", "allee", "park"]
_CITIES = {
    "DE": [("34117", "Kassel"), ("97070", "Würzburg"), ("66111", "Saarbrücken"), ("24103", "Kiel"),
           ("52062", "Aachen"), ("33602", "Bielefeld"), ("90402", "Nürnberg"),
           ("70173", "Stuttgart"), ("44135", "Dortmund"), ("01067", "Dresden"),
           ("28195", "Bremen"), ("79098", "Freiburg"), ("93047", "Regensburg"),
           ("36037", "Fulda"), ("57072", "Siegen"), ("49074", "Osnabrück")],
    "AT": [("4020", "Linz"), ("8010", "Graz"), ("5020", "Salzburg"), ("6020", "Innsbruck")],
    "CH": [("8400", "Winterthur"), ("6300", "Zug"), ("9000", "St. Gallen"), ("4051", "Basel")],
}
_FIRST = ["Anna", "Jan", "Petra", "Lukas", "Sabine", "Tobias", "Miriam", "Stefan", "Nina", "Ralf"]

_PRODUCTS = [
    "Crimpkontakt {a} gold", "Steckverbinder M{m} {p}pol.", "Normzylinder {d} mm Hub {h}",
    "Schlauch PU {d}x1,5 blau", "Kabelverschraubung M{m}x1,5", "Sensor induktiv M{m} PNP",
    "Relais 24V DC {p}W", "Schwenkflansch {d}", "Leitung PUR {p}x0,75 grau",
    "Steckdoseneinsatz Han {p}A", "Drosselventil G1/{p}", "Montageplatte {d}x{h}",
    "Sicherungsautomat B{a}", "Endschalter Rollenhebel", "Gehäuse Alu {d}x{h}x{p}0",
]


_UNIT_WEIGHTS = {"PCE": 0.75, "MTR": 0.15, "KGM": 0.10}
_PRICE_UNIT_WEIGHTS = {1: 0.6, 10: 0.1, 100: 0.3}


def _money(x) -> Decimal:
    return Decimal(x).quantize(CENT, rounding=ROUND_HALF_UP)


def _company(rng: random.Random) -> str:
    a, b = rng.sample(_SURNAMES, 2)
    form = rng.choice(["GmbH", "GmbH", "AG", "GmbH & Co. KG", "KG", "SE"])
    style = rng.random()
    if style < 0.4:
        return f"{a} {rng.choice(_BRANCHES)} {form}"
    if style < 0.65:
        return f"{a} & {b} {form}"
    if style < 0.85:
        return f"{a} {form}"
    return f"{a}-{b} {rng.choice(_BRANCHES)} {form}"


def _company_name(rng: random.Random, allow_amp: bool) -> str:
    name = _company(rng)
    while not allow_amp and "&" in name:  # redraw only in the non-default branch
        name = _company(rng)
    return name


def _party(rng: random.Random, number: str, country: str, allow_amp: bool = True) -> dict:
    plz, city = rng.choice(_CITIES[country])
    return {
        "number": number,
        "name": _company_name(rng, allow_amp),
        "street": f"{rng.choice(_STREET_STEMS)}{rng.choice(_STREET_SUFFIX)} {rng.randint(1, 140)}",
        "city": city,
        "postal_code": plz,
        "country": country,
        "contact": f"{rng.choice(_FIRST)} {rng.choice(_SURNAMES)}",
        "phone": f"0{rng.randint(20, 999)}-{rng.randint(1000, 99999)}",
    }


def _material_number(rng: random.Random) -> str:
    """Formats are shared between customer and vendor numbers, so the format
    alone does not reveal which is which; only the label in the text does."""
    f = rng.randrange(6)
    if f == 0:
        return f"{rng.randint(10000, 99999)}.{rng.randint(100000, 999999)}"
    if f == 1:
        return str(rng.randint(1000000, 99999999))
    if f == 2:
        return f"{rng.choice('ABKMRS')}{rng.randint(100000, 9999999)}"
    if f == 3:
        return f"{rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"
    if f == 4:
        return f"{rng.choice(['KT', 'MA', 'ZN', 'EL'])}-{rng.randint(1000, 99999)}-{rng.randint(10, 99)}"
    return f"{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"


def _product(rng: random.Random) -> str:
    return rng.choice(_PRODUCTS).format(
        a=rng.choice([6, 10, 16, 20]), m=rng.choice([8, 12, 16, 20, 25]),
        p=rng.choice([2, 3, 4, 5, 8]), d=rng.choice([16, 25, 32, 40, 63, 80]),
        h=rng.choice([50, 100, 160, 200, 500]),
    )


def _quantity(rng: random.Random, unit: str) -> Decimal:
    if unit == "PCE":
        return Decimal(rng.choice([1, 2, 4, 5, 6, 10, 12, 20, 25, 50, 100, 150, 200, 500, rng.randint(1, 300)]))
    if unit == "MTR":
        return Decimal(rng.choice([5, 10, 25, 50, 100, 200])) if rng.random() < 0.7 else Decimal(rng.randint(3, 120)) + Decimal("0.5")
    return Decimal(rng.randint(1, 400)) / 10  # KGM, one decimal


def sample_record(rng: random.Random, pos_step: int = 10, same_delivery: bool = False,
                  n_items: int | None = None, *, allow_amp: bool = True,
                  units: tuple[str, ...] = ("PCE", "MTR", "KGM"),
                  price_units: tuple[int, ...] = (1, 10, 100)) -> dict:
    """Sample one order. `pos_step` (1 or 10) and `same_delivery` are layout
    properties: some layouts number positions 1,2,3, others 10,20,30; some
    print a single delivery date for the whole order.

    Difficulty knobs (defaults reproduce the original rng sequence exactly):
    `allow_amp=False` redraws company names containing "&"; `units` and
    `price_units` restrict the item unit and PEINH to a subset, keeping the
    original weights of the remaining values (renormalised by `choices`)."""
    unit_pop = list(units)
    unit_w = [_UNIT_WEIGHTS[u] for u in unit_pop]
    pe_pop = list(price_units)
    pe_w = [_PRICE_UNIT_WEIGHTS[p] for p in pe_pop]
    supplier_country = rng.choices(["DE", "AT", "CH"], [0.8, 0.12, 0.08])[0]
    customer_country = rng.choices(["DE", "AT", "CH"], [0.9, 0.06, 0.04])[0]
    customer = _party(rng, str(rng.randint(10000, 99999999)), customer_country, allow_amp)
    supplier = _party(rng, str(rng.randint(10, 999999)), supplier_country, allow_amp)

    order_date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 600))
    if n_items is None:
        n_items = rng.choices([1, 2, 3], [0.3, 0.4, 0.3])[0]
    common_delivery = order_date + dt.timedelta(days=rng.randint(7, 90))

    items = []
    for i in range(n_items):
        unit = rng.choices(unit_pop, unit_w)[0]
        qty = _quantity(rng, unit)
        price_unit = rng.choices(pe_pop, pe_w)[0]
        unit_price = Decimal(str(round(rng.lognormvariate(1.5, 1.3), 4)))
        price = _money(max(unit_price * price_unit, Decimal("0.05")))
        cm, vm = _material_number(rng), _material_number(rng)
        while vm == cm:
            vm = _material_number(rng)
        items.append({
            "position": (i + 1) * pos_step,
            "quantity": qty,
            "unit": unit,
            "price": price,
            "price_unit": price_unit,
            "net_value": _money(qty * price / price_unit),
            "delivery_date": common_delivery if same_delivery else order_date + dt.timedelta(days=rng.randint(7, 90)),
            "customer_material": cm,
            "vendor_material": vm,
            "description": _product(rng),
        })

    tax_rate = Decimal(rng.choices([19, 7], [0.85, 0.15])[0])
    net_total = sum((it["net_value"] for it in items), Decimal(0))
    tax_amount = _money(net_total * tax_rate / 100)
    order_number = rng.choice([
        str(rng.randint(100000, 999999)),
        str(rng.randint(4500000000, 4599999999)),
        f"{order_date:%Y%m%d}{rng.randint(10, 99)}",
    ])
    return {
        "order_number": order_number,
        "order_date": order_date,
        "currency": "EUR",
        "customer": customer,
        "supplier": supplier,
        "items": items,
        "tax_rate": tax_rate,
        "net_total": net_total,
        "tax_amount": tax_amount,
        "total": net_total + tax_amount,
    }


# ---------------------------------------------------------------- gold IDoc

def fmt_qty(q: Decimal) -> str:
    """IDoc quantity: integer without decimals, otherwise '.' decimal point."""
    return str(int(q)) if q == q.to_integral_value() else format(q.normalize(), "f")


def fmt_money(x: Decimal) -> str:
    return format(_money(x), "f")


def fmt_date(d: dt.date) -> str:
    return d.strftime("%Y%m%d")


def gold_view(rec: dict) -> dict:
    """The record with all values formatted as they appear in the IDoc."""
    return {
        "order_number": rec["order_number"],
        "order_date": fmt_date(rec["order_date"]),
        "currency": rec["currency"],
        "customer": rec["customer"],
        "supplier": rec["supplier"],
        "tax_rate": fmt_qty(rec["tax_rate"]),
        "tax_amount": fmt_money(rec["tax_amount"]),
        "total": fmt_money(rec["total"]),
        "items": [
            {
                **it,
                "quantity": fmt_qty(it["quantity"]),
                "price": fmt_money(it["price"]),
                "net_value": fmt_money(it["net_value"]),
                "delivery_date": fmt_date(it["delivery_date"]),
            }
            for it in rec["items"]
        ],
    }


def render_gold(rec: dict) -> str:
    from .idoc import write
    return write(gold_view(rec))
