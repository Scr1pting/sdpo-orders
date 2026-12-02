"""Order text layouts: render a record (orders/record.py) as messy German order
text, as if extracted from a PDF with pdfplumber.

Each `Layout` fixes the arrangement (where parties, numbers, items and totals
go) and two record properties (`pos_step`, `same_delivery`). Within a layout,
labels, unit spellings, noise lines and small formatting choices are drawn
from the passed `rng`, so the same rng state gives the same text.

Train layouts and held-out layouts share the label families (material number
labels, party number labels, tax/total wording) but not the arrangement: the
held-out ones use a key: value block per item, month-name dates, and a wide
one-line table with both material numbers and ME/PE columns.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable

from orders.record import COUNTRIES, UNITS, sample_record

# ---------------------------------------------------------------- formatting

MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
          "September", "Oktober", "November", "Dezember"]


def money(x: Decimal) -> str:
    """German amount: thousands dot, decimal comma, two decimals (1.634,73)."""
    s = format(Decimal(x).quantize(Decimal("0.01")), ",.2f")
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def qty(q: Decimal, decimals: int | None = None) -> str:
    """German quantity: minimal (100, 12,5) or fixed decimals (100,00, 12,500)."""
    if decimals is None:
        s = str(int(q)) if q == q.to_integral_value() else format(q.normalize(), "f")
    else:
        s = format(q.quantize(Decimal(1).scaleb(-decimals)), "f")
    return s.replace(".", ",")


def date_long(d) -> str:
    return f"{d.day:02d}.{d.month:02d}.{d.year}"


def date_short(d) -> str:
    return f"{d.day:02d}.{d.month:02d}.{d.year % 100:02d}"


def date_month(d) -> str:
    return f"{d.day}. {MONTHS[d.month - 1]} {d.year}"


def rate(r: Decimal, style: int) -> str:
    """Tax rate: 19 / 19,00 / 19,0."""
    return [str(int(r)), f"{int(r)},00", f"{int(r)},0"][style]


# ---------------------------------------------------------------- label families

CUST_MAT_LABELS = ["Unsere Artikelnummer", "Unsere Art.-Nr.", "Kundenartikelnummer",
                   "Kundenteilenummer", "Unsere Mat.-Nr."]
VEND_MAT_LABELS = ["Ihre Artikelnummer", "Ihre Art.-Nr.", "Herstellerteilenummer",
                   "Lieferanten-Art.-Nr.", "Ihre Materialnummer"]
CUST_NO_LABELS = ["Kundennummer", "KD.Nr. b. Lief.", "Unsere Kunden-Nr.", "Kd.-Nr."]
SUPP_NO_LABELS = ["Lieferantennummer", "Lief.-Nr.", "Lieferanten-Nr."]
COUNTRY_PREFIX = {"DE": "D", "AT": "A", "CH": "CH"}

_AGB = [
    "Es gelten ausschließlich unsere Allgemeinen Einkaufsbedingungen.",
    "Abweichende Bedingungen des Lieferanten erkennen wir nicht an.",
    "Bitte bestätigen Sie diesen Auftrag innerhalb von drei Werktagen.",
    "Teillieferungen nur nach vorheriger Rücksprache.",
    "Unsere Bestellnummer ist auf allen Lieferpapieren anzugeben.",
    "Rechnungen bitte ausschließlich per E-Mail im PDF-Format.",
    "Die Ware ist sachgerecht und transportsicher zu verpacken.",
    "Warenannahme Mo-Do 7:00-15:00 Uhr, Fr 7:00-12:00 Uhr.",
    "Mehr- oder Minderlieferungen sind nicht zulässig.",
    "Bei Lieferverzug bitten wir um sofortige Benachrichtigung.",
]
_DELIVERY_TERMS = ["Lieferbedingung: frei Haus", "Lieferbedingung: FCA Werk, Incoterms 2020",
                   "Versand: frachtfrei einschl. Verpackung", "Lieferung: DAP, Incoterms 2020"]
_PAYMENT_TERMS = ["Zahlungsbedingung: 30 Tage netto", "Zahlung: 14 Tage 2 % Skonto, 30 Tage netto",
                  "Zahlbar innerhalb 60 Tagen ohne Abzug", "Zahlung: 10 Tage 3 % Skonto, 45 Tage netto"]
_WATERMARKS = ["KOPIE", "ENTWURF", "MUSTER", "DUPLIKAT", "INTERN"]
_BANKS = ["Sparkasse", "Volksbank", "Raiffeisenbank", "Commerzbank", "Kreissparkasse"]
_PEOPLE = ["M. Brandt", "K. Hofmann", "S. Riedel", "T. Wolff", "A. Böhm", "J. Krüger"]


class _Noise(str):
    """A line that clean=True drops: watermark runs, terms and conditions,
    bank details, page numbers. Behaves exactly like str otherwise."""


def _out(lines: list[str], clean: bool) -> str:
    return "\n".join(x for x in lines if not (clean and isinstance(x, _Noise)))


def _agb(rng: random.Random, k: int = 1) -> list[str]:
    return [_Noise(s) for s in rng.sample(_AGB, k)]


def _watermark(rng: random.Random) -> str:
    word = rng.choice(_WATERMARKS)
    n = rng.randint(4, 7)
    return _Noise("".join(c * n for c in word))


def _iban(rng: random.Random) -> str:
    digits = f"{rng.randint(10, 99)}" + "".join(str(rng.randint(0, 9)) for _ in range(18))
    s = "DE" + digits
    return " ".join(s[i:i + 4] for i in range(0, len(s), 4))


def _bank_line(rng: random.Random) -> str:
    return _Noise(f"{rng.choice(_BANKS)} IBAN {_iban(rng)}")


def _vat_id(rng: random.Random) -> str:
    return f"DE{rng.randint(100000000, 999999999)}"


def _email(p: dict) -> str:
    word = p["name"].split()[0].split("-")[0].lower()
    for a, b in [("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")]:
        word = word.replace(a, b)
    tld = {"DE": "de", "AT": "at", "CH": "ch"}[p["country"]]
    return f"einkauf@{word}.{tld}"


def _country_name(code: str, rng: random.Random) -> str:
    if code == "DE":
        return rng.choice(["Deutschland", "Deutschland", "Germany"])
    return COUNTRIES[code][0]


def _plz_city(p: dict) -> str:
    return f"{p['postal_code']} {p['city']}"


def _prefixed(p: dict) -> str:
    return f"{COUNTRY_PREFIX[p['country']]}-{_plz_city(p)}"


def _city_lines(p: dict, rng: random.Random, style: str) -> list[str]:
    """Address tail that always makes the country inferable."""
    if style == "prefix":
        return [_prefixed(p)]
    if style == "suffix":
        return [f"{_plz_city(p)} - {_country_name(p['country'], rng)}"]
    return [_plz_city(p), _country_name(p["country"], rng)]


def _address(p: dict, rng: random.Random, style: str) -> list[str]:
    return [p["name"], p["street"]] + _city_lines(p, rng, style)


def _sender_line(p: dict, sep: str) -> str:
    return f" {sep} ".join([p["name"], p["street"], _prefixed(p)])


def _merge(left: list[str], right: list[str], width: int | None = None) -> list[str]:
    """Two PDF columns merged line by line (single space, or padded to width)."""
    out = []
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else ""
        b = right[i] if i < len(right) else ""
        if a and b:
            out.append(f"{a.ljust(width)}  {b}" if width else f"{a} {b}")
        elif a:
            out.append(a)
        else:
            out.append(" " * (width + 2) + b if width else b)
    return out


def _table(rows: list[list[str]], right: set[int]) -> list[str]:
    """Columns separated by at least two spaces (pdfplumber layout=True)."""
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for r in rows:
        cells = []
        for i, c in enumerate(r):
            if i == len(r) - 1 and i not in right:
                cells.append(c)
            else:
                cells.append(c.rjust(widths[i]) if i in right else c.ljust(widths[i]))
        out.append("  ".join(cells).rstrip())
    return out


class _Doc:
    """Per-document choices shared by all layouts."""

    def __init__(self, rec: dict, rng: random.Random):
        self.rec = rec
        self.cu, self.su = rec["customer"], rec["supplier"]
        self.spell = {code: rng.choice(v) for code, v in UNITS.items()}
        self.cm_label = rng.choice(CUST_MAT_LABELS)
        self.vm_label = rng.choice(VEND_MAT_LABELS)
        self.cn_label = rng.choice(CUST_NO_LABELS)
        self.sn_label = rng.choice(SUPP_NO_LABELS)
        self.cust_first = rng.random() < 0.5  # order of the two material numbers

    def unit(self, it: dict) -> str:
        return self.spell[it["unit"]]

    def mats(self, it: dict) -> list[tuple[str, str]]:
        pairs = [(self.cm_label, it["customer_material"]), (self.vm_label, it["vendor_material"])]
        return pairs if self.cust_first else pairs[::-1]


def _split_point(n: int, rng: random.Random) -> int | None:
    """Index after which a page break falls (None: single page)."""
    return rng.randint(1, n - 1) if n >= 2 else None


# ---------------------------------------------------------------- train layouts

def _letter_blocks(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Merged two-column header, multi-line labelled item blocks, page break
    with repeated header, total glued to a page number (clean copy at end)."""
    d = _Doc(rec, rng)
    items = rec["items"]
    n = len(items)
    split = _split_point(n, rng)
    split = None if clean else split
    pages = 2 if split is not None else 1
    head_right = [f"Bestellung - {date_long(rec['order_date'])}"]
    sup = _address(d.su, rng, rng.choice(["line", "prefix"]))
    right = [f"Bestellnummer: {rec['order_number']}", f"{d.sn_label}: {d.su['number']}",
             f"{d.cn_label}: {d.cu['number']}"]
    logo = d.cu["name"].split()[0].upper()
    L = [logo] + _merge([_sender_line(d.cu, "-")], head_right)
    L += [sup[0]] + _merge(sup[1:], right)
    L += [f"Ansprechpartner: {d.cu['contact']}", f"Telefon: {d.cu['phone']}"]
    L += _agb(rng, 1) + [_watermark(rng), _Noise(rng.choice(_DELIVERY_TERMS)), _Noise(rng.choice(_PAYMENT_TERMS))]
    L += ["_" * 30,
          "Pos. Menge Einheit Preis Preiseinheit Positionswert"]
    deliver_at = rng.randrange(n) if rng.random() < 0.4 else -1
    for i, it in enumerate(items):
        u = d.unit(it)
        L.append(f"{it['position']} {qty(it['quantity'])} {u}")
        L.append(it["description"])
        if rng.random() < 0.25:
            L.append(_watermark(rng))
        L.append(f"Liefertermin: {date_long(it['delivery_date'])}")
        L += [f"{lab}: {m}" for lab, m in d.mats(it)]
        L.append(f"Nettopreis {money(it['price'])} {it['price_unit']}{u} {money(it['net_value'])}")
        if i == deliver_at:
            L += [_Noise(x) for x in ["Lieferanschrift:", d.cu["name"], d.cu["street"], _plz_city(d.cu)]]
        if split is not None and i == split - 1:
            L += [d.cu["name"], f"Seite 1 von {pages}", logo, d.su["name"], "Bestellnummer/Datum",
                  f"{rec['order_number']} / {date_long(rec['order_date'])}"]
    L.append("_" * 30)
    L.append(f"Summe netto {money(rec['net_total'])}")
    L.append(f"zzgl. {rate(rec['tax_rate'], rng.randrange(3))} % MwSt. {money(rec['tax_amount'])}")
    if rng.random() < 0.6 and not clean:  # page number glued onto the total; clean copy below
        L.append(f"Gesamtbetrag {money(rec['total'])}{pages}/{pages}")
        L.append(f"Bestellwert brutto: {money(rec['total'])} EUR")
    else:
        L += [f"Gesamtbetrag {money(rec['total'])}", _Noise(f"Seite {pages} von {pages}")]
    L += [_Noise("Elektronisch übermittelt, keine Unterschrift erforderlich.")]
    return _out(L, clean)


def _table_carryover(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """One-line table rows (one material number in a column, the other in
    angle brackets), single header delivery date, Übertrag page break."""
    d = _Doc(rec, rng)
    items = rec["items"]
    split = _split_point(len(items), rng)
    split = None if clean else split
    pages = 2 if split is not None else 1
    col_label, col_key = (d.cm_label, "customer_material") if d.cust_first else (d.vm_label, "vendor_material")
    oth_label, oth_key = (d.vm_label, "vendor_material") if d.cust_first else (d.cm_label, "customer_material")
    logo = d.cu["name"].upper()
    date_fmt = rng.choice([date_long, date_short])
    sup = _address(d.su, rng, "line")

    def head(k: int) -> list[str]:
        return ([logo, _sender_line(d.cu, "-")] + sup
                + [_Noise(f"Seite: {k} von {pages}"), f"{d.sn_label}: {d.su['number']}",
                   f"{d.cn_label}: {d.cu['number']}", f"Bearbeiter: {d.cu['contact']}",
                   f"Datum: {date_fmt(rec['order_date'])}", f"Bestellung Nr. {rec['order_number']}"])

    table_head = f"Pos MengeEinheit {col_label} Preis Betrag EUR"
    L = head(1)
    L += [f"Liefertermin: {date_fmt(items[0]['delivery_date'])}", "Auftragsbestätigung an:", _email(d.cu)]
    L += _agb(rng, 1) + [table_head]
    running = Decimal(0)
    for i, it in enumerate(items):
        u = d.unit(it)
        running += it["net_value"]
        L.append(f"{it['position']} {qty(it['quantity'])}{u} {it[col_key]} {money(it['price'])} {money(it['net_value'])}")
        L.append(it["description"])
        L.append(f"<{oth_label}: {it[oth_key]}>")
        if it["price_unit"] > 1:
            L.append(f"Preis per {it['price_unit']} {u}")
        if split is not None and i == split - 1:
            L.append(f"Übertrag: {money(running)}{logo}")
            L += [_sender_line(d.cu, "-"), d.su["name"], f"Seite: 2 von {pages}",
                  f"Bestellung Nr. {rec['order_number']}", table_head, f"Zwischensumme {money(running)}"]
    t = rate(rec["tax_rate"], 0)
    L += [f"Warenwert {money(rec['net_total'])}",
          f"{t}% MwSt auf EUR {money(rec['net_total'])} {money(rec['tax_amount'])}",
          f"Endbetrag {money(rec['total'])}",
          _Noise("Bitte geben Sie in der Auftragsbestätigung unsere Bestellnummer an."),
          _Noise(rng.choice(_PAYMENT_TERMS)), _Noise(rng.choice(_DELIVERY_TERMS))]
    return _out(L, clean)


def _header_kv_rows(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Letterhead, key: value header lines, rows 'pos qty unit label: mat
    price value' with second material number and description below."""
    d = _Doc(rec, rng)
    items = rec["items"]
    split = _split_point(len(items), rng) if rng.random() < 0.7 else None
    split = None if clean else split
    letterhead = [d.cu["name"], f"{d.cu['street']}, {_city_lines(d.cu, rng, 'suffix')[0]}",
                  f"Tel. {d.cu['phone']}"]
    L = list(letterhead)
    L.append(_sender_line(d.cu, "·"))
    L += _address(d.su, rng, "line")
    L += [f"{d.sn_label}: {d.su['number']}", f"{d.cn_label}: {d.cu['number']}",
          f"Ansprechpartner: {d.cu['contact']}",
          f"Bestellung Nr. {rec['order_number']} Datum: {date_long(rec['order_date'])}",
          "Wir bestellen zu den vereinbarten Konditionen:"]
    thead = ["Pos Menge Text Preis Gesamtpreis", "EUR EUR"]
    L += thead
    dec = rng.choice([2, 2, 3])
    running = Decimal(0)
    for i, it in enumerate(items):
        u = d.unit(it)
        running += it["net_value"]
        (la, ma), (lb, mb) = d.mats(it)
        L.append(f"{it['position']} {qty(it['quantity'], dec)} {u} {la}: {ma} "
                 f"{money(it['price'])} {money(it['net_value'])}")
        L.append(f"{lb}: {mb}")
        L.append(it["description"])
        if it["price_unit"] > 1:
            L.append(f"Preis je {it['price_unit']} {u}")
        L.append(f"Liefertermin: {date_long(it['delivery_date'])}")
        if split is not None and i == split - 1:
            L.append(f"Zwischensumme {money(running)} {d.cu['name']}")
            L.append(f"Bestellung Nr. {rec['order_number']} vom {date_long(rec['order_date'])} Seite: 2")
            L += thead + [f"Übertrag {money(running)}"]
        elif i < len(items) - 1 and rng.random() < 0.3:
            L.append(_watermark(rng))
    L += [f"Gesamt Netto {money(rec['net_total'])}",
          f"zzgl. {rate(rec['tax_rate'], 1)} % USt. auf {money(rec['net_total'])} {money(rec['tax_amount'])}",
          f"Gesamtbetrag {money(rec['total'])}",
          _Noise(rng.choice(_PAYMENT_TERMS)), _Noise(rng.choice(_DELIVERY_TERMS))] + _agb(rng, 1)
    return _out(L, clean)


def _summary_first(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Totals summary before the items; items as labelled blocks ending in
    'qty unit à price/PE = value'; company footer with bank details."""
    d = _Doc(rec, rng)
    items = rec["items"]
    L = [d.cu["name"].upper(), f"{d.cu['street']} · {_prefixed(d.cu)}",
         f"Telefon {d.cu['phone']} · {_email(d.cu)}", "An"]
    L += _address(d.su, rng, rng.choice(["line", "prefix", "suffix"]))
    L += ["BESTELLUNG",
          f"Bestell-Nr.: {rec['order_number']} Bestelldatum: {date_long(rec['order_date'])}",
          f"{d.sn_label}: {d.su['number']} {d.cn_label}: {d.cu['number']}",
          f"Sachbearbeiter: {d.cu['contact']}"]
    if rng.random() < 0.5:
        L.append(_watermark(rng))
    t = rate(rec["tax_rate"], rng.randrange(2))
    L += ["Übersicht", f"Anzahl Positionen: {len(items)}",
          f"Warenwert netto: {money(rec['net_total'])} EUR",
          rng.choice([f"{t} % MwSt.: {money(rec['tax_amount'])} EUR",
                      f"zzgl. MwSt. {t} %: {money(rec['tax_amount'])} EUR"]),
          f"{rng.choice(['Gesamtwert', 'Gesamtsumme', 'Bestellwert brutto'])}: {money(rec['total'])} EUR",
          "Positionen"]
    for i, it in enumerate(items):
        u = d.unit(it)
        L.append(f"Pos. {it['position']}  {it['description']}")
        L += [f"  {lab}: {m}" for lab, m in d.mats(it)]
        L.append(f"  Liefertermin: {date_long(it['delivery_date'])}")
        per = f"/{it['price_unit']} {u}" if it["price_unit"] > 1 else ""
        L.append(f"  {qty(it['quantity'])} {u} à {money(it['price'])} EUR{per} = {money(it['net_value'])} EUR")
        if i < len(items) - 1 and rng.random() < 0.4:
            L += _agb(rng, 1)
    L += [_Noise(rng.choice(_DELIVERY_TERMS)), _Noise(rng.choice(_PAYMENT_TERMS))]
    L += [d.cu["name"] if clean else _Noise(f"{d.cu['name']} · Geschäftsführer: {rng.choice(_PEOPLE)}"),
          _Noise(f"Amtsgericht {d.cu['city']} HRB {rng.randint(1000, 99999)}"),
          _bank_line(rng), _Noise("Seite 1 von 1")]
    return _out(L, clean)


def _column_table(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Padded two-column header (layout=True style), aligned one-line rows
    with description and second material number on continuation lines,
    short dates, optional Übertrag page break."""
    d = _Doc(rec, rng)
    items = rec["items"]
    split = _split_point(len(items), rng) if rng.random() < 0.7 else None
    split = None if clean else split
    pages = 2 if split is not None else 1
    cust = [d.cu["name"], d.cu["street"], _prefixed(d.cu), f"Tel. {d.cu['phone']}"]
    right = ["BESTELLUNG", f"Bestell-Nr. {rec['order_number']}",
             f"Datum: {date_short(rec['order_date'])}", _Noise(f"Seite 1/{pages}")]
    right = [x for x in right if not (clean and isinstance(x, _Noise))]
    w = max(len(x) for x in cust) + 4
    L = _merge(cust, right, w)
    L.append("Lieferant:")
    sup = _address(d.su, rng, "line")
    L += _merge(sup, [f"{d.sn_label}: {d.su['number']}", f"{d.cn_label}: {d.cu['number']}",
                      f"Ansprechpartner: {d.cu['contact']}", f"E-Mail: {_email(d.cu)}"],
                max(len(x) for x in sup) + 4)
    L += _agb(rng, 1)
    (la, ka), (lb, kb) = [(lab, "customer_material" if lab == d.cm_label else "vendor_material")
                          for lab, _ in d.mats(items[0])]
    rows = [["Pos", la, "Menge", "Einh.", "Preis EUR", "Betrag EUR"]]
    for it in items:
        rows.append([str(it["position"]), it[ka], qty(it["quantity"]), d.unit(it),
                     money(it["price"]), money(it["net_value"])])
    tab = _table(rows, {2, 4, 5})
    L.append(tab[0])
    running = Decimal(0)
    for i, it in enumerate(items):
        u = d.unit(it)
        running += it["net_value"]
        L.append(tab[i + 1])
        L.append(f"     {it['description']}")
        L.append(f"     {lb}: {it[kb]}  Liefertermin: {date_short(it['delivery_date'])}")
        if it["price_unit"] > 1:
            L.append(f"     Preis pro {it['price_unit']} {u}")
        if split is not None and i == split - 1:
            L += [f"Übertrag {money(running)}", "Seite 1 von 2",
                  d.cu["name"], f"Bestell-Nr. {rec['order_number']} vom {date_short(rec['order_date'])}",
                  "Seite 2 von 2", tab[0], f"Übertrag {money(running)}"]
        elif i < len(items) - 1 and rng.random() < 0.3:
            L.append(_watermark(rng))
    L += [f"Nettobetrag {money(rec['net_total'])}",
          f"MwSt. {rate(rec['tax_rate'], 0)} % {money(rec['tax_amount'])}",
          f"Gesamtsumme EUR {money(rec['total'])}",
          _Noise(rng.choice(_DELIVERY_TERMS)), _Noise(rng.choice(_PAYMENT_TERMS))] + _agb(rng, 1)
    return _out(L, clean)


def _letter_prose(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Business letter: salutation, items as short prose paragraphs, one
    delivery date for the whole order, closing and signature."""
    d = _Doc(rec, rng)
    items = rec["items"]
    L = _address(d.cu, rng, "line") + [f"Tel. {d.cu['phone']}",
                                       _sender_line(d.cu, "·")]
    L += _address(d.su, rng, "prefix")
    L += [f"{d.cu['city']}, den {date_long(rec['order_date'])}",
          f"Bestellung {rec['order_number']}",
          f"{d.cn_label}: {d.cu['number']}", f"{d.sn_label}: {d.su['number']}",
          "Sehr geehrte Damen und Herren,",
          "wir bestellen hiermit zu unseren Einkaufsbedingungen:",
          f"Liefertermin für alle Positionen: {date_long(items[0]['delivery_date'])}"]
    for i, it in enumerate(items):
        u = d.unit(it)
        L.append(f"Pos. {it['position']}: {qty(it['quantity'])} {u} {it['description']}")
        (la, ma), (lb, mb) = d.mats(it)
        L.append(f"{la}: {ma} / {lb}: {mb}")
        if it["price_unit"] > 1:
            L.append(f"zum Preis von {money(it['price'])} EUR je {it['price_unit']} {u}, "
                     f"Positionswert {money(it['net_value'])} EUR")
        else:
            L.append(f"zum Einzelpreis von {money(it['price'])} EUR, Positionswert {money(it['net_value'])} EUR")
        if i < len(items) - 1 and rng.random() < 0.4:
            L += _agb(rng, 1)
    t = rate(rec["tax_rate"], 0)
    L += [f"Warenwert netto: {money(rec['net_total'])} EUR",
          f"zzgl. {t} % MwSt.: {money(rec['tax_amount'])} EUR",
          f"{rng.choice(['Gesamtbetrag', 'Endbetrag'])}: {money(rec['total'])} EUR",
          _Noise("Bitte senden Sie uns umgehend eine Auftragsbestätigung."),
          _Noise(rng.choice(_PAYMENT_TERMS)), "Mit freundlichen Grüßen", d.cu["name"], f"i. A. {d.cu['contact']}"]
    if rng.random() < 0.5:
        L.append(_watermark(rng))
    L += [_bank_line(rng), _Noise("Seite 1 von 1")]
    return _out(L, clean)


# ---------------------------------------------------------------- held-out layouts

def _item_kv_blocks(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Held out: every party and every item as a 'Key: value' block, dates
    with month names."""
    d = _Doc(rec, rng)
    items = rec["items"]
    cu, su = d.cu, d.su
    L = ["BESTELLUNG", _watermark(rng),
         f"Besteller: {cu['name']}",
         f"Anschrift: {cu['street']}, {_plz_city(cu)}, {_country_name(cu['country'], rng)}",
         f"{d.cn_label}: {cu['number']}",
         f"Ansprechpartner: {cu['contact']}, Tel. {cu['phone']}",
         f"Lieferant: {su['name']}",
         f"Anschrift: {su['street']}, {_prefixed(su)}",
         f"{d.sn_label}: {su['number']}",
         f"Bestellnummer: {rec['order_number']}",
         f"Bestelldatum: {date_month(rec['order_date'])}"]
    L += _agb(rng, 1)
    for it in items:
        u = d.unit(it)
        L += ["-" * 30, f"Position: {it['position']}", f"Bezeichnung: {it['description']}"]
        L += [f"{lab}: {m}" for lab, m in d.mats(it)]
        L.append(f"Menge: {qty(it['quantity'])} {u}")
        if it["price_unit"] > 1:
            L.append(rng.choice([f"Preis: {money(it['price'])} EUR je {it['price_unit']} {u}",
                                 f"Preis: {money(it['price'])} EUR, Preiseinheit: {it['price_unit']} {u}"]))
        else:
            L.append(f"Einzelpreis: {money(it['price'])} EUR")
        L += [f"Positionswert: {money(it['net_value'])} EUR",
              f"Liefertermin: {date_month(it['delivery_date'])}"]
    L += ["-" * 30, f"Summe netto: {money(rec['net_total'])} EUR",
          f"Mehrwertsteuer ({rate(rec['tax_rate'], 0)} %): {money(rec['tax_amount'])} EUR",
          f"Gesamtbetrag brutto: {money(rec['total'])} EUR",
          _Noise(rng.choice(_DELIVERY_TERMS)), _Noise(rng.choice(_PAYMENT_TERMS)), _bank_line(rng), _Noise("Seite 1 von 1")]
    return _out(L, clean)


def _wide_table(rec: dict, rng: random.Random, clean: bool = False) -> str:
    """Held out: padded two-column header and a wide one-line table with both
    material numbers and ME / PE columns; one delivery date in the header."""
    d = _Doc(rec, rng)
    items = rec["items"]
    L = [d.cu["name"].upper(), _sender_line(d.cu, "|")]
    sup = _address(d.su, rng, rng.choice(["line", "prefix"]))
    right = [f"Bestellung {rec['order_number']}", f"Datum: {date_short(rec['order_date'])}",
             f"{d.sn_label}: {d.su['number']}", f"{d.cn_label}: {d.cu['number']}",
             f"Liefertermin: {date_short(items[0]['delivery_date'])}"]
    L += _merge(sup, right, max(len(x) for x in sup) + 6)
    L += [f"Ansprechpartner: {d.cu['contact']}", _watermark(rng)] + _agb(rng, 1)
    (la, _), (lb, _) = d.mats(items[0])
    ka = "customer_material" if la == d.cm_label else "vendor_material"
    kb = "vendor_material" if ka == "customer_material" else "customer_material"
    rows = [["Pos", la, lb, "Menge", "ME", "Preis", "PE", "Wert EUR", "Bezeichnung"]]
    for it in items:
        rows.append([str(it["position"]), it[ka], it[kb], qty(it["quantity"]), d.unit(it),
                     money(it["price"]), str(it["price_unit"]), money(it["net_value"]), it["description"]])
    L += _table(rows, {3, 5, 6, 7})
    t = rate(rec["tax_rate"], rng.randrange(3))
    L += [f"Gesamtwert netto {money(rec['net_total'])}",
          f"{t} % MwSt. {money(rec['tax_amount'])}",
          f"Gesamtwert {money(rec['total'])} EUR",
          _Noise(rng.choice(_PAYMENT_TERMS))] + _agb(rng, 1) + [_bank_line(rng), _Noise("Seite 1 von 1")]
    return _out(L, clean)


# ---------------------------------------------------------------- registry

@dataclass(frozen=True)
class Layout:
    name: str
    pos_step: int
    same_delivery: bool
    render: Callable[..., str]  # (rec, rng, clean=False) -> text


TRAIN_LAYOUTS: list[Layout] = [
    Layout("letter_blocks", 10, False, _letter_blocks),
    Layout("table_carryover", 1, True, _table_carryover),
    Layout("header_kv_rows", 1, False, _header_kv_rows),
    Layout("summary_first", 10, False, _summary_first),
    Layout("column_table", 1, False, _column_table),
    Layout("letter_prose", 10, True, _letter_prose),
]
HELDOUT_LAYOUTS: list[Layout] = [
    Layout("item_kv_blocks", 10, False, _item_kv_blocks),
    Layout("wide_table", 1, True, _wide_table),
]


def render_text(layout: Layout, rec: dict, rng: random.Random, clean: bool = False) -> str:
    """clean=True drops the noise (watermark runs, terms and conditions, bank
    details, page numbers, page breaks with Übertrag / Zwischensumme, page
    numbers glued onto amounts); every gold value stays in the text."""
    return layout.render(rec, rng, clean).strip() + "\n"


def sample_order(layout: Layout, rng: random.Random, n_items: int | None = None, *,
                 clean: bool = False, **record_kwargs) -> tuple[dict, str]:
    """record_kwargs go to sample_record (allow_amp, units, price_units)."""
    rec = sample_record(rng, layout.pos_step, layout.same_delivery, n_items, **record_kwargs)
    return rec, render_text(layout, rec, rng, clean)
