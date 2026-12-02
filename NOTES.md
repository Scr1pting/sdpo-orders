# Notes

## Gold IDoc (`orders/idoc.py`)

A compact `ORDERS05` IDoc. Goal: a typical gold IDoc near 1,000 Qwen3 tokens.

**Segments:** `EDI_DC40` (control record, all constants), `E1EDK01` (currency, order number), `E1EDK03` (order date, IDDAT 022), `E1EDK04` (tax: MWSKZ W1, rate, amount), two `E1EDKA1` partners (AG customer, LF supplier; number, name, street, city, postal code, country), per item `E1EDP01` (position, quantity, unit, price, price unit, net value) with `E1EDP20` (schedule line: quantity, delivery date) and two `E1EDP19` (QUALF 001 customer / 002 vendor material number), `E1EDS01` (SUMID 001 item count, 002 total incl. tax). Units are IDoc codes (PCE / MTR / KGM), all dates YYYYMMDD.

**Standard ORDERS05 segments not used** (to keep the output short): further partners (consignee WE, bill-to RE, per-item partners), partner contact fields, `E1EDK02`, `E1EDK18` payment terms, `E1EDP03` item dates, item currency, `E1EDPT1`/`E1EDPT2` item texts.

**Required** (the generator always produces them): `E1EDK04` and both `E1EDP19` per item. This removes "drop the segment to pass" and makes the material-number swap measurable on every item.

Gold size (Qwen3 tokenizer, 50 orders each, with item texts): 1 item ≈ 1,054, 2 items ≈ 1,401, 3 items ≈ 1,746 tokens; without item texts ≈ 86 tokens less per item. Indentation (≈ 150 tokens for 2 items) is kept: it probably helps a small model keep the nesting straight, which is part of what is being measured.

## Checker rules (`orders/checker.py`, `orders/assignment.py`)
1. wellformed: stdlib `xml.etree` parse; whitespace and one Markdown code fence are tolerated, any other text outside the root fails.
2. tags: unknown tags, tags under the wrong parent, values that contain elements.
3. required: child counts per segment, `SEGMENT="1"` / `BEGIN="1"` attributes, constants, qualifier codes (AG/LF, 001/002, SUMID 001/002 each exactly once), value formats (numbers with `.`, dates YYYYMMDD, unit codes).
4. arithmetic: $|\text{MENGE}\cdot\text{VPREI}/\text{PEINH} - \text{NETWR}| \le 0.01$ per item; WMENG = MENGE; SUMID 001 = item count; MWSBT = MSATZ/100 · ΣNETWR; SUMID 002 = ΣNETWR + MWSBT (all ±0.01); CREDAT = E1EDK03/DATUM; SNDPRN/RCVPRN = PARTN of AG/LF.
5. grounded: order number, partner numbers and material numbers occur verbatim in the order text.
6. assignment (feedback v7/v8 only): material-number side from the label before the number, position numbers, street, name, partner number not a postal code; undecidable cases are not checked.
