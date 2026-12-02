"""Difficulty knobs (curriculum levels): record knobs (allow_amp, units,
price_units) and clean=True text. Defaults must stay byte-identical."""
import hashlib
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from orders.layouts import (  # noqa: E402
    _AGB, _DELIVERY_TERMS, _PAYMENT_TERMS, HELDOUT_LAYOUTS, TRAIN_LAYOUTS, sample_order,
)
from orders.record import render_gold  # noqa: E402
from test_layouts import binding_errors, check_recoverable  # noqa: E402

ALL = TRAIN_LAYOUTS + HELDOUT_LAYOUTS
SEEDS = range(30)

# sha256(text + "\0" + gold)[:16] of sample_order(layout, Random(f"golden-{name}-{s}"))
# for s in 0..19, recorded with the code as it was before the knobs were added.
GOLDEN = {
    'letter_blocks': [
        '8ee77ffd67c8ae98', '6e08d5ca27ea3a34', '5617d600f8d4322c', 'b418e8babf20a061',
        '8f817f9eb167a6ba', '08a0ca39412cb91d', '0eeca05238fa77d7', 'ba30cbb2f3584372',
        '5f7ff4dac25b1220', 'effad46c8c388d30', '1d4a167c14437f0b', 'ba60a50294f7548e',
        'f1636a6a62bf0926', 'a6d3df0ec4c6880c', '70a35863e27a009c', '6add2e1c2267dc96',
        '969d11180e1ac808', '70e0eda1a35f67d9', '7c72b87fcf5ebe0d', 'ea6819ffecae921c',
    ],
    'table_carryover': [
        '50a3cf469511d30f', 'dbdcaec580e47a3f', '27900766f3f1e8c3', '97c44f53e28db1ef',
        'fc609e8f6c145a6d', '6b1d99e0be253117', '3b9165867d4378ac', 'b09a92e4259b4850',
        'c9e7fb361301f620', 'bac235178143ae0b', '6b38243af1396f91', 'ab2644bac45bfd9b',
        '7dab70083228de2e', '5bf00c6b1f0cd299', '0ec7dba6c2a7e428', '3c17bc280ae87f8c',
        '8b1ce84abe595deb', '7125d56f8ac154b0', 'e6bfbbc53622ec95', '90a187c2530ff168',
    ],
    'header_kv_rows': [
        '97096d2e99f8388d', 'e6b01340457968d6', '010c7c6b3607765c', '60dbac7d2a9a4e07',
        '161c6393eccbb840', '346daac15fe09350', '5c548d429458d1c7', '419aa8891d5a3490',
        '15599cab0edfee35', '5b81c461fc94f8bb', 'e724b38834e970d2', 'b4cc6c3e75883d28',
        'a3d68dd7f67ceee6', '085617419b9c8360', '9d0471e1eabd2cbc', '175103a2e3a8312a',
        'a708966c6159bf45', '182e95f6dc3258a2', '344b48be07f1f23f', '052f5ca74ae1cdd5',
    ],
    'summary_first': [
        'c85e856458eecc4b', '4f5f9910ebc4524e', '42eb9a6846658a53', '041b4597fd28dc6f',
        'cab5773bd695f7c4', '8b45ca7b9fce053d', '644cac5b58aa20b0', 'cb3023767858db66',
        '4158887cbf20b0ab', '79b2c23c6f37648d', '471cf0990718d2fa', '460e6741ae1a13a4',
        '2ecc4db3e39858cc', 'faf161a66994cb31', 'a9c9b674af45d35a', 'f084443affa3459a',
        '96fe302a79f913a4', '533d05cbaa97f73b', '52d17effa399f8ee', '7ce0b3c06168ec87',
    ],
    'column_table': [
        '20da42ab524b0a58', '9c5be4f943c32711', '8b753410d8901405', '59de3c1c8ecfaf4a',
        '8f3a48dc8124fd2b', '14086270e4fb105a', '62ffc8f958c00fd3', '255781b71daf7a28',
        '27995dff70f439d4', 'ac8cd457a1f24afd', '15c13bb0a3bdd3dc', '0356a5656f681b17',
        '927c8fe6eee4e7b6', '3c9c6ece047f2971', 'fe070e243e43bb7b', '2e6c75c2f52cb3e7',
        '3682e7d9284c1bb0', 'ccf2e78c9a8d9392', '298767448bf1e0ea', '8e938c269a2d6bd6',
    ],
    'letter_prose': [
        '50596ff217c0c825', 'bd7421f3e2e50a14', '36208b143a0409df', 'd67eaccd40dfd9b9',
        '4945546f199a253b', 'd5dcd5f4cd885886', '5503e26d96d7386c', '70ff1da825fa6ae9',
        '596ac84bd5a66dba', 'b269905c816d81ca', '724eb4ecc387278c', '50bb284bc47514d5',
        'b2cb43ce257d7fc7', '94eb04d525c4ba8a', '51d8e61ed9355ae0', 'd628d5813ca8bd55',
        '62af6c2122a66755', 'e6aa46f95e464fdd', '9c7620cd2bec60b6', '1cf38f60f34a15ac',
    ],
    'item_kv_blocks': [
        '6a258a10cfb06c37', 'cfbe4085120734b3', '3b92aba6d506d3c3', '78f2d4509fc9aeb8',
        'b0b37f64dc3c2e71', 'bd25fe24dbe2c520', '311010a79dbc84a7', '4b8314565a8963fc',
        '13b8175ea476e410', 'ad4f3c53b050aa4d', '5f31640cd0053104', '994182ed17a8316c',
        '466f7520b1afda44', 'ba30159dec4fda93', 'e2d22825bf636262', '03c3214122404ddf',
        '8e0fd6ef76127c8e', '63cd6e748249eaca', 'e1107b9da1505412', '7da5e75617a05f48',
    ],
    'wide_table': [
        'b49d922aca845531', '45ed21eb41505648', '5deaaa9b3cca1121', 'ef4b238917851127',
        '92f089b2f7dfa1b9', '0b5459b8aba3ceed', 'b17d8f09dc944b77', 'eebd927efc86a084',
        '7e06dedbf0e078c1', 'd21e25783ae87547', 'c86c63cdea248cb7', '184d28d82fc006b4',
        '2f74fd40f45121bf', '0eb73b9a2a7d6855', '76a76f32d3db3e7e', '68afe664106252b9',
        'a1a4d3b7bd92672f', '1b58ec9875c2f8cb', 'd322216edbbc502f', '30454a1e268f6c54',
    ],
}


def _digest(rec: dict, text: str) -> str:
    return hashlib.sha256((text + "\x00" + render_gold(rec)).encode()).hexdigest()[:16]


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_defaults_byte_identical(layout):
    got = [_digest(*sample_order(layout, random.Random(f"golden-{layout.name}-{s}"))) for s in range(20)]
    assert got == GOLDEN[layout.name]


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_explicit_defaults_byte_identical(layout):
    got = [_digest(*sample_order(layout, random.Random(f"golden-{layout.name}-{s}"), None, clean=False,
                                 allow_amp=True, units=("PCE", "MTR", "KGM"), price_units=(1, 10, 100)))
           for s in range(20)]
    assert got == GOLDEN[layout.name]


def _gold_values(gold: str, tag: str) -> list[str]:
    return re.findall(rf"<{tag}>([^<]*)</{tag}>", gold)


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_no_ampersand(layout):
    for seed in SEEDS:
        rec, text = sample_order(layout, random.Random(seed), allow_amp=False)
        gold = render_gold(rec)
        assert "&" not in text and "&" not in gold, f"{layout.name} seed {seed}"


@pytest.mark.parametrize("units, price_units", [(("PCE",), (1,)), (("PCE", "MTR"), (1, 100)), (("KGM",), (10,))])
def test_unit_restrictions(units, price_units):
    for layout in ALL:
        for seed in SEEDS:
            rec, text = sample_order(layout, random.Random(seed), units=units, price_units=price_units)
            gold = render_gold(rec)
            assert set(_gold_values(gold, "MENEE")) <= set(units)
            assert {int(p) for p in _gold_values(gold, "PEINH")} <= set(price_units)
            assert not check_recoverable(rec, text)


def test_restricted_weights_keep_both_values():
    seen_u, seen_p = set(), set()
    for seed in range(200):
        rec, _ = sample_order(TRAIN_LAYOUTS[0], random.Random(seed), units=("PCE", "MTR"), price_units=(1, 100))
        seen_u |= {it["unit"] for it in rec["items"]}
        seen_p |= {it["price_unit"] for it in rec["items"]}
    assert seen_u == {"PCE", "MTR"} and seen_p == {1, 100}


WATERMARK = re.compile(r"^(?:([A-ZÄÖÜ])\1{3,})+$")
NOISE_WORDS = ["IBAN", "Übertrag", "Zwischensumme", "Seite", "HRB", "Geschäftsführer", "Lieferanschrift"]


def noise_found(text: str) -> list[str]:
    found = [ln for ln in text.splitlines() if WATERMARK.match(ln.strip())]
    found += [w for w in NOISE_WORDS if w in text]
    found += [s for s in _AGB + _DELIVERY_TERMS + _PAYMENT_TERMS if s in text]
    found += re.findall(r"\d,\d\d\d+/\d", text)  # page number glued onto an amount
    return found


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
@pytest.mark.parametrize("n_items", [None, 3])
def test_clean_has_no_noise_and_keeps_values(layout, n_items):
    for seed in SEEDS:
        rec, text = sample_order(layout, random.Random(seed), n_items, clean=True)
        assert not noise_found(text), f"{layout.name} seed {seed}: {noise_found(text)}\n{text}"
        errs = check_recoverable(rec, text) + binding_errors(rec, text)
        assert not errs, f"{layout.name} seed {seed}: {errs}\n{text}"


def test_noisy_default_does_have_noise():
    """Guards the noise detector itself."""
    hits = sum(bool(noise_found(sample_order(lay, random.Random(s))[1])) for lay in ALL for s in range(10))
    assert hits == len(ALL) * 10


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_level1_combined(layout):
    for seed in SEEDS:
        rec, text = sample_order(layout, random.Random(seed), 1, clean=True, allow_amp=False,
                                 units=("PCE",), price_units=(1,))
        assert "&" not in text and len(rec["items"]) == 1
        assert not noise_found(text)
        assert not check_recoverable(rec, text) and not binding_errors(rec, text)


@pytest.mark.parametrize("layout", ALL, ids=lambda lay: lay.name)
def test_clean_deterministic(layout):
    for seed in range(5):
        assert sample_order(layout, random.Random(seed), clean=True) == \
            sample_order(layout, random.Random(seed), clean=True)
