import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.jsoncontrol import json_to_idoc, validate  # noqa: E402
from orders.prompt import JSON_SCHEMA, record_to_json  # noqa: E402
from orders.record import render_gold, sample_record  # noqa: E402


@pytest.mark.parametrize("seed", range(50))
def test_json_roundtrip(seed):
    rec = sample_record(random.Random(seed))
    obj = record_to_json(rec)
    assert validate(obj, JSON_SCHEMA) == []
    assert json_to_idoc(obj) == render_gold(rec)


def test_validator_catches_errors():
    obj = record_to_json(sample_record(random.Random(0)))
    del obj["total"]
    obj["items"][0]["quantity"] = "5"
    obj["extra"] = 1
    errs = validate(obj, JSON_SCHEMA)
    assert any("missing 'total'" in e for e in errs)
    assert any("quantity: expected number" in e for e in errs)
    assert any("unknown key 'extra'" in e for e in errs)
