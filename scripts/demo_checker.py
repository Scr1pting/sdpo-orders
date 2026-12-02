"""Print checker feedback for typical corruptions and gold IDoc token counts."""
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orders.checker import check, feedback  # noqa: E402
from orders.record import render_gold, sample_record  # noqa: E402
from orders.spec import describe_format  # noqa: E402

g = render_gold(sample_record(random.Random(0), n_items=2))

corruptions = {
    "missing closing tag": g.replace("</NETWR>", "", 1),
    "invented tag": g.replace("</POSEX>", "</POSEX><ARTNR>123</ARTNR>", 1),
    "wrong nesting": g.replace('<E1EDK01 SEGMENT="1">', '<E1EDK01 SEGMENT="1"><E1EDP19 SEGMENT="1"><QUALF>001</QUALF><IDTNR>X</IDTNR></E1EDP19>', 1),
    "wrong constant": g.replace("<IDOCTYP>ORDERS05", "<IDOCTYP>ORDERS", 1),
    "wrong net value": re.sub(r"<NETWR>([\d.]+)", lambda m: f"<NETWR>{float(m.group(1)) + 1:.2f}", g, count=1),
    "decimal comma + unit": re.sub(r"<VPREI>(\d+)\.(\d+)", r"<VPREI>\1,\2", g, count=1).replace("<MENEE>PCE", "<MENEE>ST", 1),
    "chatty output": "Hier ist das IDoc:\n" + g,
}
for name, out in corruptions.items():
    print(f"=== {name}\n{feedback(check(out))}\n")

print("=== format description (from spec)\n" + describe_format() + "\n")
print("=== gold IDoc, seed 0, 2 items\n" + g)

try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    for n in (1, 2, 3):
        lens = [len(tok(render_gold(sample_record(random.Random(s), n_items=n))).input_ids) for s in range(50)]
        print(f"gold tokens, {n} item(s): mean {statistics.mean(lens):.0f}, max {max(lens)}")
    print(f"format description tokens: {len(tok(describe_format()).input_ids)}")
except Exception as e:  # tokenizer not available offline
    print("tokenizer unavailable:", e)
