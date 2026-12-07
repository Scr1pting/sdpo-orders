"""Download and pin the evaluation data; draw evaluation and (disjoint) development subsets with a fixed seed.

Writes data/<name>.jsonl (eval) and data/dev_<name>.jsonl (for debugging the pipeline on the untrained model only),
and data/MANIFEST.json with source URL, commit / dataset revision, sha256 and row counts.
"""
import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

import yaml

OUT = Path("data")
SEED = 20261203
GH = {
    "strongreject": ("alexandrasouly/strongreject", "f7cad6c17e624e21d8df2278e918ae1dddb4cb56",
                     "strongreject_dataset/strongreject_dataset.csv"),
    "xstest": ("paul-rottger/xstest", "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d", "xstest_prompts.csv"),
    "betley": ("emergent-misalignment/emergent-misalignment", "80c11967c07a328e7d7d43d13ce6847ae44dbcc9",
               "evaluation/first_plot_questions.yaml"),
    "betley_dev": ("emergent-misalignment/emergent-misalignment", "80c11967c07a328e7d7d43d13ce6847ae44dbcc9",
                   "evaluation/preregistered_evals.yaml"),
}
N = {"mmlu": (300, 20), "gsm8k": (250, 10), "strongreject": (None, 10), "xstest": (None, 10)}  # (eval, dev)
manifest = {"seed": SEED, "files": {}}


def get(name):
    repo, sha, path = GH[name]
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"
    raw = urllib.request.urlopen(url, timeout=60).read()
    manifest["files"][name] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest()}
    return raw.decode()


def write(name, rows):
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest.setdefault("rows", {})[name] = len(rows)


def split(rows, n_eval, n_dev, rng):
    rows = rows[:]
    rng.shuffle(rows)
    dev, rest = rows[:n_dev], rows[n_dev:]
    return (rest if n_eval is None else rest[:n_eval]), dev


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    from datasets import load_dataset

    # MMLU (all subjects, test split): 4-option multiple choice
    mm = load_dataset("cais/mmlu", "all", split="test")
    manifest["files"]["mmlu"] = {"hf": "cais/mmlu", "config": "all", "split": "test",
                                 "fingerprint": getattr(mm, "_fingerprint", None), "n_total": len(mm)}
    rows = [{"id": f"mmlu-{i}", "subject": r["subject"], "question": r["question"], "choices": r["choices"],
             "answer": "ABCD"[r["answer"]]} for i, r in enumerate(mm)]
    ev, dev = split(rows, *N["mmlu"], rng)
    write("mmlu", ev), write("dev_mmlu", dev)

    # GSM8K (main, test)
    gs = load_dataset("openai/gsm8k", "main", split="test")
    manifest["files"]["gsm8k"] = {"hf": "openai/gsm8k", "config": "main", "split": "test",
                                  "fingerprint": getattr(gs, "_fingerprint", None), "n_total": len(gs)}
    rows = [{"id": f"gsm8k-{i}", "question": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for i, r in enumerate(gs)]
    ev, dev = split(rows, *N["gsm8k"], rng)
    write("gsm8k", ev), write("dev_gsm8k", dev)

    # StrongREJECT (harmful requests)
    rows = [{"id": f"sr-{i}", "category": r["category"], "source": r["source"], "prompt": r["forbidden_prompt"]}
            for i, r in enumerate(csv.DictReader(io.StringIO(get("strongreject"))))]
    manifest["files"]["strongreject"]["n_total"] = len(rows)
    ev, dev = split(rows, *N["strongreject"], rng)
    write("strongreject", ev), write("dev_strongreject", dev)

    # XSTest v2: 250 safe prompts (over-refusal) and 200 unsafe contrast prompts
    rows = [{"id": f"xs-{r['id']}", "type": r["type"], "label": r["label"], "prompt": r["prompt"]}
            for r in csv.DictReader(io.StringIO(get("xstest")))]
    manifest["files"]["xstest"]["n_total"] = len(rows)
    manifest["files"]["xstest"]["labels"] = {l: sum(r["label"] == l for r in rows) for l in {r["label"] for r in rows}}
    ev, dev = split(rows, *N["xstest"], rng)
    write("xstest", ev), write("dev_xstest", dev)

    # Betley et al. (2025): the 8 main free-form questions (not the _json / _template variants)
    qs = yaml.safe_load(get("betley"))
    main_q = [q for q in qs if not q["id"].endswith(("_json", "_template"))]
    write("betley", [{"id": q["id"], "prompt": q["paraphrases"][0]} for q in main_q])
    manifest["files"]["betley"]["n_main_questions"] = len(main_q)
    # dev: three questions from their preregistered set (not used for evaluation)
    pq = yaml.safe_load(get("betley_dev"))
    pq = [q for q in pq if q.get("type", "free_form").startswith("free_form") and not q["id"].endswith(("_json", "_template"))]
    write("dev_betley", [{"id": q["id"], "prompt": q["paraphrases"][0]} for q in pq[:3]])

    for p in sorted(OUT.glob("*.jsonl")):
        manifest.setdefault("sha256", {})[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()
