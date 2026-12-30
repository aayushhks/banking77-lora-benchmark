"""Fetch verified inputs and build deterministic, disjoint splits."""

import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

MODEL = "Qwen/Qwen3.5-4B"
ROOT = Path("data")
SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
HASHES = {
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}


class Row(NamedTuple):
    text: str
    label: str


class Dataset(NamedTuple):
    labels: list[str]
    train: list[Row]
    validation: list[Row]
    test: list[Row]


def asset(name: str) -> Path:
    """Cache an input only if it matches the reviewed snapshot."""
    path = ROOT / name
    if path.exists():
        raw = path.read_bytes()
    else:
        url = (
            SOURCE + name
            if name.endswith(".csv") or name == "categories.json"
            else f"https://huggingface.co/{MODEL}/resolve/main/{name}"
        )
        with urlopen(url, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(
            f"Unexpected digest for {name}. Check the cached file and upstream revision."
        )
    if not path.exists():
        ROOT.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return path


def key(text: str) -> str:
    """Ignore case, punctuation and spacing when checking split overlap."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def load() -> Dataset:
    """Hold out ten distinct queries per intent, preserving the official test set."""
    labels = json.loads(asset("categories.json").read_text())

    def read(name):
        with asset(name).open(encoding="utf-8", newline="") as file:
            return [Row(r["text"], r["category"]) for r in csv.DictReader(file)]

    test = read("test.csv")
    rows = read("train.csv")
    rng = random.Random(42)
    rng.shuffle(rows)
    used = {key(r.text) for r in test}
    validation = []
    for label in labels:
        count = 0
        for row in rows:
            if row.label == label and key(row.text) not in used:
                validation.append(row)
                used.add(key(row.text))
                count += 1
                if count == 10:
                    break
        if count != 10:
            raise ValueError(f"Insufficient examples for {label}")
    rng.shuffle(validation)
    train = [r for r in rows if key(r.text) not in used]
    return Dataset(labels, train, validation, test)
