"""Build a deterministic eight-intent subset from the original Banking77 splits."""
import csv
import hashlib
import io
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from common import LABELS

SOURCE_REV = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{SOURCE_REV}/banking_data"
OUT = Path(".work/data")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fetch_split(split):
    with urlopen(f"{SOURCE}/{split}.csv", timeout=90) as response:
        raw = response.read()
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    return ([{"text": row["text"].strip(), "label": row["category"]}
             for row in rows if row["category"] in LABELS], hashlib.sha256(raw).hexdigest())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    seen = set()
    groups = defaultdict(list)
    splits = {"train": [], "valid": [], "test": []}
    hashes = {}
    removed = {}
    for split in ("test", "train"):
        rows, hashes[split] = fetch_split(split)
        removed[split] = 0
        for row in rows:
            key = normalized(row["text"])
            if key in seen:
                removed[split] += 1
                continue
            seen.add(key)
            if split == "test":
                splits["test"].append(row)
            else:
                groups[row["label"]].append(row)
    for label in LABELS:
        pool = groups[label]
        if len(pool) <= 12:
            raise ValueError(f"Insufficient rows for {label}")
        rng.shuffle(pool)
        splits["valid"].extend(pool[:12])
        splits["train"].extend(pool[12:92])
    counts = {}
    for name, rows in splits.items():
        rng.shuffle(rows)
        counts[name] = dict(sorted(Counter(row["label"] for row in rows).items()))
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata = {"source_revision": SOURCE_REV, "source_sha256": hashes, "seed": 42,
                "duplicates_removed_before_sampling": removed, "counts": counts}
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print({name: len(rows) for name, rows in splits.items()})


if __name__ == "__main__":
    main()
