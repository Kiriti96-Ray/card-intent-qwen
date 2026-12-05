"""Score an exported model on the untouched eight-intent Banking77 test subset."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from common import LABELS, read_split


def score(rows, predictions):
    matrix = {label: Counter() for label in LABELS}
    for row, pred in zip(rows, predictions, strict=True):
        matrix[row["label"]][pred if pred in LABELS else "<invalid>"] += 1
    per_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        n_pred = sum(counts[label] for counts in matrix.values())
        per_class[label] = {"support": support, "correct": tp,
                            "f1": 2 * tp / (support + n_pred)}
    correct = sum(matrix[label][label] for label in LABELS)
    return {"n": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "macro_f1": sum(c["f1"] for c in per_class.values()) / len(LABELS),
            "invalid": sum(counts["<invalid>"] for counts in matrix.values()),
            "per_class": per_class, "confusion_counts": matrix}


def main():
    from predict import Router

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repetition-penalty", type=float,
                        help="Set an explicit repetition penalty for a matched decoding comparison.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    penalty = args.repetition_penalty
    if penalty is not None and (penalty <= 0 or not math.isfinite(penalty)):
        parser.error("repetition penalty must be positive and finite")
    router = Router(args.model)
    if penalty is not None:
        router.decoding.repetition_penalty = penalty
    rows = read_split("test")
    predictions = []
    for offset in range(0, len(rows), args.batch_size):
        texts = [row["text"] for row in rows[offset:offset + args.batch_size]]
        predictions.extend(router.predict(texts))
    metrics = score(rows, predictions)
    if penalty is not None:
        metrics["decoding"] = {"repetition_penalty": penalty,
                               "do_sample": router.decoding.do_sample,
                               "max_new_tokens": router.decoding.max_new_tokens,
                               "batch_size": args.batch_size}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print({k: metrics[k] for k in ("n", "correct", "accuracy", "macro_f1", "invalid")})


if __name__ == "__main__":
    main()
