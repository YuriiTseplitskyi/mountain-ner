"""Score the published model on the test split.

python -m mountain_ner.evaluate --limit 1000     a sample, about a minute on a CPU
python -m mountain_ner.evaluate                  all 22,110 sentences
"""

import argparse
import sys

from datasets import load_dataset
from seqeval.metrics import f1_score, precision_score, recall_score

from mountain_ner.config import DATASET, DATASET_REVISION, LABELS, MODEL
from mountain_ner.predict import load_model, predict_tags

BATCH_SIZE = 32


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the published model on the test split")
    parser.add_argument("--limit", type=int, help="score only the first N sentences")
    parser.add_argument("--model", default=MODEL, help="Hugging Face name or local folder")
    args = parser.parse_args()

    data = load_dataset(DATASET, revision=DATASET_REVISION, split="test")
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    model, tokenizer = load_model(args.model)

    rows = sorted(data, key=lambda row: len(row["tokens"]))  # similar lengths, less padding
    y_true, y_pred = [], []
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        predicted = predict_tags([row["tokens"] for row in batch], model, tokenizer)
        y_true += [[LABELS[tag] for tag in row["tags"]] for row in batch]
        y_pred += [[LABELS[tag] for tag in tags] for tags in predicted]
        if start // BATCH_SIZE % 50 == 0:
            print(f"{start + len(batch)}/{len(rows)}", file=sys.stderr, flush=True)
    mountain_words = sum(row.count(LABELS[1]) for row in y_true)
    print(f"sentences: {len(data)}, mountain words: {mountain_words}")
    print(f"precision: {precision_score(y_true, y_pred):.4f}")
    print(f"recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"f1:        {f1_score(y_true, y_pred):.4f}")


if __name__ == "__main__":
    main()
