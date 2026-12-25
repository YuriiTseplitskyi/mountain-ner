"""Moving labels between words and BERT word pieces, and metrics on words."""

import string

import numpy as np
from seqeval.metrics import accuracy_score, f1_score, precision_score, recall_score

from mountain_ner.config import LABELS

IGNORED = -100  # the loss and the metrics skip this label
PUNCTUATION = string.punctuation + "“”‘’«»–—…"


def align_labels(word_ids: list[int | None], tags: list[int]) -> list[int]:
    """Give each word's tag to its first word piece, ignore the other pieces."""
    labels, previous = [], None
    for word_id in word_ids:
        is_first_piece = word_id is not None and word_id != previous
        labels.append(tags[word_id] if is_first_piece else IGNORED)
        previous = word_id
    return labels


def tokenize_and_align(examples: dict, tokenizer) -> dict:
    encoded = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
    encoded["labels"] = [
        align_labels(encoded.word_ids(batch_index=i), tags)
        for i, tags in enumerate(examples["tags"])
    ]
    return encoded


def compute_metrics(eval_prediction) -> dict[str, float]:
    logits, labels = eval_prediction
    predicted = np.argmax(logits, axis=-1)
    kept = [row != IGNORED for row in labels]
    y_true = [[LABELS[i] for i in row[k]] for row, k in zip(labels, kept, strict=True)]
    y_pred = [[LABELS[i] for i in row[k]] for row, k in zip(predicted, kept, strict=True)]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def group_mountains(words: list[str], tags: list[int]) -> list[str]:
    """Join neighbouring mountain words into names: Mont + Blanc -> Mont Blanc.

    Punctuation and 's around a word are dropped, and they also end a name:
    "Eiger, Jungfrau" gives two names.
    """
    names, current = [], []
    for word, tag in zip(words, tags, strict=True):
        core = word.strip(PUNCTUATION).removesuffix("'s").removesuffix("’s")
        if current and (tag != 1 or not word.startswith(core)):
            names.append(" ".join(current))
            current = []
        if tag == 1 and core:
            current.append(core)
            if not word.endswith(core):
                names.append(" ".join(current))
                current = []
    if current:
        names.append(" ".join(current))
    return names
