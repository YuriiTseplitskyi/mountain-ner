"""Find mountain names in text with the published model.

python -m mountain_ner.predict "Hoverla is the highest peak of the Ukrainian Carpathians."
"""

import argparse
import sys

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from mountain_ner.config import MODEL, MODEL_REVISION
from mountain_ner.labels import group_mountains

EXAMPLES = [
    "Mount Everest is the highest mountain in the world, but K2 is harder to climb.",
    "Hoverla, Pip Ivan and Petros are among the highest peaks of the Ukrainian Carpathians.",
    "The traverse from Eiger to Mönch to Jungfrau takes several days.",
    "The meeting about the budget starts at nine.",
    "My dog Kilimanjaro runs very fast.",
]


def load_model(name: str = MODEL):
    revision = MODEL_REVISION if name == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForTokenClassification.from_pretrained(name, revision=revision)
    return model.eval(), tokenizer


def predict_tags(texts: list[list[str]], model, tokenizer) -> list[list[int]]:
    """One tag per word, taken from its first word piece, as in training.

    `texts` is a batch of texts split into words. A text longer than the model
    input is split into several windows.
    """
    tags = [[0] * len(words) for words in texts]
    if not any(texts):
        return tags
    encoded = tokenizer(
        texts,
        is_split_into_words=True,
        truncation=True,
        max_length=model.config.max_position_embeddings,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    text_of_window = encoded.pop("overflow_to_sample_mapping").tolist()
    with torch.inference_mode():
        predicted = model(**encoded).logits.argmax(dim=-1).tolist()
    seen = set()
    for window, text in enumerate(text_of_window):
        for word, tag in zip(encoded.word_ids(window), predicted[window], strict=True):
            if word is not None and (text, word) not in seen:
                seen.add((text, word))
                tags[text][word] = tag
    return tags


def find_mountains(text: str, model, tokenizer) -> list[str]:
    words = text.split()
    return group_mountains(words, predict_tags([words], model, tokenizer)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Find mountain names in text")
    parser.add_argument("text", nargs="*", help="one or more texts; default: built-in examples")
    parser.add_argument("--model", default=MODEL, help="Hugging Face name or local folder")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # names such as Mönch on a Windows console

    model, tokenizer = load_model(args.model)
    for text in args.text or EXAMPLES:
        print(f"{text}\n  -> {find_mountains(text, model, tokenizer)}")


if __name__ == "__main__":
    main()
