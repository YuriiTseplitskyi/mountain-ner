"""NER tests with a tiny model built on the spot: no download, no GPU."""

import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast

from mountain_ner.build_dataset import drop_duplicates, from_few_nerd, from_neretrieve, merge
from mountain_ner.labels import (
    IGNORED,
    align_labels,
    compute_metrics,
    group_mountains,
    tokenize_and_align,
)
from mountain_ner.predict import find_mountains, load_model, predict_tags
from mountain_ner.train import train

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "we", "saw", "ever", "##est", "mount", "k2", ".", ","]
MAX_LENGTH = 16


@pytest.fixture(scope="module")
def tokenizer():
    ids = {token: i for i, token in enumerate(VOCAB)}
    raw = Tokenizer(models.WordPiece(ids, unk_token="[UNK]"))
    raw.normalizer = normalizers.BertNormalizer(lowercase=True)
    raw.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    raw.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        model_max_length=MAX_LENGTH,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


@pytest.fixture(scope="module")
def tiny_base(tokenizer, tmp_path_factory):
    """An untrained BERT with 9 labels, like the real base model."""
    path = tmp_path_factory.mktemp("base")
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=MAX_LENGTH,
        num_labels=9,
    )
    BertForTokenClassification(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def trained(tiny_base, tmp_path_factory):
    rows = {
        "tokens": [["We", "saw", "Everest", "."], ["Mount", "Everest"], ["We", "saw", "K2"]] * 20,
        "tags": [[0, 0, 1, 0], [1, 1], [0, 0, 1]] * 20,
    }
    data = Dataset.from_dict(rows)
    output = str(tmp_path_factory.mktemp("model"))
    metrics = train(
        DatasetDict(train=data, test=data),
        tiny_base,
        output,
        epochs=10,
        batch_size=8,
        learning_rate=1e-2,
        warmup_steps=0,
    )
    return metrics, *load_model(output)


def test_only_the_first_piece_of_a_word_gets_the_label():
    # [CLS] we saw ever ##est . [SEP]
    assert align_labels([None, 0, 1, 2, 2, 3, None], [0, 0, 1, 0]) == [
        IGNORED, 0, 0, 1, IGNORED, 0, IGNORED
    ]  # fmt: skip


def test_tokenize_and_align_batch(tokenizer):
    batch = {"tokens": [["We", "saw", "Everest"], ["K2"]], "tags": [[0, 0, 1], [1]]}
    encoded = tokenize_and_align(batch, tokenizer)
    assert encoded["labels"] == [[IGNORED, 0, 0, 1, IGNORED, IGNORED], [IGNORED, 1, IGNORED]]


def test_labels_follow_truncation(tokenizer):
    batch = {"tokens": [["Everest"] * 50], "tags": [[1] * 50]}
    encoded = tokenize_and_align(batch, tokenizer)
    assert len(encoded["labels"][0]) == len(encoded["input_ids"][0]) == MAX_LENGTH


@pytest.mark.parametrize(
    ("text", "tags", "names"),
    [
        ("Mont Blanc is high", [1, 1, 0, 0], ["Mont Blanc"]),
        ("Eiger, Jungfrau", [1, 1], ["Eiger", "Jungfrau"]),
        ("climb (Ben Nevis) today", [0, 1, 1, 0], ["Ben Nevis"]),
        ("Everest's K2", [1, 1], ["Everest", "K2"]),
        ("on Mount Everest.", [0, 1, 1], ["Mount Everest"]),
        ("a - b", [0, 1, 0], []),
        ("", [], []),
    ],
)
def test_group_mountains(text, tags, names):
    assert group_mountains(text.split(), tags) == names


def test_metrics_skip_ignored_pieces():
    labels = np.array([[IGNORED, 1, 0, 1, 0]])
    predicted = np.array([[1, 1, 1, 0, 0]])  # 1 hit, 1 false alarm, 1 miss
    metrics = compute_metrics((np.eye(2)[predicted], labels))
    assert metrics == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_training_saves_a_model_that_finds_names(trained):
    metrics, model, tokenizer = trained
    assert metrics["eval_f1"] == 1.0
    assert model.config.num_labels == 2
    assert find_mountains("We saw Mount Everest.", model, tokenizer) == ["Mount Everest"]
    assert find_mountains("", model, tokenizer) == []


def test_words_after_the_model_limit_are_still_tagged(trained):
    _, model, tokenizer = trained
    words = ["We", "saw"] * 20 + ["Everest"]
    tags = predict_tags([words, ["K2"]], model, tokenizer)
    assert [len(row) for row in tags] == [41, 1]
    assert tags[0][-1] == 1
    assert tags[1] == [1]


def test_neretrieve_record():
    record = {
        "document_token_sequence": ["A", "ribu", "in", "Asia", "."],
        "tagged_entities": {
            "Mountain_of_Asia": {"Ribu": {"ribu": [[1]]}},
            "Continent": {"Asia": {"asia": [[3]]}},
        },
    }
    assert from_neretrieve(record)["tags"] == [0, 1, 0, 0, 0]
    record["tagged_entities"].pop("Mountain_of_Asia")
    assert from_neretrieve(record) is None


def test_few_nerd_and_merge():
    row = from_few_nerd({"tokens": ["K2", "rises"], "fine_ner_tags": [24, 0]})
    assert row == {"tokens": ["K2", "rises"], "tags": [1, 0]}
    assert from_few_nerd({"tokens": ["Paris"], "fine_ner_tags": [21]}) is None
    assert drop_duplicates([row, None, dict(row)]) == [row]
    other = {"tokens": ["Eiger"], "tags": [1]}
    assert sorted(merge([row], [other]), key=lambda r: len(r["tokens"])) == [other, row]
