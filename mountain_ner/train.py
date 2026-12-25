"""Fine-tune BERT to tag mountain names.

Full run (GPU):   python -m mountain_ner.train --output model
Quick check:      python -m mountain_ner.train --smoke --output model

The defaults are those of the published model: 3 epochs, 4,155 steps of 64 sentences.
"""

import argparse

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from mountain_ner.config import BASE_MODEL, DATASET, DATASET_REVISION, LABELS
from mountain_ner.labels import compute_metrics, tokenize_and_align

SMOKE_SENTENCES = 8


def train(
    dataset: DatasetDict,
    base_model: str,
    output: str,
    epochs: float = 3,
    batch_size: int = 64,
    learning_rate: float = 5e-5,
    warmup_steps: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Train on dataset["train"], evaluate on dataset["test"], save to `output`."""
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model,
        num_labels=len(LABELS),
        ignore_mismatched_sizes=True,  # the base model has 9 labels
    )
    tokenized = dataset.map(
        tokenize_and_align,
        batched=True,
        remove_columns=dataset["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer},
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=output,
            eval_strategy="epoch",
            save_strategy="no",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=0.01,
            warmup_steps=warmup_steps,
            logging_steps=10,
            report_to="none",
            seed=seed,
        ),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(output)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BERT to tag mountain names")
    parser.add_argument("--output", default="model", help="folder for the trained model")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"{SMOKE_SENTENCES} sentences, 1 epoch: checks that the code runs, not the result",
    )
    args = parser.parse_args()

    dataset = load_dataset(DATASET, revision=DATASET_REVISION)
    if args.smoke:
        dataset = DatasetDict(
            {name: split.select(range(SMOKE_SENTENCES)) for name, split in dataset.items()}
        )
        args.epochs, args.warmup_steps = 1, 0
    metrics = train(
        dataset,
        args.base_model,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
    )
    if args.smoke:
        print("Smoke run: the metrics below mean nothing.")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
