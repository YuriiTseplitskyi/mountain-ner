"""Rebuild the dataset from NERetrieve and Few-NERD.

The published dataset is on Hugging Face, so this is needed only to change it.
Download the supervised NERetrieve files first:
https://github.com/katzurik/NERetrieve/blob/main/supervised_NER/sup_readme.md

python -m mountain_ner.build_dataset --neretrieve-dir <folder> --out data
"""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd
from datasets import load_dataset

FEW_NERD_MOUNTAIN = 24  # "location-mountain" in the fine-grained tags


def from_neretrieve(record: dict) -> dict | None:
    """Tag every word that belongs to an entity of a Mountain* type."""
    tokens = record["document_token_sequence"]
    tags = [0] * len(tokens)
    found = False
    for entity_type, entities in record["tagged_entities"].items():
        if "Mountain" not in entity_type:
            continue
        found = True
        for mentions in entities.values():
            for spans in mentions.values():
                for span in spans:
                    for position in span:
                        tags[position] = 1
    return {"tokens": tokens, "tags": tags} if found else None


def from_few_nerd(record: dict) -> dict | None:
    tags = [int(tag == FEW_NERD_MOUNTAIN) for tag in record["fine_ner_tags"]]
    return {"tokens": list(record["tokens"]), "tags": tags} if any(tags) else None


def drop_duplicates(rows: Iterable[dict | None]) -> list[dict]:
    """Remove empty results and repeated sentences, keep the first one."""
    unique = {}
    for row in rows:
        if row is not None:
            unique.setdefault(tuple(row["tokens"]), row)
    return list(unique.values())


def merge(neretrieve: list[dict], few_nerd: list[dict]) -> list[dict]:
    return pd.DataFrame(neretrieve + few_nerd).sample(frac=1, random_state=42).to_dict("records")


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the mountain NER dataset")
    parser.add_argument("--neretrieve-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    few_nerd = load_dataset("DFKI-SLT/few-nerd", "supervised")
    args.out.mkdir(parents=True, exist_ok=True)
    for split, parts in {"train": ["train", "validation"], "test": ["test"]}.items():
        path = args.neretrieve_dir / f"NERetrive_sup_{split}.jsonl"
        rows = merge(
            drop_duplicates(map(from_neretrieve, read_jsonl(path))),
            # 31 sentences repeat inside Few-NERD; the published dataset keeps them
            [r for part in parts for r in map(from_few_nerd, few_nerd[part]) if r],
        )
        (args.out / f"{split}.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )
        print(f"{split}: {len(rows)} sentences")


if __name__ == "__main__":
    main()
