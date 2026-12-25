"""Names and pinned revisions of the published model and dataset."""

BASE_MODEL = "dslim/bert-base-NER"
MODEL = "Gepe55o/mountain-ner-bert-base"
MODEL_REVISION = "6460f98cf229c16a8c992d61f7ea9abb25d3c4ad"
DATASET = "Gepe55o/mountain-ner-dataset"
DATASET_REVISION = "c11aeccb05249990a8de814e95f069d098f0e6c3"

# Tag 0 is any other word, tag 1 is a word of a mountain name. The data has no
# begin/inside distinction, so every mountain word is its own B-LOC entity.
LABELS = ["O", "B-LOC"]
