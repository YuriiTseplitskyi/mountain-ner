# Mountain NER

A BERT model that finds mountain names in text: fine-tuning, evaluation and a command to try it.
A take-home project from 2024.

The satellite image matching that used to be here is now in
[satellite-matching](https://github.com/YuriiTseplitskyi/satellite-matching).

```
Hoverla, Pip Ivan and Petros are among the highest peaks of the Ukrainian Carpathians.
  -> ['Hoverla', 'Pip Ivan', 'Petros']
```

## Result

| Epoch | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| 1 | 0.8157 | 0.9246 | 0.8667 | 0.9881 |
| 2 | 0.8730 | 0.9210 | 0.8964 | 0.9911 |
| 3 | 0.8899 | 0.9202 | **0.9048** | 0.9919 |

Trained on 88,619 sentences, measured on 22,110. **The test split was also the validation split after
every epoch**, so there is no untouched test set. The scores count single words: "Mont Blanc" is two
hits or misses, not one name. The table is the 2024 training log
(`results/ner_epochs.csv`), and `trainer_state.json` next to the
[published model](https://huggingface.co/Gepe55o/mountain-ner-bert-base) holds the same numbers.

A check of the published model on the first 1,000 test sentences (3,242 mountain words) with
`mountain_ner.evaluate` gives precision 0.8901, recall 0.9241, F1 0.9068.

## How it works

[bert-base-NER](https://huggingface.co/dslim/bert-base-NER) fine-tuned as a word
tagger with two labels. Only the first word piece of a word carries the label, in training and in
prediction. Neighbouring mountain words are then joined: "Pip" + "Ivan" gives "Pip Ivan".

## Structure

```
mountain_ner/
  predict.py          finds names in text with the published model
  evaluate.py         scores the published model on the test split
  train.py            fine-tuning, with a --smoke mode
  labels.py           labels for word pieces, metrics, joining words into names
  build_dataset.py    builds the dataset from NERetrieve and Few-NERD
results/              the numbers of the table above
tests/                offline tests, with a tiny BERT built on the spot
```

## Run

Python 3.12.

```bash
git clone https://github.com/YuriiTseplitskyi/mountain-ner.git
cd mountain-ner
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # CPU build on Linux: add --extra-index-url https://download.pytorch.org/whl/cpu
```

Find mountain names (downloads the model on the first run, about 430 MB; runs on a CPU):

```bash
python -m mountain_ner.predict
python -m mountain_ner.predict "Your own text about Ben Nevis"
```

Output of the first command:

```
Mount Everest is the highest mountain in the world, but K2 is harder to climb.
  -> ['Mount Everest', 'K2']
Hoverla, Pip Ivan and Petros are among the highest peaks of the Ukrainian Carpathians.
  -> ['Hoverla', 'Pip Ivan', 'Petros']
The traverse from Eiger to Mönch to Jungfrau takes several days.
  -> ['Eiger', 'Mönch', 'Jungfrau']
The meeting about the budget starts at nine.
  -> []
My dog Kilimanjaro runs very fast.
  -> ['Kilimanjaro']
```

The last answer is wrong: the model reacts to the name, not to its meaning.

Score the model and train it:

```bash
python -m mountain_ner.evaluate --limit 1000       # about 2 minutes on a laptop CPU
python -m mountain_ner.train --smoke --output model # 8 sentences, checks that training runs
python -m mountain_ner.train --output model         # full run: 3 epochs, batch 64, needs a GPU
```

## Test

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

## Data

[mountain-ner-dataset](https://huggingface.co/datasets/Gepe55o/mountain-ner-dataset),
88,619 + 22,110 sentences from [NERetrieve](https://arxiv.org/abs/2310.14282) and
[Few-NERD](https://arxiv.org/abs/2105.07464). It is downloaded, not stored here. The dataset page
states no licence; the source datasets have their own terms.

## Limits

- The full training was run once in 2024 and was not repeated with the current `train.py`; only the
  smoke mode was. The full test split was not scored again either, only the 1,000 sentences above.
- Almost every sentence of the dataset has a mountain name (all but 107 of the 22,110 test sentences),
  so precision on ordinary text is not known and is likely lower.
- 116 test sentences also occur in the training split.
- In `build_dataset.py` the Few-NERD part and the final merge were checked against the published data.
  The NERetrieve part was only tested on a small example, because its source files are large.
- On Python 3.12.0 some commands end with a `ResourceTracker` traceback from the `multiprocess` package. It comes
  after the work is done and does not change the result.

## License

MIT for the code, see `LICENSE`. The data keeps its own terms.
