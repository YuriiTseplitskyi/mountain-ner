# Mountain NER and satellite image matching

Two take-home projects from 2024: a BERT model that finds mountain names in text, and a tool that
matches Sentinel-2 images of the same place taken on different dates.

![SIFT matches between a snowy December image and a March image of the same place](docs/matches_random_sift.jpg)

SIFT matches between a snowy December image and a March image of the same place (pair `Random`).

## Result

### Mountain names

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

### Satellite images

| Pair | Dates | Algorithm | Matches | Inliers | Inlier ratio | Corner error, px | Aligned |
|---|---|---|---|---|---|---|---|
| Lviv | Aug / Nov 2024 | sift | 296 | 284 | 0.959 | 0.3 | yes |
| Lviv | Aug / Nov 2024 | orb | 311 | 305 | 0.981 | 1.7 | yes |
| Random | Dec 2022 / Mar 2023 | sift | 60 | 30 | 0.5 | 0.8 | yes |
| Random | Dec 2022 / Mar 2023 | orb | 36 | 14 | 0.389 | 354.3 | no |
| Ternopil | Jan / May 2024 | sift | 73 | 46 | 0.63 | 2.1 | yes |
| Ternopil | Jan / May 2024 | orb | 42 | 23 | 0.548 | 1592.0 | no |
| Vyhoda | 15 / 20 Feb 2023 | sift | 501 | 472 | 0.942 | 0.2 | yes |
| Vyhoda | 15 / 20 Feb 2023 | orb | 240 | 229 | 0.954 | 1.4 | yes |
| Vyshkiv | Aug / Oct 2024 | sift | 399 | 377 | 0.945 | 0.6 | yes |
| Vyshkiv | Aug / Oct 2024 | orb | 241 | 229 | 0.95 | 3.4 | yes |

**SIFT aligns all 5 pairs, ORB fails on 2:** `Random` and `Ternopil`, where one image is under snow and
the other is not. Matches are the ones that passed the ratio test, inliers agree with the homography.
The corner error is the check that does not depend on the matcher: both images of a pair show the same
map window, so the right answer is a plain resize, and the error is the mean distance between the
image corners placed by the two transforms. Aligned means under 5 px. ORB on `Ternopil` has 55 %
inliers and is still wrong, so the inlier ratio alone is not enough.

The table is `results/matching.csv`, written by `satellite_matching.benchmark`.

## How it works

**Mountain names.** [bert-base-NER](https://huggingface.co/dslim/bert-base-NER) fine-tuned as a word
tagger with two labels. Only the first word piece of a word carries the label, in training and in
prediction. Neighbouring mountain words are then joined: "Pip" + "Ivan" gives "Pip Ivan".

**Satellite images.** Contrast equalisation (CLAHE) and a light blur, up to 5,000 SIFT or ORB
keypoints per image, brute-force matching with a 0.75 ratio test, then a RANSAC homography with a
5 px threshold.

## Structure

```
mountain_ner/
  predict.py          finds names in text with the published model
  evaluate.py         scores the published model on the test split
  train.py            fine-tuning, with a --smoke mode
  labels.py           labels for word pieces, metrics, joining words into names
  build_dataset.py    builds the dataset from NERetrieve and Few-NERD
satellite_matching/
  __main__.py         matches two images and draws the result
  benchmark.py        SIFT and ORB on every bundled pair
  matcher.py          keypoints, ratio test, RANSAC, corner error
  data/               5 image pairs
results/              the numbers of the tables above
tests/                offline tests, with a tiny BERT built on the spot
```

## Run

Python 3.12.

```bash
git clone https://github.com/YuriiTseplitskyi/mountain-ner-and-satellite-matching.git
cd mountain-ner-and-satellite-matching
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # CPU build on Linux: add --extra-index-url https://download.pytorch.org/whl/cpu
```

Match two images (a few seconds, no download):

```bash
python -m satellite_matching --image1 satellite_matching/data/Random/2022-12-19-00_00_2022-12-19-23_59_Sentinel-2_L1C_True_color.jpg --image2 satellite_matching/data/Random/2023-03-02-00_00_2023-03-02-23_59_Sentinel-2_L1C_True_color.jpg --algo sift --out matches.png
python -m satellite_matching.benchmark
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

- **Mountain names:** [mountain-ner-dataset](https://huggingface.co/datasets/Gepe55o/mountain-ner-dataset),
  88,619 + 22,110 sentences from [NERetrieve](https://arxiv.org/abs/2310.14282) and
  [Few-NERD](https://arxiv.org/abs/2105.07464). It is downloaded, not stored here. The dataset page
  states no licence; the source datasets have their own terms.
- **Satellite images:** 10 true-colour Sentinel-2 images (levels L1C and L2A) exported from the
  [Copernicus Browser](https://browser.dataspace.copernicus.eu/). Contains modified Copernicus
  Sentinel data 2022, 2023, 2024. Use is free under the
  [Sentinel data legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).

## Limits

- The full training was run once in 2024 and was not repeated with the current `train.py`; only the
  smoke mode was. The full test split was not scored again either, only the 1,000 sentences above.
- Almost every sentence of the dataset has a mountain name (all but 107 of the 22,110 test sentences),
  so precision on ordinary text is not known and is likely lower.
- 116 test sentences also occur in the training split.
- In `build_dataset.py` the Few-NERD part and the final merge were checked against the published data.
  The NERetrieve part was only tested on a small example, because its source files are large.
- Five image pairs are too few to rank SIFT and ORB in general. The number of keypoints was raised from
  500 to 5,000 after looking at these pairs: with 500, SIFT also fails on `Random`.
- On Python 3.12.0 some commands end with a `ResourceTracker` traceback from the `multiprocess` package. It comes
  after the work is done and does not change the result.

## License

MIT for the code, see `LICENSE`. The data keeps its own terms.
