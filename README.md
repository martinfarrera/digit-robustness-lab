# Digit Robustness Lab

Can a digit classifier remain reliable when handwritten images are shifted? This intermediate data science project establishes a clean-image baseline before measuring robustness to controlled image translations.

## Day 1: clean baseline

The project uses scikit-learn's built-in digits dataset: 1,797 grayscale images, 10 classes, and 64 pixel-intensity features. A stratified, fixed-seed split creates 1,347 training samples and 450 test samples. Logistic regression is compared with a most-frequent baseline using macro F1.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py
python -m unittest discover -s tests
```

Current clean test result: logistic regression macro F1 is approximately **0.959**, compared with **0.019** for the majority baseline. The result is deterministic under the fixed split and seed.

## Day 2: controlled translations and data quality

`shifts.py` translates every image by whole pixels (1 and 2 pixels, right/left/down/up), filling vacated pixels with background zeros. It also audits the dataset and the transformations:

```bash
python shifts.py                          # JSON quality report + reports/shift_examples.png
python shifts.py --figure path/to/out.png # custom figure location
```

All six checks pass: consistent 8x8 shape, all 10 labels present (174–183 samples each), pixel range 0–16, no missing values, deterministic shifts, and shape-preserving shifts.

The report also measures the share of total ink pushed off the canvas by each shift. Horizontal shifts lose little (0.01% for `left_1`, 6.5% for `right_2`), while vertical shifts lose much more (about 12% at one pixel and 25–26% at two pixels), because the digits fill the image height. Vertical translations are therefore expected to hurt accuracy more, a hypothesis to test on day 3.

![Clean versus shifted digits](reports/shift_examples.png)

## Day 3: robustness evaluation and error analysis

`day3.py` fits the logistic-regression model on the clean training split only, then evaluates the untouched test labels against clean and translated test images:

```bash
python day3.py
python -m unittest discover -s tests
```

The clean test F1 remains **0.959**. Translation causes a large drop:

| Shift | Macro F1 |
| --- | ---: |
| `right_1` | 0.390 |
| `left_1` | 0.417 |
| `down_1` | 0.357 |
| `up_1` | 0.281 |
| `right_2` | 0.142 |
| `left_2` | 0.105 |
| `down_2` | 0.044 |
| `up_2` | 0.027 |

The mean F1 is **0.264** for horizontal shifts and **0.177** for vertical shifts, supporting the day-2 ink-loss hypothesis. The worst case is `up_2` (F1 **0.027**). Its largest off-diagonal errors are 6→4 (45 cases), 9→7 (45), 0→4 (43), 3→7 (42), and 2→4 (37). These errors are descriptive of this small 8×8 benchmark, not a claim about real handwriting.

As an interpretable alternative, 3-nearest-neighbor achieves **0.988 ± 0.004 macro F1** over 5 stratified folds on clean training data. This is a clean-data comparison only; robustness of the alternative model is intentionally reserved for a later packaging step.

## Project roadmap

1. Establish a reproducible clean baseline.
2. Add controlled translations and inspect image/data quality.
3. Measure model robustness across shift magnitudes and validate alternatives.
4. Package robustness metrics and visual explanations.
5. Deliver a Streamlit app that lets users explore a digit and compare clean versus shifted predictions.

## Scope and limitations

This is an educational benchmark, not an OCR product. The digits are tiny, standardized images and do not represent real-world handwriting diversity. Translation experiments will be descriptive and will not imply production performance.
