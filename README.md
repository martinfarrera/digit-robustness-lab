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

## Project roadmap

1. Establish a reproducible clean baseline.
2. Add controlled translations and inspect image/data quality.
3. Measure model robustness across shift magnitudes and validate alternatives.
4. Package robustness metrics and visual explanations.
5. Deliver a Streamlit app that lets users explore a digit and compare clean versus shifted predictions.

## Scope and limitations

This is an educational benchmark, not an OCR product. The digits are tiny, standardized images and do not represent real-world handwriting diversity. Translation experiments will be descriptive and will not imply production performance.
