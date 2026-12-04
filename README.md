# Surface Inspection Lab

**[Live demo](https://mohamad-quality-control.streamlit.app/)** (free host may need to wake up).

[![Tests](https://github.com/itshamodi2005/computer-vision-quality-control/actions/workflows/tests.yml/badge.svg)](https://github.com/itshamodi2005/computer-vision-quality-control/actions/workflows/tests.yml)

An AI-assisted learning project exploring computer vision for industrial quality control. The model classifies synthetic grayscale surfaces into normal, scratch and pit categories. It is not a validated manufacturing system.

## Demo features

- Generate reproducible synthetic surface images with randomized lighting, noise and defect geometry.
- Inspect image-level class scores from a random forest.
- Visualize candidate dark regions using a fixed image-processing threshold.
- Download synthetic test images or upload non-sensitive PNG/JPEG files.
- Compare macro F1 against a dummy baseline and view a confusion matrix.

## Method

The dataset contains 480 training images and 150 held-out images generated using different random seeds. Features include residual intensity percentiles, gradient statistics and connected-component geometry. A random forest predicts image-level labels. No neural network or learned object detection model is used. The residual mask is a heuristic, not learned segmentation.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover reproducibility, independent seeds, finite features, class scores, held-out evaluation and interface startup.

## Limitations

Training and test images share the same synthetic simulator. Results do not measure real factory accuracy. Uploaded images may be outside the training domain. Scores are not calibrated and must never be used for operational quality or safety decisions. A next step is to evaluate on a suitably licensed real inspection dataset with part-level train/test separation.
