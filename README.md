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

## Separate industrial image experiment (educational use only)

The additional benchmark uses [KolektorSDD](https://www.vicos.si/resources/kolektorsdd/), box-annotation release, containing 399 actual industrial images from 50 physical items. Binary defect labels are derived from annotations; annotation pixels are not model features. The image model uses overlapping square tiles and grouped three-fold evaluation to avoid mixing views of the same item. This is a separate binary task; the public synthetic three-class demo is unchanged.

For non-commercial educational use only. The dataset is CC BY-NC-SA 4.0; obtain permission from the authors before commercial use. Images and model weights are not redistributed. The code downloads the official archive only on request.

```bash
python kolektor_benchmark.py --download
```

[Benchmark workflow](https://github.com/itshamodi2005/computer-vision-quality-control/actions/workflows/kolektor-benchmark.yml). [Verified benchmark run, 2026-12-04](https://github.com/itshamodi2005/computer-vision-quality-control/actions/runs/47401495092): 399 images, 52 defective, 50 physical items, 72 features.

| Model | Mean average precision | Mean balanced accuracy |
| --- | ---: | ---: |
| Prior baseline | 0.1302 | 0.5000 |
| Logistic regression | 0.7489 | 0.8235 |
| Random forest | 0.8460 | 0.8809 |

Random forest detected 42 of 52 defective images across the three held-out folds, missing 10. This is a small controlled dataset, not validation for factory deployment. Archive SHA-256: `1896de39f026d1ad5c71812642f806177988c5d95b987e7cb118581f615923a4`. This custom split is not the authors' official fold assignment, and scores are not directly comparable to published results.

Citation: Tabernik, D., Šela, S., Skvarč, J., & Skočaj, D. (2019). Segmentation-Based Deep-Learning Approach for Surface-Defect Detection. *Journal of Intelligent Manufacturing*. [DOI](https://doi.org/10.1007/s10845-019-01476-x). Dataset: ViCoS Lab and Kolektor Group, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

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
