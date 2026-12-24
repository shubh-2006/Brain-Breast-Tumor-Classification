---
library_name: keras
pipeline_tag: image-classification
tags:
  - medical-imaging
  - brain-mri
  - breast-ultrasound
  - grad-cam
  - research
---

# MorphoTriad — evaluated-v1

This repository contains the five evaluated Keras models from the MorphoTriad brain and breast tumor image classification project.

The aim was to compare a conventional CNN, an existing trigonometric CNN, a smaller harmonic-filter CNN, a parameter-matched spatial CNN and ResNet50.

## Available models

| Checkpoint | Selected seed | Parameters | Test macro F1 |
|---|---:|---:|---:|
| `baseline.keras` | 42 | 3,305,285 | 66.67% |
| `original_trig.keras` | 123 | 1,973,157 | 62.17% |
| `harmonic_spatial.keras` | 2026 | 235,061 | 71.34% |
| `matched_spatial.keras` | 42 | 236,261 | 61.25% |
| `resnet50.keras` | 2026 | 23,850,629 | 79.84% |

These are the results of the individual deployed checkpoints. Each checkpoint was selected using validation macro F1. The three-seed averages are reported separately in `research-summary.json`.

## Dataset and input

The models were trained on the [Brain-Breast Tumor dataset](https://www.kaggle.com/datasets/khaledhellmy/brain-breast-tumor). After checking for duplicates, related images and conflicting labels, the classification dataset contained 974 training, 246 validation and 295 test images.

An input image is resized to 128 × 128, converted to RGB and scaled to [0, 1] as float32. The output classes, in order, are:

- No Tumor (brain MRI)
- Tumor (brain MRI)
- Benign (breast ultrasound)
- Malignant (breast ultrasound)
- Normal (breast ultrasound)

## Using the models

The models are intended to be used with the [MorphoTriad source code](https://github.com/shubh-2006/Brain-Breast-Tumor-Classification), which contains the custom Keras layers, preprocessing, model loading and Grad-CAM implementation.

The deployment manifest lists the filenames, SHA-256 hashes, input shape and calibration temperatures. Use the full repository commit SHA when downloading the weights and verify the files using the project's checkpoint utility.

No dataset images, masks or per-image predictions are included here.

## Limitations

- Evaluation was performed on an internal test split. It does not establish clinical validity or performance on an external dataset.
- Similarity groups are not confirmed patient identities.
- The model can make incorrect predictions even with high calibrated scores.
- Grad-CAM is intended to explore a model's predictions, not to segment a tumor.
- Unsupported or unrelated images can receive high
  classification scores.
- Public demo mode restricts inference to approved examples.
  This is an input restriction, not an out-of-distribution
  detection method.

**These models are for learning and research only. Do not use them for medical diagnosis.**

The source code has an MIT license. Dataset and checkpoint redistribution are subject to their applicable terms. Confirm the relevant permissions before redistribution.
