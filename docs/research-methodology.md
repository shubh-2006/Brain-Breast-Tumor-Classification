# Research methodology

This project started from a CNN-based image classification exercise. The main experiment was to see whether adding fixed harmonic filters to a compact CNN could offer an improvement over the original trigonometric CNN and a similar-sized learned CNN.

## Dataset preparation

The [Brain-Breast Tumor dataset](https://www.kaggle.com/datasets/khaledhellmy/brain-breast-tumor) contains brain MRI and breast ultrasound images. There were 1,981 classification images and 1,264 masks in the source dataset.

The audit excluded 448 images related to the original test partition and 18 with conflicting labels. Exact duplicates, perceptual hashes, difference hashes and foreground similarity were used to identify related images. The implemented screen found no remaining cross-partition candidates, but this is not proof of patient-level separation.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| No Tumor | 197 | 54 | 100 |
| Tumor | 262 | 63 | 100 |
| Benign | 306 | 77 | 35 |
| Malignant | 140 | 34 | 30 |
| Normal | 69 | 18 | 30 |
| Total | 974 | 246 | 295 |

Images were resized to 128 × 128, converted to RGB and normalized to [0, 1]. Masks were not used as classifier inputs.

## Model development

The five final models were:

- Baseline CNN: ordinary convolution and pooling layers followed by a dense classifier.
- Original Trigonometric CNN: a fixed sine/cosine convolution stem followed by learned convolution and dense layers.
- Harmonic Spatial CNN: parallel learned and fixed harmonic stems, followed by a compact spatial feature extractor.
- Matched Spatial CNN: the same compact architecture, but with a learned second stem instead of the fixed harmonic bank.
- ResNet50: a pretrained ImageNet backbone with a separate classification head.

The initial compact model used global average pooling. During development, batch-normalization momentum was adjusted to 0.90, and the classifier was changed to use a smaller spatial feature grid instead. The final evaluated architectures are the spatial variants, not the earlier global-average-pooling versions.

### Harmonic Spatial CNN architecture

The two stems process the same RGB input in parallel. The learned stem uses sixteen 5 × 5 trainable filters. The fixed stem uses a bank of sixteen 5 × 5 filters, formed from two frequencies (0.15 and 0.30), four orientations (0°, 45°, 90° and 135°), and sine/cosine pairs. The fixed kernels are mean-centered and normalized.

| Stage | Output shape (without batch dimension) |
|---|---|
| Input | 128 × 128 × 3 |
| Learned conv stem | 128 × 128 × 16 |
| Fixed harmonic stem | 128 × 128 × 16 |
| Concatenate, batch norm, ReLU | 128 × 128 × 32 |
| Conv 32, batch norm, ReLU, max pool | 64 × 64 × 32 |
| Conv 64, batch norm, ReLU, max pool | 32 × 32 × 64 |
| Conv 128, batch norm, ReLU, max pool | 16 × 16 × 128 |
| Average pooling (4 × 4, stride 4) | 4 × 4 × 128 |
| Flatten | 2,048 |
| Dense 64, ReLU, dropout (0.3) | 64 |
| Dense 5, softmax | 5 |

The three main convolutional layers use 3 × 3 kernels and same padding, with 2 × 2 max pooling. The fixed filter bank contains 1,200 values that are not counted in the Keras model's 235,061 parameters. The matched spatial model uses the same topology but replaces the fixed bank with a second trainable convolution (236,261 counted parameters).

The spatial pooling step retains a coarse 4 × 4 grid instead of reducing the entire feature map to a single value per channel. This was intended to preserve some spatial information for classification.

## Training and evaluation

The final five architectures were trained with seeds 42, 123 and 2026, giving 15 final evaluation runs. Seed 42 was also used during development, so the seed-42 exploratory variants are not part of a separate independent evaluation.

Training used Adam, sparse categorical cross-entropy, a learning rate of 0.001, batch size 32 and a maximum of 30 epochs. Rotation and translation augmentation were used during training. The best checkpoint in each run was selected by minimum validation loss, and the deployed checkpoint for each architecture was selected using validation macro F1.

Macro F1 was the primary test metric because the class distribution is imbalanced. Results were also reported using accuracy, balanced accuracy, class-level metrics and similarity-group weighting.

Across the three seeds, the harmonic spatial model achieved 66.78% mean macro F1. The original trigonometric model achieved 56.19%, the matched spatial model 60.87%, and the baseline 65.46%. ResNet50 achieved 80.78%.

The paired bootstrap difference between Harmonic Spatial and Matched Spatial was +5.91 percentage points (95% interval +1.96 to +9.86). The comparison with Baseline was +1.32 points (−4.04 to +6.63), so superiority over the baseline is not established. These intervals depend on the evaluated checkpoints and are not adjusted for multiple comparisons.

## Calibration, speed and explainability

Validation predictions were used to fit a temperature for each checkpoint. Negative log likelihood decreased across all five architectures in the recorded results, although calibration did not improve every metric.

CPU inference was measured separately in the Kaggle environment (AMD EPYC 7B12, four logical CPUs). The harmonic spatial model had a smaller checkpoint than the original trigonometric model but was not faster in that benchmark. Local application latency is a different measurement.

Grad-CAM was evaluated against reference masks on 164 held-out images, with 820 model-image evaluations. The reported overlap was limited and some heatmaps highlighted regions outside the masks. The evaluation uses the reference class as the attribution target, whereas the application displays the predicted-class overlay. Grad-CAM should not be considered a reliable segmentation method.

## Reproducibility and limitations

The [research summary](../backend/research-summary.json) and [deployment manifest](../backend/models/deployment-manifest.json) contain the exact aggregate results, selected checkpoint details and split fingerprint. The original Kaggle notebooks, split manifest and detailed evaluation outputs are separate research artifacts; they are needed to rerun the entire experiment.

There is no external clinical validation. The dataset combines two modalities, the similarity groups are not verified patients, and undetected related images may remain. Model confidence and agreement do not establish correctness.
