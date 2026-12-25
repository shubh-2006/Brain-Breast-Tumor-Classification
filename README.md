# MorphoLab

Brain MRI and breast ultrasound image classification using convolutional neural networks, with Grad-CAM visualizations and a web application for comparing model predictions.

The project investigates whether combining fixed harmonic filters with trainable convolutional layers can improve classification performance while keeping the model compact. Five architectures were trained and evaluated to study this trade-off.

## Models

- Baseline CNN
- Trigonometric CNN
- Harmonic Spatial CNN
- Matched Spatial CNN (learned-filter control)
- ResNet50 (transfer learning)

The Harmonic Spatial CNN combines fixed harmonic filters with trainable convolutional layers. The matched spatial model was included to study whether the harmonic filters offer a benefit at a similar model size.

## Dataset

The project uses the [Brain-Breast Tumor](https://www.kaggle.com/datasets/khaledhellmy/brain-breast-tumor) dataset published by khaledhellmy on Kaggle. It contains brain MRI and breast ultrasound images.

The five classes are:

- **Brain MRI:** No Tumor, Tumor
- **Breast ultrasound:** Benign, Malignant, Normal

After checking for duplicate or similar images and conflicting labels, 1,515 classification images were retained out of 1,981.

| Training | Validation | Test |
|---:|---:|---:|
| 974 | 246 | 295 |

The segmentation masks were kept separate from classification and used for evaluating Grad-CAM. Similarity-based filtering helps reduce data leakage but does not guarantee that the splits are patient-independent.

## Results

Each architecture was trained using three different seeds. The table shows the mean performance on the held-out test set and the parameter count of the deployed checkpoint.

| Model | Accuracy | Macro F1 | Parameters |
|---|---:|---:|---:|
| Baseline CNN | 71.41% | 65.46% | 3,305,285 |
| Trigonometric CNN | 67.57% | 56.19% | 1,973,157 |
| Harmonic Spatial CNN | 71.98% | 66.78% | 235,061 |
| Matched Spatial CNN | 68.14% | 60.87% | 236,261 |
| ResNet50 | 85.88% | 80.78% | 23,850,629 |

ResNet50 performed best overall. The main improvement in my experiments was that the Harmonic Spatial CNN achieved a 10.59 percentage-point higher mean macro F1 than the original trigonometric model while using about 88% fewer counted parameters.

The harmonic model also performed better on average than the matched spatial model. Its small improvement over the baseline CNN was inconclusive based on the paired bootstrap interval. The results show a trade-off between model size and classification performance, rather than one model being best at everything.

For the detailed evaluation, including confidence intervals, calibration, inference benchmarks and Grad-CAM localization results, see [research methodology](docs/research-methodology.md) or the research dashboard in the application.

## Application

The application allows users to:

- Select an example image or upload a JPEG or PNG research image in local mode.
- View the predicted class, calibrated scores and Grad-CAM overlay.
- Compare predictions from all five models on the same image.
- Explore the experimental results through the research dashboard.

The backend is built with FastAPI and TensorFlow/Keras. The frontend uses HTML, CSS and JavaScript.

See the [system architecture](docs/architecture/morpholab-system-architecture.png) and [backend documentation](docs/backend.md) for implementation details.

## Running locally

Python 3.12 and [uv](https://docs.astral.sh/uv/) are used for dependency management.

Clone the repository and install the dependencies:

```bash
git clone https://github.com/shubh-2006/Brain-Breast-Tumor-Classification.git
cd Brain-Breast-Tumor-Classification
uv sync --locked
```

The model weights are stored separately from the source code. Place the verified evaluated checkpoints in the following directory:

```text
Artifacts/
└── evaluated-v1/
    ├── baseline.keras
    ├── harmonic_spatial.keras
    ├── matched_spatial.keras
    ├── original_trig.keras
    └── resnet50.keras
```

The trained model checkpoints are hosted separately on [Hugging Face](https://huggingface.co/Shubh-2006/morphotriad-evaluated-v1).

The original `MORPHOTRIAD_*` environment variables, model repository name and Keras serialization namespace are retained for compatibility.

The model repository is currently private. Sign in to Hugging Face with an authorized account in the local environment before downloading the pinned release:

```powershell
uv run --locked python -m scripts.checkpoints download --repo-id Shubh-2006/morphotriad-evaluated-v1 --revision ed6d64c79e2adfdea2ecd00474e3994c228f037d
```

The download utility verifies the model files against the deployment manifest before installing them. A public clone does not include the checkpoints or example images.

To use the example selector and public demo mode, obtain the five original classification images from the dataset, subject to its access and redistribution terms:

| Dataset label | Original filename | Required filename |
|---|---|---|
| No Tumor | `no527.jpg` | `brain-no-tumor.jpg` |
| Tumor | `y719.jpg` | `brain-tumor.jpg` |
| Benign | `benign (407).png` | `breast-benign.png` |
| Malignant | `malignant (185).png` | `breast-malignant.png` |
| Normal | `normal (113).png` | `breast-normal.png` |

Place the files in `frontend/examples/` using the example filenames defined in `frontend/index.html` and `backend/main.py`. Keep their original image bytes; do not resize or re-encode them. The dataset images are not included in the repository.

Verify the model files and start the server:

```bash
uv run --locked python -m scripts.checkpoints verify
uv run --locked python run.py
```

Visit:

- [http://localhost:8000](http://localhost:8000) — Inference workspace
- [http://localhost:8000/research](http://localhost:8000/research) — Research dashboard
- [http://localhost:8000/docs](http://localhost:8000/docs) — API documentation

## Application modes

By default, the application runs in local research mode,
where users can upload their own research images.

For a public demonstration, inference can be restricted
to a fixed set of approved example images.

```powershell
$env:MORPHOTRIAD_PUBLIC_DEMO = "1"
uv run --locked python run.py
```

Public demo mode requires the five example images in `frontend/examples/`. The backend checks the SHA-256 hash of uploaded file content against the approved example hashes before inference. Other images are rejected.

To return to local research mode, stop the server and restart it with:

```powershell
$env:MORPHOTRIAD_PUBLIC_DEMO = "0"
uv run --locked python run.py
```

## Running with Docker

Docker provides a consistent runtime without requiring a
separate Python environment on the host.

Start Docker Desktop or a Docker Engine with Linux container support. Ensure the evaluated checkpoints are available in `Artifacts/evaluated-v1/` and the demo images in `frontend/examples/`. The files are mounted read-only rather than included in the image.

From the project root in PowerShell:

```powershell
docker build -t morpholab:local .

$root = (Get-Location).Path

docker run --rm --name morpholab `
  -p 127.0.0.1:8000:8000 `
  -e MORPHOTRIAD_PUBLIC_DEMO=0 `
  --mount "type=bind,source=$root\Artifacts\evaluated-v1,target=/app/Artifacts/evaluated-v1,readonly" `
  --mount "type=bind,source=$root\frontend\examples,target=/app/frontend/examples,readonly" `
  morpholab:local
```

Open [http://localhost:8000](http://localhost:8000).

To switch modes, recreate the container with `-e MORPHOTRIAD_PUBLIC_DEMO=1` for approved examples only. Local research mode (`0`) allows additional research image uploads.

To stop the container, run in another terminal:

```powershell
docker stop morpholab
```

## Testing

```bash
uv run --locked python -m pytest -q
```

The tests cover the backend API, preprocessing, model loading, prediction, Grad-CAM and checkpoint verification. GitHub Actions runs the tests as part of CI.

## Limitations

The models were evaluated on an internal test split, not on an external clinical dataset. Predictions can be wrong even when the model reports a high score. Grad-CAM helps visualize features related to a prediction but does not provide reliable tumor segmentation.

This project is intended for learning and research only, not clinical diagnosis.

The models assume input images belong to the supported imaging modalities. Unrelated images may receive high scores because the models do not perform out-of-distribution detection.

## License

The source code is available under the [MIT License](LICENSE). Dataset and model-weight redistribution are subject to their applicable terms.
