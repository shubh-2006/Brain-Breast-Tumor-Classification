# Backend Architecture

MorphoTriad uses FastAPI to serve the frontend and handle image classification requests. Inference runs locally using TensorFlow/Keras. The trained models are downloaded from Hugging Face and verified before use.

```mermaid
flowchart TD
    UI["Browser (HTML, CSS, JS)"] --> API["FastAPI / Uvicorn"]
    API -->|"/predict · /gradcam"| Check["Request validation"]
    Check --> Service["Inference service"]
    Service --> Prep["Image preprocessing"]
    Service --> Cache["Model cache"]
    Cache -->|Cache miss| Loader["Checkpoint verification and loading"]
    Loader --> Files[("Local Keras models")]
    Service --> Predict["Classification and calibration"]
    Service --> CAM["Grad-CAM"]
    API -->|"/api/research"| Research["Research metadata"]
```

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Server status |
| GET | `/models` | Available models |
| GET | `/demo-config` | Public demo settings |
| POST | `/predict` | Predicted class, calibrated scores and inference time |
| POST | `/gradcam` | Heatmap overlay (PNG) |
| GET | `/api/research` | Model evaluation results |

Interactive API documentation is available at `/docs`.

## Implementation

- Images are checked for valid format and size, resized to 128 × 128 RGB and normalized.
- Models are loaded on demand, checked against the deployment manifest and cached for subsequent requests. A lock serializes model execution within the process.
- The frontend requests predictions and Grad-CAM separately. Model comparison runs sequentially.
- The public demo accepts approved example images only, using SHA-256 checks to match the image bytes. Local mode permits other research images.
- The backend includes error handling and logging. API, preprocessing and model-related tests run through GitHub Actions.

No database is required because the application does not maintain user accounts or prediction histories. The research dashboard reads stored evaluation results; it does not retrain or execute the models.
