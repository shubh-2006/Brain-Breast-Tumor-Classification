"use strict";

const byId = (id) => document.getElementById(id);

const ui = {
    form: byId("analysis-form"),
    input: byId("image-input"),
    dropZone: byId("drop-zone"),
    fileInfo: byId("file-info"),
    fileName: byId("file-name"),
    remove: byId("clear-image"),

    model: byId("model-select"),
    modelDescription: byId("model-description"),
    analyze: byId("analyze-button"),

    apiStatus: byId("api-status"),
    apiText: byId("api-status-text"),
    status: byId("analysis-status"),
    error: byId("error-message"),

    original: byId("original-image"),
    originalPlaceholder: byId("original-placeholder"),
    gradcam: byId("gradcam-image"),
    gradcamPlaceholder: byId("gradcam-placeholder"),
    dimensions: byId("image-dimensions"),

    resultModel: byId("result-model"),
    prediction: byId("prediction-label"),
    confidence: byId("confidence-value"),
    latency: byId("latency-value"),
    probabilities: byId("probability-list")
};

const MAX_FILE_SIZE = 10 * 1024 * 1024;

const modelDescriptions = {
    baseline: "Standard convolutional network with pooling layers.",

    resnet50: "Deep residual network with shortcut connections.",

    trig: "Fixed sine and cosine filters combined with trainable convolution."
};

let selectedFile = null;
let imageUrl = null;
let heatmapUrl = null;

let previewReady = false;
let apiOnline = false;
let registryLoaded = false;
let checkingApi = false;
let busy = false;


function updateControls() {
    ui.analyze.disabled = busy || !previewReady || !apiOnline;

    ui.analyze.textContent = busy
        ? "Running inference..."
        : "Run inference";

    ui.input.disabled = busy;
    ui.model.disabled = busy;
    ui.remove.disabled = busy;
}


function setStatus(message = "") {
    ui.status.textContent = message;
    ui.status.hidden = !message;
}


function showError(message = "") {
    ui.error.textContent = message;
    ui.error.hidden = !message;
}


function setApiStatus(online) {
    apiOnline = online;

    ui.apiStatus.dataset.state = online
        ? "online"
        : "offline";

    ui.apiText.textContent = online
        ? "API online"
        : "API unavailable";

    updateControls();
}


function updateModelDescription() {
    ui.modelDescription.textContent =
        modelDescriptions[ui.model.value] || "";
}


async function request(url, options = {}) {
    const response = await fetch(url, options);

    if (!response.ok) {
        let message = `Request failed (${response.status}).`;

        try {
            const error = await response.json();

            if (typeof error.detail === "string") {
                message = error.detail;
            } else if (Array.isArray(error.detail)) {
                message = error.detail
                    .map((item) => item.msg)
                    .filter(Boolean)
                    .join("; ") || message;
            }
        } catch {
            // Some server failures do not contain a JSON body.
        }

        throw new Error(message);
    }

    return response;
}


async function loadModelRegistry() {
    const response = await request("/models", {
        cache: "no-store",
        signal: AbortSignal.timeout(10000)
    });

    const data = await response.json();
    const previousSelection = ui.model.value;

    const options = data.models.map(
        (model) => new Option(model.name, model.id)
    );

    ui.model.replaceChildren(...options);

    const available = data.models.some(
        (model) => model.id === previousSelection
    );

    ui.model.value = available
        ? previousSelection
        : data.default_model;

    registryLoaded = true;

    updateModelDescription();
}


async function checkApi() {
    if (checkingApi || busy) {
        return;
    }

    checkingApi = true;

    try {
        const response = await request("/health", {
            cache: "no-store",
            signal: AbortSignal.timeout(5000)
        });

        const data = await response.json();

        if (data.status !== "ok") {
            throw new Error("Unexpected health response.");
        }

        if (!registryLoaded) {
            await loadModelRegistry();
        }

        setApiStatus(true);

    } catch {
        setApiStatus(false);

    } finally {
        checkingApi = false;
    }
}


function clearHeatmap() {
    if (heatmapUrl) {
        URL.revokeObjectURL(heatmapUrl);
        heatmapUrl = null;
    }

    ui.gradcam.removeAttribute("src");
    ui.gradcam.hidden = true;

    ui.gradcamPlaceholder.textContent = "Awaiting inference";
    ui.gradcamPlaceholder.hidden = false;
}


function resetResults() {
    clearHeatmap();

    ui.resultModel.textContent = "";
    ui.prediction.textContent = "—";
    ui.confidence.textContent = "—";
    ui.latency.textContent = "—";

    const placeholder = document.createElement("p");

    placeholder.className = "empty-state";
    placeholder.textContent = "No class scores yet.";

    ui.probabilities.replaceChildren(placeholder);
}


function clearSelection() {
    if (imageUrl) {
        URL.revokeObjectURL(imageUrl);
        imageUrl = null;
    }

    selectedFile = null;
    previewReady = false;

    ui.input.value = "";

    ui.original.removeAttribute("src");
    ui.original.hidden = true;

    ui.originalPlaceholder.hidden = false;

    ui.fileInfo.hidden = true;
    ui.fileName.textContent = "";
    ui.dimensions.textContent = "";

    resetResults();
    setStatus();
    showError();
    updateControls();
}


function validateFile(file) {
    const supportedTypes = ["image/jpeg", "image/png"];

    const validType = file.type
        ? supportedTypes.includes(file.type)
        : /\.(jpe?g|png)$/i.test(file.name);

    if (!validType) {
        return "Select a JPEG or PNG image.";
    }

    if (file.size === 0) {
        return "The selected file is empty.";
    }

    if (file.size > MAX_FILE_SIZE) {
        return "The image exceeds the 10 MB upload limit.";
    }

    if (/_mask(?:_\d+)?\.(png|jpe?g)$/i.test(file.name)) {
        return "Select the original image, not its segmentation mask.";
    }

    return null;
}


async function selectImage(file) {
    if (!file || busy) {
        return;
    }

    clearSelection();

    const validationError = validateFile(file);

    if (validationError) {
        showError(validationError);
        return;
    }

    selectedFile = file;

    const url = URL.createObjectURL(file);

    imageUrl = url;
    ui.original.src = url;

    try {
        await ui.original.decode();

        if (imageUrl !== url) {
            return;
        }

        ui.original.hidden = false;
        ui.originalPlaceholder.hidden = true;

        ui.fileName.textContent = file.name;
        ui.fileInfo.hidden = false;

        ui.dimensions.textContent =
            `${ui.original.naturalWidth} × ${ui.original.naturalHeight} px`;

        previewReady = true;

    } catch {
        if (imageUrl === url) {
            clearSelection();
            showError("Unable to preview this image.");
        }
    }

    updateControls();
}


async function uploadImage(endpoint) {
    const formData = new FormData();

    formData.append("file", selectedFile);
    formData.append("model_id", ui.model.value);

    return request(endpoint, {
        method: "POST",
        body: formData,
        signal: AbortSignal.timeout(120000)
    });
}


function formatProbability(value) {
    const percentage = value * 100;

    if (percentage > 0 && percentage < 0.01) {
        return "<0.01%";
    }

    return `${percentage.toFixed(2)}%`;
}


function renderProbabilities(probabilities, predictedClass) {
    const rows = document.createDocumentFragment();

    for (const [label, probability] of Object.entries(probabilities)) {
        const row = document.createElement("div");

        row.className = "probability-row";

        if (label === predictedClass) {
            row.classList.add("is-selected");
        }

        const name = document.createElement("span");

        name.className = "probability-label";
        name.textContent = label;

        const track = document.createElement("div");

        track.className = "probability-track";
        track.setAttribute("aria-hidden", "true");

        const fill = document.createElement("div");

        fill.className = "probability-fill";
        fill.style.width =
            `${Math.max(0, Math.min(100, probability * 100))}%`;

        track.appendChild(fill);

        const value = document.createElement("span");

        value.className = "probability-value";
        value.textContent = formatProbability(probability);

        row.append(name, track, value);
        rows.appendChild(row);
    }

    ui.probabilities.replaceChildren(rows);
}


function renderPrediction(result) {
    ui.resultModel.textContent = result.model_name;
    ui.prediction.textContent = result.prediction;
    ui.confidence.textContent = result.confidence;
    ui.latency.textContent =
        `${Number(result.inference_ms).toFixed(1)} ms`;

    renderProbabilities(
        result.all_probs,
        result.prediction
    );
}


async function renderGradcam(response) {
    const blob = await response.blob();

    if (blob.type !== "image/png") {
        throw new Error("Unexpected Grad-CAM response format.");
    }

    clearHeatmap();

    heatmapUrl = URL.createObjectURL(blob);

    ui.gradcam.src = heatmapUrl;

    await ui.gradcam.decode();

    ui.gradcam.hidden = false;
    ui.gradcamPlaceholder.hidden = true;
}


async function runInference(event) {
    event.preventDefault();

    if (busy || !previewReady || !apiOnline) {
        return;
    }

    busy = true;

    resetResults();
    showError();
    updateControls();

    try {
        setStatus("Loading model and running inference...");

        const response = await uploadImage("/predict");
        const result = await response.json();

        renderPrediction(result);

        setStatus("Generating Grad-CAM overlay...");

        try {
            const gradcamResponse = await uploadImage("/gradcam");

            await renderGradcam(gradcamResponse);

            setStatus("Analysis complete.");

        } catch (error) {
            clearHeatmap();

            ui.gradcamPlaceholder.textContent = "Overlay unavailable";

            showError(
                `Prediction completed, but Grad-CAM failed: ${error.message}`
            );

            setStatus();
        }

    } catch (error) {
        showError(error.message);
        setStatus();

    } finally {
        busy = false;

        updateControls();
        checkApi();
    }
}


// Dropped files may not populate the native file input,
// so validation uses selectedFile instead.
ui.form.noValidate = true;

ui.input.addEventListener("change", (event) => {
    selectImage(event.target.files[0]);
});

ui.remove.addEventListener("click", clearSelection);

ui.dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();

    if (!busy) {
        ui.dropZone.classList.add("dragover");
    }
});

ui.dropZone.addEventListener("dragleave", (event) => {
    if (!ui.dropZone.contains(event.relatedTarget)) {
        ui.dropZone.classList.remove("dragover");
    }
});

ui.dropZone.addEventListener("drop", (event) => {
    event.preventDefault();

    ui.dropZone.classList.remove("dragover");

    if (busy) {
        return;
    }

    const files = event.dataTransfer.files;

    if (files.length !== 1) {
        showError("Select one image at a time.");
        return;
    }

    selectImage(files[0]);
});

ui.model.addEventListener("change", () => {
    resetResults();
    setStatus();
    showError();
    updateModelDescription();
});

ui.form.addEventListener("submit", runInference);

updateModelDescription();
updateControls();
checkApi();

setInterval(checkApi, 30000);