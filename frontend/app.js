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
    compare: byId("compare-button"),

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
    predictionExplanation: byId("prediction-explanation"),
    confidence: byId("confidence-value"),
    latency: byId("latency-value"),
    probabilities: byId("probability-list"),

    imageGrid: byId("image-grid"),
    singleGradcamCard: byId("single-gradcam-card"),
    singleResults: byId("single-results-panel"),
    comparisonPanel: byId("comparison-panel"),
    comparisonCount: byId("comparison-count"),
    comparisonSummary: byId("comparison-summary"),
    comparisonGrid: byId("comparison-grid")
};

const MAX_FILE_SIZE = 10 * 1024 * 1024;

const modelDescriptions = {
    baseline: "A conventional convolutional neural network (CNN), used as the comparison baseline.",

    harmonic_spatial: "Our compact CNN combines fixed mathematical pattern filters with filters learned during training.",

    matched_spatial: "Almost the same design as the harmonic model, but both filter branches are learned. This helps test the contribution of the fixed filters.",

    original_trig: "The starting design, using fixed sine and cosine filters followed by a learned convolution.",

    resnet50: "An established image recognition network, pretrained on ImageNet and adapted to this task."
};

const labelExplanations = {
    "No Tumor": "Brain MRI label: images labeled as having no brain tumor.",
    "Tumor": "Brain MRI label: images labeled as containing a brain tumor.",
    "Normal": "Breast ultrasound label: images labeled as normal breast tissue.",
    "Benign": "Breast ultrasound label: a non-cancerous abnormality; not necessarily harmless.",
    "Malignant": "Breast ultrasound label: a cancerous abnormality."
};

function labelExplanation(label) {
    return labelExplanations[label] || "This label is the model's predicted category.";
}

let selectedFile = null;
let imageUrl = null;
let heatmapUrl = null;

let previewReady = false;
let apiOnline = false;
let registryLoaded = false;
let checkingApi = false;
let busy = false;
let publicDemo = true;
let availableModels = [];
const comparisonUrls = new Set();


function updateControls() {
    const unavailable = Boolean(busy) || !previewReady || !apiOnline;

    ui.analyze.disabled = unavailable || !ui.model.value;
    ui.compare.disabled = unavailable || availableModels.length < 2;

    ui.analyze.textContent = busy === "single"
        ? "Analyzing image…"
        : "Analyze research image";

    ui.compare.textContent = busy === "comparison"
        ? "Comparing models..."
        : "Compare all models";

    ui.input.disabled = Boolean(busy) || publicDemo;
    ui.dropZone.hidden = publicDemo;
    ui.model.disabled = Boolean(busy);
    ui.remove.disabled = Boolean(busy);
    byId("example-select").disabled = Boolean(busy);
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
        ? "Service online"
        : "Service unavailable";

    updateControls();
}


function updateModelDescription() {
    ui.modelDescription.textContent =
        modelDescriptions[ui.model.value] || "";
}


async function request(url, options = {}) {
    const response = await fetch(url, options);

    if (!response.ok) {
        let message = response.status >= 500
            ? "The analysis service could not complete the request. Please try again later."
            : `The request was not accepted (HTTP ${response.status}).`;

        try {
            const error = await response.json();

            if (response.status < 500 && typeof error.detail === "string") {
                message = error.detail;
            } else if (response.status < 500 && Array.isArray(error.detail)) {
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

    if (!Array.isArray(data.models) || !data.models.length ||
        data.models.some((model) => !model ||
            typeof model.id !== "string" || !model.id ||
            typeof model.name !== "string" || !model.name) ||
        new Set(data.models.map((model) => model.id)).size !== data.models.length) {
        throw new Error("Invalid model registry.");
    }

    availableModels = data.models;

    const options = availableModels.map(
        (model) => new Option(model.name, model.id)
    );

    ui.model.replaceChildren(...options);

    const available = availableModels.some(
        (model) => model.id === previousSelection
    );

    ui.model.value = available
        ? previousSelection
        : data.default_model;

    if (!ui.model.value) {
        ui.model.selectedIndex = 0;
    }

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

        const configResponse = await request("/demo-config", {
            cache: "no-store",
            signal: AbortSignal.timeout(5000)
        });

        const config = await configResponse.json();

        if (typeof config.public_demo !== "boolean") {
            throw new Error("Invalid demo configuration.");
        }

        publicDemo = config.public_demo;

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

    ui.gradcamPlaceholder.textContent = "Waiting for analysis";
    ui.gradcamPlaceholder.hidden = false;
}


function clearComparison() {
    for (const url of comparisonUrls) {
        URL.revokeObjectURL(url);
    }

    comparisonUrls.clear();
    ui.comparisonGrid.replaceChildren();
    ui.comparisonCount.textContent = "";
    ui.comparisonSummary.textContent = "Waiting for model predictions.";
    delete ui.comparisonSummary.dataset.state;

    ui.comparisonPanel.hidden = true;
    ui.singleResults.hidden = false;
    ui.singleGradcamCard.hidden = false;
    ui.imageGrid.classList.remove("is-comparing");
}


function resetResults() {
    clearHeatmap();
    clearComparison();

    ui.resultModel.textContent = "";
    ui.prediction.textContent = "—";
    ui.predictionExplanation.textContent = "";
    ui.predictionExplanation.hidden = true;
    ui.confidence.textContent = "—";
    ui.latency.textContent = "—";

    const placeholder = document.createElement("p");

    placeholder.className = "empty-state";
    placeholder.textContent = "Scores appear after analysis.";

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
        return "Choose the original scan image, not its annotation mask.";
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


async function uploadImage(endpoint, modelId, file = selectedFile) {
    const formData = new FormData();

    formData.append("file", file);
    formData.append("model_id", modelId);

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


function renderProbabilities(probabilities, predictedClass, container = ui.probabilities) {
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

    container.replaceChildren(rows);
}


function renderPrediction(result) {
    ui.resultModel.textContent = result.model_name;
    ui.prediction.textContent = result.prediction;
    ui.predictionExplanation.textContent = labelExplanation(result.prediction) + " This is a model prediction, not a confirmed finding.";
    ui.predictionExplanation.hidden = false;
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

    if (busy || !previewReady || !apiOnline || !ui.model.value) {
        return;
    }

    const modelId = ui.model.value;
    const file = selectedFile;

    busy = "single";

    resetResults();
    showError();
    updateControls();

    try {
        setStatus("Loading the model and analyzing the image…");

        const response = await uploadImage("/predict", modelId, file);
        const result = await response.json();

        renderPrediction(result);

        setStatus("Creating the model attention map…");

        try {
            const gradcamResponse = await uploadImage("/gradcam", modelId, file);

            await renderGradcam(gradcamResponse);

            setStatus("Analysis complete.");

        } catch (error) {
            clearHeatmap();

            ui.gradcamPlaceholder.textContent = "Attention map unavailable";

            showError(
                `Prediction completed, but the attention map could not be generated: ${error.message}`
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



function element(tag, className, content) {
    const node = document.createElement(tag);
    if (className) {
        node.className = className;
    }
    if (content !== undefined) {
        node.textContent = content;
    }
    return node;
}


function comparisonMetric(label, className, valueClass = "") {
    const group = element("div", className);
    const term = element("dt", "", label);
    const value = element("dd", valueClass, "—");
    group.append(term, value);

    return { group, value };
}


function createComparisonCard(model) {
    const article = element("article", "comparison-card");
    article.dataset.state = "pending";

    const header = element("header", "comparison-card-header");
    const title = element("h3", "", model.name);
    const status = element("p", "comparison-card-status", "Waiting");
    header.append(title, status);

    const figure = element("figure", "image-card");
    const caption = element("figcaption", "", "Attention map (Grad-CAM)");
    const stage = element("div", "image-stage");
    const image = element("img");
    image.alt = model.name + " attention map (Grad-CAM)";
    image.hidden = true;

    const placeholder = element(
        "div",
        "image-placeholder",
        "Waiting for analysis"
    );

    stage.append(image, placeholder);
    figure.append(caption, stage);

    const metrics = element("dl", "comparison-metrics");
    const prediction = comparisonMetric(
        "Model prediction",
        "comparison-prediction"
    );
    const explanation = element("dd", "comparison-explanation");
    explanation.hidden = true;
    prediction.group.append(explanation);
    const score = comparisonMetric(
        "Model score (calibrated)",
        "comparison-stat",
        "comparison-score"
    );
    const latency = comparisonMetric(
        "Prediction time",
        "comparison-stat"
    );
    metrics.append(prediction.group, score.group, latency.group);

    const probabilitySection = element("section", "probability-section");
    const probabilities = element("div", "probability-list");
    probabilities.append(
        element("p", "empty-state", "Scores appear after analysis.")
    );
    probabilitySection.append(
        element("h3", "", "Scores for each label"),
        probabilities
    );

    const error = element("p", "comparison-error");
    error.hidden = true;

    article.append(
        header,
        figure,
        metrics,
        probabilitySection,
        error
    );

    return {
        article,
        status,
        image,
        placeholder,
        prediction: prediction.value,
        explanation,
        score: score.value,
        latency: latency.value,
        probabilities,
        error
    };
}


function setCardStatus(card, state, message) {
    card.article.dataset.state = state;
    card.status.textContent = message;
}


function setComparisonSummary(message, state) {
    ui.comparisonSummary.textContent = message;
    ui.comparisonSummary.dataset.state = state;
}


function renderComparisonPrediction(card, result) {
    card.prediction.textContent = result.prediction;
    card.explanation.textContent = labelExplanation(result.prediction);
    card.explanation.hidden = false;
    card.score.textContent = result.confidence;
    card.latency.textContent = `${Number(result.inference_ms).toFixed(1)} ms`;

    renderProbabilities(
        result.all_probs,
        result.prediction,
        card.probabilities
    );
}


async function renderComparisonGradcam(card, response) {
    const blob = await response.blob();
    if (blob.type !== "image/png") {
        throw new Error("Unexpected Grad-CAM response format.");
    }

    const url = URL.createObjectURL(blob);
    card.image.src = url;

    try {
        await card.image.decode();
    } catch (error) {
        card.image.removeAttribute("src");
        URL.revokeObjectURL(url);
        throw error;
    }

    comparisonUrls.add(url);
    card.image.hidden = false;
    card.placeholder.hidden = true;
}


function summarizeComparison(predictions, total, overlayCount) {
    const count = predictions.length;

    ui.comparisonCount.textContent = `${count}/${total} predictions`;

    if (!count) {
        setComparisonSummary("No models returned a prediction.", "error");
        setStatus();
        return;
    }

    const labels = new Map();
    for (const result of predictions) {
        const label = result.prediction;
        labels.set(label, (labels.get(label) || 0) + 1);
    }

    const distribution = [...labels]
        .map(([label, votes]) => `${votes} ${votes === 1 ? "predicts" : "predict"} ${label}`)
        .join("; ");

    let message;
    let state;

    if (count < total) {
        state = "partial";
        message = `Only ${count} of ${total} models returned predictions. `;

        if (count > 1) {
            message += labels.size > 1
                ? `Available predictions disagree: ${distribution}.`
                : `Available predictions agree on ${predictions[0].prediction}.`;
        } else {
            message += "Agreement cannot be assessed.";
        }
    } else if (labels.size === 1) {
        state = "agreement";
        message = `All ${total} models predict ${predictions[0].prediction}.`;
    } else {
        state = "disagreement";
        message = `Models disagree: ${distribution}.`;
    }

    const missingOverlays = count - overlayCount;
    if (missingOverlays > 0) {
        message += ` Attention map unavailable for ${missingOverlays} of ${count} predictions.`;
        if (state === "agreement") {
            state = "partial";
        }
    }

    setComparisonSummary(message, state);

    setStatus(
        count === total && missingOverlays === 0
            ? "Comparison complete."
            : "Comparison finished with partial results."
    );
}


async function runComparison() {
    if (busy || !previewReady || !apiOnline || availableModels.length < 2) {
        return;
    }

    const models = [...availableModels];
    const file = selectedFile;
    const predictions = [];
    let overlayCount = 0;

    busy = "comparison";
    resetResults();
    showError();
    updateControls();

    try {
        ui.singleGradcamCard.hidden = true;
        ui.singleResults.hidden = true;
        ui.imageGrid.classList.add("is-comparing");
        ui.comparisonPanel.hidden = false;

        const cards = models.map(createComparisonCard);
        ui.comparisonGrid.replaceChildren(...cards.map((card) => card.article));
        ui.comparisonCount.textContent = `0/${models.length} predictions`;

        // Run one model at a time to avoid competing for inference resources.
        for (const [index, model] of models.entries()) {
            const card = cards[index];
            const progress = `${index + 1}/${models.length}`;

            setStatus(`Comparing ${model.name} (${progress})...`);
            setComparisonSummary(
                `Running ${model.name} · ${progress}`,
                "running"
            );
            setCardStatus(card, "running", "Analyzing image…");
            card.placeholder.textContent = "Analyzing image…";

            try {
                const response = await uploadImage("/predict", model.id, file);
                const result = await response.json();

                if (result.model_id !== model.id) {
                    throw new Error("Prediction returned an unexpected model ID.");
                }

                renderComparisonPrediction(card, result);
                predictions.push(result);
                ui.comparisonCount.textContent =
                    `${predictions.length}/${models.length} predictions`;
            } catch (error) {
                setCardStatus(card, "error", "Prediction failed");
                card.placeholder.textContent = "Attention map unavailable";
                card.error.textContent = error.message;
                card.error.hidden = false;
                continue;
            }

            setCardStatus(card, "running", "Creating attention map…");
            card.placeholder.textContent = "Creating attention map…";

            try {
                const response = await uploadImage("/gradcam", model.id, file);
                await renderComparisonGradcam(card, response);
                overlayCount += 1;
                setCardStatus(card, "complete", "Complete");
            } catch (error) {
                setCardStatus(card, "partial", "Prediction complete");
                card.placeholder.textContent = "Attention map unavailable";
                card.error.textContent = `Attention map unavailable: ${error.message}`;
                card.error.hidden = false;
            }
        }

        summarizeComparison(predictions, models.length, overlayCount);

    } catch (error) {
        setComparisonSummary("Comparison could not be completed.", "error");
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

    if (busy || publicDemo) {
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
ui.compare.addEventListener("click", runComparison);

byId("example-select").addEventListener("change", async (event) => {
    const filename = event.target.value;
    event.target.value = "";

    if (!filename || busy) return;

    busy = "example";
    updateControls();
    showError();

    let file;

    try {
        const response = await fetch(
            "/static/examples/" + encodeURIComponent(filename),
            { signal: AbortSignal.timeout(10000) }
        );

        if (!response.ok) {
            throw new Error("Example unavailable");
        }

        const blob = await response.blob();
        const type = filename.endsWith(".png")
            ? "image/png"
            : "image/jpeg";

        file = new File([blob], filename, { type });

    } catch {
        showError("Unable to load the example image.");
    } finally {
        busy = false;
        updateControls();
    }

    if (file) await selectImage(file);
});


updateModelDescription();
updateControls();
checkApi();

setInterval(checkApi, 30000);
