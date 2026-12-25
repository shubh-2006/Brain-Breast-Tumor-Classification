"use strict";

const names = {
    baseline: "Baseline CNN",
    harmonic_spatial: "Harmonic Spatial CNN",
    matched_spatial: "Matched Spatial CNN",
    original_trig: "Trigonometric CNN",
    resnet50: "ResNet50"
};
const ids = Object.keys(names);
const $ = (id) => document.getElementById(id);
const pct = (x) => (100 * x).toFixed(2) + "%";
const signed = (x, digits = 2) => (x > 0 ? "+" : "") + x.toFixed(digits);
const num = (x) => Number(x).toFixed(4);
const integer = (x) => Number(x).toLocaleString("en-US");
const f1 = (row, prefix, metric) =>
    pct(row[prefix + metric + "_mean"]) +
    " ± " +
    (100 * row[prefix + metric + "_std"]).toFixed(2) +
    " pp";
const byModel = (rows, id) => rows.find((r) => r.model === id);

function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}

function kpis(target, items) {
    $(target).replaceChildren(
        ...items.map(([label, value, detail]) => {
            const card = el("div", undefined, "research-kpi");
            card.append(
                el("div", label, "research-kpi-label"),
                el("strong", value, "research-kpi-value"),
                el("div", detail, "research-kpi-detail")
            );
            return card;
        })
    );
}

// Table cells are text nodes, never HTML interpolated from research data.
function table(target, headers, rows, heat = false) {
    const t = el("table");
    const head = t.createTHead();
    const hr = head.insertRow();
    for (const h of headers) {
        const th = el("th", h);
        th.scope = "col";
        hr.append(th);
    }
    const body = t.createTBody();
    for (const values of rows) {
        const row = body.insertRow();
        if (values[0] === names.harmonic_spatial) row.className = "featured";
        for (const [index, value] of values.entries()) {
            const c = row.insertCell();
            if (heat && index > 0) {
                c.textContent = pct(value);
                c.className = "heat-value";
                c.style.backgroundColor = "rgba(45,212,191," + (0.04 + 0.35 * value) + ")";
            } else c.textContent = String(value);
        }
    }
    $(target).replaceChildren(t);
}

function forest(target, rows, paired) {
    const min = paired ? -0.25 : 0;
    const max = paired ? 0.25 : 1;
    const pos = (v) => (100 * (Math.max(min, Math.min(max, v)) - min)) / (max - min);
    const values = paired ? [-0.25, -0.125, 0, 0.125, 0.25] : [0, 0.25, 0.5, 0.75, 1];
    const container = $(target);
    container.replaceChildren();
    for (const row of rows) {
        const id = row.model || row.reference;
        const featured = id === "harmonic_spatial";
        const estimate = paired ? row.difference : row.estimate;
        const line = el("div", undefined, "forest-row");
        const label = el("div", names[id], "forest-name" + (featured ? " featured" : ""));
        const track = el("div", undefined, "forest-track");
        track.setAttribute("aria-hidden", "true");
        for (const v of values.slice(1, -1)) {
            const rule = el(
                "span",
                undefined,
                "forest-guide" + (paired && v === 0 ? " forest-zero" : "")
            );
            rule.style.left = pos(v) + "%";
            track.append(rule);
        }
        const interval = el("span", undefined, "forest-range" + (featured ? " featured" : ""));
        interval.style.left = pos(row.ci_lower) + "%";
        interval.style.width = pos(row.ci_upper) - pos(row.ci_lower) + "%";
        const dot = el("span", undefined, "forest-dot" + (featured ? " featured" : ""));
        dot.style.left = pos(estimate) + "%";
        track.append(interval, dot);
        const fmt = paired ? (v) => signed(v * 100) : (v) => (v * 100).toFixed(2);
        const description =
            fmt(estimate) +
            " [" +
            fmt(row.ci_lower) +
            ", " +
            fmt(row.ci_upper) +
            "]" +
            (paired ? " pp" : "%");
        const value = el("div", description, "forest-value");
        line.append(label, track, value);
        container.append(line);
    }
    const axis = el("div", undefined, "forest-axis");
    const ticks = el("div", undefined, "forest-ticks");
    for (const v of values) ticks.append(el("span", (v * 100).toFixed(paired ? 1 : 0)));
    axis.append(el("span"), ticks, el("span"));
    container.append(axis);
}

function list(target, items) {
    $(target).replaceChildren(...items.map((s) => el("li", s)));
}

function render(summary) {
    const test = summary.test_results;
    const dep = summary.deployment.models;
    const selected = summary.selected_checkpoint_results;
    const audit = summary.dataset_audit;
    const counts = audit.counts;
    const totals = audit.image_distribution.Total;
    const protocol = summary.training_protocol;
    const sortF1 = [...test].sort((a, b) => b.macro_f1_mean - a.macro_f1_mean);

    kpis("overview-metrics", [
        ["Reserved test images", integer(totals.test), "Images reserved for evaluation"],
        [
            "Completed training runs",
            integer(summary.individual_test_runs.length),
            protocol.seeds.length + " runs per design × " + dep.length + " designs"
        ],
        ["Highest average macro F1", pct(sortF1[0].macro_f1_mean), names[sortF1[0].model]],
        [
            "Test images with annotations",
            integer(summary.localization.evaluated_images),
            integer(summary.localization.evaluations_completed) + " attention-map evaluations"
        ]
    ]);

    const metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "group_weighted_f1",
        "brain_accuracy",
        "breast_accuracy"
    ];
    table(
        "performance-table",
        [
            "Architecture",
            "Accuracy",
            "Balanced accuracy",
            "Macro F1",
            "Group-weighted F1",
            "Brain accuracy",
            "Breast accuracy"
        ],
        sortF1.map((r) => [names[r.model], ...metrics.map((m) => f1(r, "", m))])
    );
    table(
        "validation-table",
        ["Architecture", "Accuracy", "Balanced accuracy", "Macro F1", "Group-weighted F1"],
        ids.map((id) => {
            const r = byModel(summary.validation_results, id);
            return [names[id], ...metrics.slice(0, 4).map((m) => f1(r, "validation_", m))];
        })
    );
    table(
        "seed-table",
        ["Architecture", "Seed", "Accuracy", "Macro F1", "Group-weighted F1"],
        ids.flatMap((id) =>
            summary.individual_test_runs
                .filter((r) => r.model === id)
                .sort((a, b) => a.seed - b.seed)
                .map((r) => [
                    names[id],
                    r.seed,
                    pct(r.accuracy),
                    pct(r.macro_f1),
                    pct(r.group_weighted_f1)
                ])
        )
    );

    function statistics() {
        const metric = $("stat-metric").value;
        forest(
            "ci-chart",
            summary.confidence_intervals
                .filter((r) => r.metric === metric)
                .sort((a, b) => b.estimate - a.estimate),
            false
        );
        forest(
            "paired-chart",
            summary.paired_comparisons.filter((r) => r.metric === metric),
            true
        );
    }
    $("stat-metric").addEventListener("change", statistics);
    statistics();

    function classResults() {
        const metric = $("class-metric").value;
        table(
            "class-table",
            ["Architecture", ...summary.class_order],
            ids.map((id) => [
                names[id],
                ...summary.class_order.map(
                    (label) =>
                        summary.class_level_results.find(
                            (r) => r.model === id && r.label === label
                        )[metric]
                )
            ]),
            true
        );
    }
    $("class-metric").addEventListener("change", classResults);
    classResults();

    table(
        "deployment-table",
        [
            "Architecture",
            "Selected seed",
            "Parameters",
            "Fixed filter values",
            "Size (MiB)",
            "Temperature",
            "Selected test macro F1"
        ],
        dep.map((r) => [
            names[r.model],
            r.seed,
            integer(r.parameters),
            integer(r.fixed_filter_values),
            (r.size_bytes / 1048576).toFixed(3),
            r.temperature.toFixed(4),
            pct(byModel(selected, r.model).macro_f1)
        ])
    );
    const harmonic = byModel(dep, "harmonic_spatial"),
        trig = byModel(dep, "original_trig");
    const originalMean = byModel(test, "original_trig").macro_f1_mean;
    const harmonicMean = byModel(test, "harmonic_spatial").macro_f1_mean;
    $("deployment-insight").textContent =
        "Harmonic Spatial CNN uses " +
        ((1 - harmonic.parameters / trig.parameters) * 100).toFixed(2) +
        "% fewer counted parameters than Trigonometric CNN, with a " +
        ((harmonicMean - originalMean) * 100).toFixed(2) +
        " percentage-point higher mean test macro F1. ResNet50 has the highest average macro F1.";

    function calibration() {
        const metric = $("cal-metric").value;
        const rows = ids.map((id) => {
            const records = summary.calibration_results.filter((r) => r.model === id);
            const before = records.find((r) => r.stage === "original")[metric],
                after = records.find((r) => r.stage === "calibrated")[metric];
            return [
                names[id],
                num(before),
                num(after),
                signed(after - before, 4),
                after < before ? "Lower" : after > before ? "Higher" : "Unchanged"
            ];
        });
        table(
            "cal-table",
            [
                "Architecture",
                "Original",
                "Calibrated",
                "Change (after − before)",
                "Metric direction"
            ],
            rows
        );
        const improved = rows.filter((r) => r[4] === "Lower").length;
        $("cal-insight").textContent =
            improved +
            " of " +
            rows.length +
            " architectures have a lower value for the selected metric after calibration. ResNet50’s negative log likelihood improves, while its Brier score and expected calibration error increase.";
    }
    $("cal-metric").addEventListener("change", calibration);
    calibration();

    const env = summary.benchmark_environment;
    $("benchmark-env").textContent =
        env.cpu_model +
        " · " +
        env.logical_cpus +
        " logical CPUs · TensorFlow " +
        env.tensorflow_version;
    function benchmarks() {
        const batch = Number($("batch-size").value);
        table(
            "benchmark-table",
            [
                "Architecture",
                "Seed",
                "Repeats",
                "Mean (ms/batch)",
                "Median (ms/batch)",
                "P95 (ms/batch)",
                "Images/s"
            ],
            summary.inference_benchmarks
                .filter((r) => r.batch_size === batch)
                .map((r) => [
                    names[r.model],
                    r.seed,
                    r.repeats,
                    r.mean_ms.toFixed(2),
                    r.median_ms.toFixed(2),
                    r.p95_ms.toFixed(2),
                    r.images_per_second.toFixed(2)
                ])
        );
    }
    $("batch-size").addEventListener("change", benchmarks);
    benchmarks();

    const loc = summary.localization;
    $("localization-info").textContent =
        loc.evaluated_images +
        " test images with reference annotations; " +
        loc.evaluations_completed +
        " evaluations. In this experiment, attention maps explain the reference label, not necessarily the predicted label.";
    function localization() {
        const label = $("loc-label").value;
        const all = label === "all";
        const rows = all ? loc.summary : loc.class_results.filter((r) => r.label === label);
        const headers = [
            "Architecture",
            "Activation inside",
            "Excess activation (pp)",
            "Peak hit",
            "IoU (threshold " + loc.heatmap_threshold + ")"
        ];
        if (all) headers.push("Zero heatmaps");
        table(
            "loc-table",
            headers,
            ids.map((id) => {
                const r = byModel(rows, id);
                const values = [
                    names[id],
                    pct(r.activation_inside),
                    signed(r.excess_activation * 100),
                    pct(r.peak_hit),
                    pct(r.iou_at_05)
                ];
                if (all) values.push(r.zero_heatmaps + " / " + r.images);
                return values;
            })
        );
    }
    $("loc-label").addEventListener("change", localization);
    localization();

    $("dataset-name").textContent = "Source dataset: " + audit.dataset;
    kpis("audit-metrics", [
        [
            "Source classification images",
            integer(counts.classification_images),
            "Masks excluded from classification"
        ],
        ["Reference masks", integer(counts.segmentation_masks), "Annotated image regions"],
        ["Usable images", integer(counts.usable_images), "After exclusion rules"],
        [
            "Excluded scan images",
            integer(counts.excluded_images),
            "Related to test images or conflicting labels"
        ]
    ]);
    const track = el("div", undefined, "split-track");
    const legend = el("div", undefined, "split-legend");
    const parts = [
        ["Training", totals.train, "#5eead4"],
        ["Validation", totals.validation, "#94a3b8"],
        ["Test", totals.test, "#fbbf24"]
    ];
    for (const [label, value, color] of parts) {
        const seg = el("span");
        seg.style.width = (value / totals.total) * 100 + "%";
        seg.style.backgroundColor = color;
        track.append(seg);
        const key = el("span", undefined, "split-key"),
            swatch = el("i");
        swatch.style.backgroundColor = color;
        key.append(swatch, document.createTextNode(label + " " + integer(value)));
        legend.append(key);
    }
    $("split-visual").replaceChildren(track, legend);
    table(
        "split-table",
        ["Class", "Training", "Validation", "Test", "Total"],
        [...summary.class_order, "Total"].map((label) => [
            label,
            ...["train", "validation", "test", "total"].map((k) =>
                integer(audit.image_distribution[label][k])
            )
        ])
    );
    const similarity = audit.similarity;
    list("audit-decisions", [
        integer(audit.exclusions.related_to_test_image) +
            " images excluded as related to the original test partition; " +
            integer(audit.exclusions.conflicting_labels) +
            " excluded for conflicting labels.",
        similarity.grouping_policy,
        "Similarity checks: pHash distance ≤ " +
            similarity.phash_threshold +
            ", dHash distance ≤ " +
            similarity.dhash_threshold +
            ", stronger foreground SSIM threshold " +
            similarity.foreground_ssim_threshold +
            ".",
        integer(similarity.total_groups) +
            " similarity groups; " +
            integer(similarity.conflicting_groups) +
            " conflicting groups.",
        integer(similarity.remaining_cross_partition_candidates) +
            " remaining cross-partition candidates under the implemented screen. This does not establish absence of all leakage."
    ]);
    list("training-protocol", [
        "Training seeds (random starting states): " +
            protocol.seeds.join(", ") +
            ". Development seed " +
            protocol.development_seed +
            "; replication seeds " +
            protocol.replication_seeds.join(", ") +
            ".",
        "Maximum " +
            protocol.max_epochs +
            " epochs; batch size " +
            protocol.batch_size +
            "; learning rate " +
            protocol.learning_rate +
            ".",
        "Within-run checkpoint selection: " +
            protocol.checkpoint_selection.replaceAll("_", " ") +
            ". Final deployment selection uses validation macro F1.",
        "Main evaluation metric: " +
            protocol.primary_metric.replaceAll("_", " ") +
            ". Test images reserved for evaluation."
    ]);
    $("manifest-hash").textContent = "Split manifest SHA-256: " + summary.manifest_sha256;
    list("audit-limitations", audit.limitations);
    list("limitations-list", summary.limitations);
    $("overview-metrics").hidden = false;
    $("evidence").hidden = false;
}

async function init() {
    try {
        const response = await fetch("/api/research", { headers: { Accept: "application/json" } });
        if (!response.ok)
            throw new Error("Research evidence unavailable (HTTP " + response.status + ").");
        const summary = await response.json();
        if (summary.schema_version !== 1) throw new Error("Unsupported research summary schema.");
        render(summary);
    } catch (error) {
        $("error").textContent =
            "The evaluation results could not be loaded. Please try again later.";
        $("error").hidden = false;
    } finally {
        $("loading").hidden = true;
    }
}

init();
