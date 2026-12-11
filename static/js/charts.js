/**
 * charts.js
 * ==========
 * Shared Chart.js configuration and rendering helpers used across:
 *   - webcam.html        (live emotion trend line chart)
 *   - upload_video.html  (emotion timeline + distribution doughnut)
 *   - fusion.html        (unified probability bar chart)
 *   - results.html       (final probability chart + per-module mini charts)
 *
 * Centralizing this here keeps Chart.js theming consistent (dark background,
 * matching color palette) without repeating config in every page-specific file.
 */

const CHART_COLORS = {
    happy: "#22c55e",
    sad: "#3b82f6",
    angry: "#ef4444",
    fear: "#a855f7",
    surprise: "#f59e0b",
    disgust: "#14b8a6",
    neutral: "#94a3b8",
};

Chart.defaults.color = "#a0a0b8";
Chart.defaults.borderColor = "#2a2a40";
Chart.defaults.font.family = "'Inter', sans-serif";

/**
 * Build a horizontal/vertical bar chart of emotion probabilities.
 * Used on Webcam (mini), Fusion, and Results pages.
 */
function renderProbabilityBarChart(canvasId, probabilities, existingChartRef) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    if (existingChartRef) {
        existingChartRef.destroy();
    }

    const labels = Object.keys(probabilities);
    const values = Object.values(probabilities);
    const colors = labels.map(l => CHART_COLORS[l.toLowerCase()] || "#6366f1");

    const chart = new Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
            labels: labels.map(capitalize),
            datasets: [{
                label: "Probability",
                data: values.map(v => Math.round(v * 100)),
                backgroundColor: colors,
                borderRadius: 6,
                barPercentage: 0.6,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => `${ctx.parsed.y}%`,
                    },
                },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: { callback: (v) => v + "%" },
                    grid: { color: "#2a2a40" },
                },
                x: {
                    grid: { display: false },
                },
            },
        },
    });

    return chart;
}

/**
 * Build a doughnut chart of emotion distribution (counts or proportions).
 * Used on Upload Video page.
 */
function renderDoughnutChart(canvasId, distribution, existingChartRef) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    if (existingChartRef) {
        existingChartRef.destroy();
    }

    const labels = Object.keys(distribution);
    const values = Object.values(distribution);
    const colors = labels.map(l => CHART_COLORS[l.toLowerCase()] || "#6366f1");

    const chart = new Chart(canvas.getContext("2d"), {
        type: "doughnut",
        data: {
            labels: labels.map(capitalize),
            datasets: [{
                data: values,
                backgroundColor: colors,
                borderColor: "#161625",
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    // Side legend in wide boxes keeps the doughnut large inside
                    // the fixed-height chart container; bottom on narrow screens.
                    position: (canvas.parentElement && canvas.parentElement.clientWidth >= 360) ? "right" : "bottom",
                    labels: { boxWidth: 10, padding: 8, font: { size: 11 } },
                },
            },
            cutout: "62%",
        },
    });

    return chart;
}

/**
 * Build a line chart of an emotion timeline (timestamp on X, confidence on Y).
 * Used on Upload Video page for the sampled-frame emotion timeline.


/**
 * Build a rolling live trend line chart (used on Webcam page), appending
 * new data points over time rather than replacing the whole dataset.
 * Returns the chart instance; call .data.labels.push() / .update() on it
 * from the polling loop in webcam.js.
 */
function renderTimelineChart(canvasId, timelineEntries, existingChartRef) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    // Destroy the previous chart before creating another one
    if (existingChartRef) {
        existingChartRef.destroy();
    }

    const emptyState = document.getElementById("timelineEmptyState");

    // Validate incoming timeline data
    const validEntries = (Array.isArray(timelineEntries) ? timelineEntries : [])
        .filter(entry =>
            entry &&
            entry.face_detected === true &&
            Number.isFinite(Number(entry.timestamp_sec)) &&
            Number.isFinite(Number(entry.confidence))
        );

    // Handle empty timeline
    if (validEntries.length === 0) {
        canvas.style.display = "none";

        if (emptyState) {
            emptyState.textContent =
                "No faces were detected in this video. Try another video with a clearly visible face.";
            emptyState.classList.remove("d-none");
        }

        return null;
    }

    canvas.style.display = "block";

    if (emptyState) {
        emptyState.classList.add("d-none");
    }

    const labels = validEntries.map(
        entry => `${Number(entry.timestamp_sec).toFixed(1)}s`
    );

    const confidences = validEntries.map(
        entry => Math.max(0, Math.min(100, Number(entry.confidence) * 100))
    );

    const pointColors = validEntries.map(entry =>
        CHART_COLORS[
            String(entry.emotion || "neutral").toLowerCase()
        ] || "#6366f1"
    );

    const chart = new Chart(canvas.getContext("2d"), {
        type: "line",

        data: {
            labels: labels,

            datasets: [{
                label: "Emotion Confidence",
                data: confidences,

                borderColor: "#818cf8",
                backgroundColor: "rgba(129, 140, 248, 0.12)",

                pointBackgroundColor: pointColors,
                pointBorderColor: "#ffffff",
                pointBorderWidth: 1.5,

                pointRadius: 5,
                pointHoverRadius: 8,

                borderWidth: 2.5,
                fill: true,
                tension: 0.3
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,

            interaction: {
                intersect: false,
                mode: "index"
            },

            plugins: {
                legend: {
                    display: true,
                    position: "top"
                },

                tooltip: {
                    callbacks: {
                        title: function(context) {
                            const entry = validEntries[context[0].dataIndex];

                            return `${capitalize(entry.emotion || "Unknown")} at ${entry.timestamp_sec}s`;
                        },

                        label: function(context) {
                            return `Confidence: ${context.parsed.y.toFixed(2)}%`;
                        }
                    }
                }
            },

            scales: {
                y: {
                    min: 0,
                    max: 100,

                    title: {
                        display: true,
                        text: "Confidence (%)"
                    },

                    ticks: {
                        callback: value => value + "%"
                    },

                    grid: {
                        color: "rgba(128, 128, 128, 0.15)"
                    }
                },

                x: {
                    title: {
                        display: true,
                        text: "Video Timeline"
                    },

                    grid: {
                        display: false
                    },

                    ticks: {
                        autoSkip: true,
                        maxTicksLimit: 10,
                        maxRotation: 0
                    }
                }
            }
        }
    });

    return chart;
}
function createLiveTrendChart(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    return new Chart(canvas.getContext("2d"), {
        type: "line",
        data: {
            labels: [],
            datasets: [{
                label: "Confidence (%)",
                data: [],
                borderColor: "#22d3ee",
                backgroundColor: "rgba(34, 211, 238, 0.1)",
                pointRadius: 2,
                fill: true,
                tension: 0.3,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: true, max: 100, grid: { color: "#2a2a40" } },
                x: { grid: { display: false }, ticks: { display: false } },
            },
        },
    });
}

/**
 * Append a new point to a live trend chart, keeping only the last N points
 * (rolling window) so the chart doesn't grow unbounded during a long
 * webcam session.
 */
function appendToLiveTrendChart(chart, label, value, maxPoints = 30) {
    if (!chart) return;

    chart.data.labels.push(label);
    chart.data.datasets[0].data.push(value);

    if (chart.data.labels.length > maxPoints) {
        chart.data.labels.shift();
        chart.data.datasets[0].data.shift();
    }

    chart.update("none"); // "none" mode = no animation, smoother for frequent updates
}

/**
 * =============================================================================
 * Results Page Renderer
 * =============================================================================
 * Called once from results.html after fetching /results/full. Populates
 * every card and chart on the page from a single aggregated JSON payload.
 */
window.renderResultsPage = function (data) {
    // ---- Fusion summary ----
    if (data.fusion) {
        document.getElementById("noFusionYetNotice").classList.add("d-none");
        document.getElementById("finalSummaryGrid").classList.remove("d-none");

        document.getElementById("rFinalEmotion").textContent = capitalize(data.fusion.final_emotion) + " " + emotionToEmoji(data.fusion.final_emotion);
        document.getElementById("rFinalSentiment").textContent = data.fusion.final_sentiment;
        document.getElementById("rFinalConfidence").textContent = Math.round(data.fusion.confidence * 100) + "%";
        document.getElementById("rModalitiesUsed").textContent = data.fusion.modalities_used.map(capitalize).join(", ");

        renderProbabilityBarChart("finalProbChart", data.fusion.unified_probabilities);
    } else {
        document.getElementById("noFusionYetNotice").classList.remove("d-none");
        document.getElementById("finalSummaryGrid").classList.add("d-none");
    }

    // ---- Face / Video ----
    if (data.face_video) {
        document.getElementById("rFaceEmpty").classList.add("d-none");
        document.getElementById("rFaceContent").classList.remove("d-none");
        const faceSource = data.face_video.source ? ` (${data.face_video.source})` : "";
        document.getElementById("rFaceDominant").textContent = (capitalize(data.face_video.dominant_emotion) || "--") + faceSource;
        if (data.face_video.emotion_distribution) {
            renderDoughnutChart("rFaceDistChart", data.face_video.emotion_distribution);
        }
    }

    // ---- Voice ----
    if (data.voice) {
        document.getElementById("rVoiceEmpty").classList.add("d-none");
        document.getElementById("rVoiceContent").classList.remove("d-none");
        document.getElementById("rVoiceEmotion").textContent = capitalize(data.voice.emotion) || "--";
        document.getElementById("rVoiceConfidence").textContent = Math.round((data.voice.confidence || 0) * 100) + "%";

        const transcriptEl = document.getElementById("rVoiceTranscription");
        if (data.transcription) {
            transcriptEl.textContent = `"${data.transcription}"`;
        }
    }

    // ---- Text ----
    if (data.text) {
        document.getElementById("rTextEmpty").classList.add("d-none");
        document.getElementById("rTextContent").classList.remove("d-none");
        document.getElementById("rTextSnippet").textContent = `"${data.text.text}"`;
        document.getElementById("rTextSentiment").textContent = data.text.sentiment;
        document.getElementById("rTextConfidence").textContent = Math.round(data.text.confidence * 100) + "%";
    }

    // ---- Behavior ----
    if (data.behavior) {
        document.getElementById("rBehaviorEmpty").classList.add("d-none");
        document.getElementById("rBehaviorContent").classList.remove("d-none");
        const b = data.behavior;
        const pct = (v) => Math.round(v * 100) + "%";
        document.getElementById("rBehaviorEyeContact").textContent =
            typeof b.eye_contact_ratio === "number" ? pct(b.eye_contact_ratio) : (b.eye_contact ? "Yes" : "No");
        document.getElementById("rBehaviorSmile").textContent =
            typeof b.smile_ratio === "number" ? pct(b.smile_ratio) : (b.is_smiling ? "Yes" : "No");
        document.getElementById("rBehaviorBlink").textContent = b.blink_rate_per_min ?? "--";
    }
};// charts placeholder
