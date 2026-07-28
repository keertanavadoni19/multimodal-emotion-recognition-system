/**
 * fusion.js
 * ==========
 * Feature Fusion page interactivity.
 *
 * Responsibilities:
 *   - Poll /fusion/available-modalities to show green/grey status on
 *     each of the 4 modality cards
 *   - POST /fusion/run to execute weighted fusion and render:
 *       - Final emotion/sentiment/confidence
 *       - Unified probability bar chart
 *       - Per-modality breakdown table
 */

(function () {
    let fusionProbChartRef = null;

    const runFusionBtn = document.getElementById("runFusionBtn");
    const fusionError = document.getElementById("fusionError");
    const fusionSpinner = document.getElementById("fusionSpinner");
    const fusionResultSection = document.getElementById("fusionResultSection");
    const fusionEmptyState = document.getElementById("fusionEmptyState");

    const finalEmotionEmoji = document.getElementById("finalEmotionEmoji");
    const finalEmotionLabel = document.getElementById("finalEmotionLabel");
    const finalSentimentBadge = document.getElementById("finalSentimentBadge");
    const finalConfidenceText = document.getElementById("finalConfidenceText");
    const weightsAppliedText = document.getElementById("weightsAppliedText");
    const breakdownTableBody = document.getElementById("breakdownTableBody");

    const modalityMap = {
        face: { cardId: "modalityCardFace", statusId: "modalityStatusFace" },
        voice: { cardId: "modalityCardVoice", statusId: "modalityStatusVoice" },
        text: { cardId: "modalityCardText", statusId: "modalityStatusText" },
        behavior: { cardId: "modalityCardBehavior", statusId: "modalityStatusBehavior" },
    };

    // -------------------------------------------------------------------
    // Check modality availability on load
    // -------------------------------------------------------------------
    function refreshModalityStatus() {
        fetch("/fusion/available-modalities")
            .then((res) => res.json())
            .then((data) => {
                Object.keys(modalityMap).forEach((key) => {
                    const isAvailable = !!data[key];
                    const { cardId, statusId } = modalityMap[key];
                    const cardEl = document.getElementById(cardId);
                    const statusEl = document.getElementById(statusId);

                    if (cardEl) cardEl.classList.toggle("available", isAvailable);
                    if (statusEl) {
                        statusEl.innerHTML = isAvailable
                            ? '<span class="badge bg-success">Available</span>'
                            : '<span class="badge bg-secondary">Not Available</span>';
                    }
                });
            })
            .catch((err) => console.error("Failed to fetch modality status:", err));
    }

    document.addEventListener("DOMContentLoaded", refreshModalityStatus);

    // -------------------------------------------------------------------
    // Run Fusion
    // -------------------------------------------------------------------
    if (runFusionBtn) {
        runFusionBtn.addEventListener("click", runFusion);
    }

    function runFusion() {
        hideError();
        fusionSpinner.classList.remove("d-none");
        runFusionBtn.disabled = true;

        fetch("/fusion/run", { method: "POST" })
            .then((res) => res.json())
            .then((data) => {
                fusionSpinner.classList.add("d-none");
                runFusionBtn.disabled = false;

                if (data.error) {
                    showError(data.error);
                    return;
                }

                renderFusionResult(data);
                refreshModalityStatus(); // in case anything changed
            })
            .catch((err) => {
                fusionSpinner.classList.add("d-none");
                runFusionBtn.disabled = false;
                showError("Fusion request failed: " + err.message);
            });
    }

    // -------------------------------------------------------------------
    // Render fusion result
    // -------------------------------------------------------------------
    function renderFusionResult(data) {
        fusionEmptyState.classList.add("d-none");
        fusionResultSection.classList.remove("d-none");

        finalEmotionEmoji.textContent = emotionToEmoji(data.final_emotion);
        finalEmotionLabel.textContent = capitalize(data.final_emotion);
        finalSentimentBadge.textContent = data.final_sentiment;
        finalConfidenceText.textContent = `Confidence: ${Math.round(data.confidence * 100)}%`;

        const weightsStr = Object.entries(data.weights_applied)
            .map(([modality, weight]) => `${capitalize(modality)} (${Math.round(weight * 100)}%)`)
            .join(" + ");
        weightsAppliedText.textContent = weightsStr;

        fusionProbChartRef = renderProbabilityBarChart(
            "fusionProbChart",
            data.unified_probabilities,
            fusionProbChartRef
        );

        renderBreakdownTable(data);
    }

    function renderBreakdownTable(data) {
        const emotions = Object.keys(data.unified_probabilities);
        const breakdown = data.modality_breakdown;

        let html = "";
        emotions.forEach((emotion) => {
            const faceVal = breakdown.face ? (breakdown.face[emotion] || 0) : null;
            const voiceVal = breakdown.voice ? (breakdown.voice[emotion] || 0) : null;
            const textVal = breakdown.text ? (breakdown.text[emotion] || 0) : null;
            const behaviorVal = breakdown.behavior ? (breakdown.behavior[emotion] || 0) : null;
            const fusedVal = data.unified_probabilities[emotion] || 0;

            const isTopRow = emotion === data.final_emotion;

            html += `
                <tr class="${isTopRow ? 'table-active' : ''}">
                    <td>${capitalize(emotion)} ${isTopRow ? '<i class="bi bi-star-fill text-warning"></i>' : ''}</td>
                    <td>${formatCell(faceVal)}</td>
                    <td>${formatCell(voiceVal)}</td>
                    <td>${formatCell(textVal)}</td>
                    <td>${formatCell(behaviorVal)}</td>
                    <td><strong>${Math.round(fusedVal * 100)}%</strong></td>
                </tr>
            `;
        });

        breakdownTableBody.innerHTML = html;
    }

    function formatCell(value) {
        if (value === null || value === undefined) {
            return '<span class="text-muted">—</span>';
        }
        return Math.round(value * 100) + "%";
    }

    // -------------------------------------------------------------------
    // Error helpers
    // -------------------------------------------------------------------
    function showError(message) {
        fusionError.textContent = message;
        fusionError.classList.remove("d-none");
    }

    function hideError() {
        fusionError.classList.add("d-none");
    }
})();// fusion placeholder
