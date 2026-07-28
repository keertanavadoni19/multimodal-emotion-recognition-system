/**
 * explain.js
 * ===========
 * Explainable AI page interactivity (SHAP + LIME).
 *
 * Responsibilities:
 *   - Poll /explain/available to enable/disable the 4 explanation buttons
 *     based on whether prior analyses (text, face capture) exist
 *   - Trigger each explanation endpoint on button click, show a spinner
 *     while it computes, then render the returned base64 plot image
 *
 * UPDATED (glitch fix): runShapExplanation() now guards against
 * duplicate/concurrent invocations. Previously, rapid double-clicks on
 * a SHAP button fired two overlapping fetch() calls; whichever response
 * happened to resolve second would overwrite the <img> src again,
 * causing a visible flicker between two renders of the chart. A simple
 * "is this button already generating?" flag (stored on the button's
 * own dataset) now makes a second click while a request is in flight a
 * no-op, so the chart is generated exactly once per explicit click, as
 * required. The LIME handlers are UNCHANGED.
 */

(function () {
    const shapAvailBadge = document.getElementById("shapAvailBadge");
    const shapFaceAvailBadge = document.getElementById("shapFaceAvailBadge");
    const limeTextAvailBadge = document.getElementById("limeTextAvailBadge");
    const limeFaceAvailBadge = document.getElementById("limeFaceAvailBadge");

    const runShapBtn = document.getElementById("runShapBtn");
    const runShapFaceBtn = document.getElementById("runShapFaceBtn");
    const runLimeTextBtn = document.getElementById("runLimeTextBtn");
    const runLimeFaceBtn = document.getElementById("runLimeFaceBtn");

    // -------------------------------------------------------------------
    // Check availability on load
    // -------------------------------------------------------------------
    function refreshAvailability() {
        fetch("/explain/available")
            .then((res) => res.json())
            .then((data) => {
                setAvailability(shapAvailBadge, runShapBtn, data.text_shap);
                setAvailability(shapFaceAvailBadge, runShapFaceBtn, data.face_shap);
                setAvailability(limeTextAvailBadge, runLimeTextBtn, data.text_lime);
                setAvailability(limeFaceAvailBadge, runLimeFaceBtn, data.face_lime);
            })
            .catch((err) => console.error("Failed to fetch /explain/available:", err));
    }

    function setAvailability(badgeEl, btnEl, isAvailable) {
        if (badgeEl) {
            badgeEl.textContent = isAvailable ? "Ready" : "Not Available";
            badgeEl.className = isAvailable ? "badge bg-success" : "badge bg-secondary";
        }
        if (btnEl) {
            // Respect an in-flight generation lock: don't re-enable a
            // button mid-request just because availability refreshed.
            if (btnEl.dataset.generating !== "true") {
                btnEl.disabled = !isAvailable;
            }
        }
    }

    document.addEventListener("DOMContentLoaded", refreshAvailability);

    // -------------------------------------------------------------------
    // Generic handler for a SHAP endpoint that may return
    // { success: false, message } as a graceful, non-crashing failure.
    // Used by both the text-SHAP and face-SHAP buttons.
    //
    // FIX: guarded against duplicate/concurrent clicks via
    // button.dataset.generating, so the chart is generated exactly
    // once per click and overlapping requests can never race each
    // other and cause a visible flicker.
    // -------------------------------------------------------------------
    function runShapExplanation({ url, button, spinnerId, errorId, resultId, onSuccess }) {
        // Guard: if a request for this button is already in flight,
        // ignore this click entirely instead of firing a second fetch.
        if (button.dataset.generating === "true") {
            return;
        }
        button.dataset.generating = "true";

        const spinner = document.getElementById(spinnerId);
        const errorBox = document.getElementById(errorId);
        const resultBox = document.getElementById(resultId);

        errorBox.classList.add("d-none");
        resultBox.classList.add("d-none");
        spinner.classList.remove("d-none");
        button.disabled = true;

        fetch(url, { method: "POST" })
            .then((res) => res.json())
            .then((data) => {
                spinner.classList.add("d-none");

                // Precondition-level error (e.g. no prior analysis/capture) —
                // returned as HTTP 400 with an "error" key.
                if (data.error) {
                    errorBox.textContent = data.error;
                    errorBox.classList.remove("d-none");
                    return;
                }

                // SHAP ran but failed internally — a graceful, non-crashing
                // failure returned as HTTP 200 with success: false.
                if (data.success === false) {
                    errorBox.textContent = data.message || "SHAP explanation is currently unavailable.";
                    errorBox.classList.remove("d-none");
                    return;
                }

                // Success — set the image src exactly once, then reveal
                // the (already-sized, non-flickering) container.
                onSuccess(data);
                resultBox.classList.remove("d-none");
            })
            .catch((err) => {
                spinner.classList.add("d-none");
                errorBox.textContent = "SHAP explanation is currently unavailable.";
                errorBox.classList.remove("d-none");
                console.error("SHAP request failed:", err);
            })
            .finally(() => {
                // Release the generation lock and re-enable the button
                // only after the request has fully settled, regardless
                // of outcome.
                button.dataset.generating = "false";
                button.disabled = false;
            });
    }

    // -------------------------------------------------------------------
    // SHAP — Text Sentiment
    // -------------------------------------------------------------------
    if (runShapBtn) {
        runShapBtn.addEventListener("click", function () {
            runShapExplanation({
                url: "/explain/text/shap",
                button: runShapBtn,
                spinnerId: "shapSpinner",
                errorId: "shapError",
                resultId: "shapResult",
                onSuccess: (data) => {
                    document.getElementById("shapPlotImg").src = data.plot_base64;
                },
            });
        });
    }

    // -------------------------------------------------------------------
    // SHAP — Facial Emotion
    // -------------------------------------------------------------------
    if (runShapFaceBtn) {
        runShapFaceBtn.addEventListener("click", function () {
            runShapExplanation({
                url: "/explain/face/shap",
                button: runShapFaceBtn,
                spinnerId: "shapFaceSpinner",
                errorId: "shapFaceError",
                resultId: "shapFaceResult",
                onSuccess: (data) => {
                    document.getElementById("shapFacePlotImg").src = data.plot_base64;
                    document.getElementById("shapFacePrediction").textContent =
                        `${capitalize(data.predicted_emotion)} (${Math.round(data.confidence * 100)}%)`;
                },
            });
        });
    }

    // -------------------------------------------------------------------
    // LIME — Text Sentiment (UNCHANGED)
    // -------------------------------------------------------------------
    if (runLimeTextBtn) {
        runLimeTextBtn.addEventListener("click", function () {
            runExplanation({
                url: "/explain/text/lime",
                button: runLimeTextBtn,
                spinnerId: "limeTextSpinner",
                errorId: "limeTextError",
                resultId: "limeTextResult",
                onSuccess: (data) => {
                    document.getElementById("limeTextPlotImg").src = data.plot_base64;
                },
            });
        });
    }

    // -------------------------------------------------------------------
    // LIME — Facial Emotion (UNCHANGED)
    // -------------------------------------------------------------------
    if (runLimeFaceBtn) {
        runLimeFaceBtn.addEventListener("click", function () {
            runExplanation({
                url: "/explain/face/lime",
                button: runLimeFaceBtn,
                spinnerId: "limeFaceSpinner",
                errorId: "limeFaceResult",
                onSuccess: (data) => {
                    document.getElementById("limeFacePlotImg").src = data.plot_base64;
                    document.getElementById("limeFacePrediction").textContent =
                        `${capitalize(data.predicted_emotion)} (${Math.round(data.confidence * 100)}%)`;
                },
            });
        });
    }

    // -------------------------------------------------------------------
    // Shared explanation-runner helper (UNCHANGED — still used by LIME)
    // -------------------------------------------------------------------
    function runExplanation({ url, button, spinnerId, errorId, resultId, onSuccess }) {
        const spinner = document.getElementById(spinnerId);
        const errorBox = document.getElementById(errorId);
        const resultBox = document.getElementById(resultId);

        errorBox.classList.add("d-none");
        resultBox.classList.add("d-none");
        spinner.classList.remove("d-none");
        button.disabled = true;

        fetch(url, { method: "POST" })
            .then((res) => res.json())
            .then((data) => {
                spinner.classList.add("d-none");
                button.disabled = false;

                if (data.error) {
                    errorBox.textContent = data.error;
                    errorBox.classList.remove("d-none");
                    return;
                }

                onSuccess(data);
                resultBox.classList.remove("d-none");
            })
            .catch((err) => {
                spinner.classList.add("d-none");
                button.disabled = false;
                errorBox.textContent = "Explanation request failed: " + err.message;
                errorBox.classList.remove("d-none");
            });
    }
})();