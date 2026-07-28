/**
 * webcam.js
 * ==========
 * Live Webcam Analysis page interactivity.
 *
 * Responsibilities:
 *   - Handle MJPEG stream load/error events (the <img> src is already
 *     pointed at /webcam/stream server-side in webcam.html)
 *   - Poll /webcam/latest every ~500ms to update emotion label, emoji,
 *     confidence, probability bars, and the live rolling trend chart
 *   - Handle "Stop Camera" / "Restart Feed" buttons
 *   - Release the camera via /webcam/stop when the user navigates away
 */

(function () {
    const POLL_INTERVAL_MS = 500;

    let pollTimer = null;
    let liveTrendChart = null;
    let lastKnownEmotion = null;

    const streamImg = document.getElementById("webcamStream");
    const streamStatus = document.getElementById("streamStatus");
    const emotionEmoji = document.getElementById("emotionEmoji");
    const emotionLabel = document.getElementById("emotionLabel");
    const confidenceText = document.getElementById("confidenceText");
    const probabilityBars = document.getElementById("probabilityBars");
    const stopCameraBtn = document.getElementById("stopCameraBtn");
    const restartCameraBtn = document.getElementById("restartCameraBtn");

    // -------------------------------------------------------------------
    // Stream load/error handlers (called via inline onload/onerror in HTML)
    // -------------------------------------------------------------------
    window.handleStreamLoad = function () {
        if (streamStatus) {
            streamStatus.textContent = "Live";
            streamStatus.className = "badge bg-success";
        }
    };

    window.handleStreamError = function () {
        if (streamStatus) {
            streamStatus.textContent = "Camera Unavailable";
            streamStatus.className = "badge bg-danger";
        }
    };

    // -------------------------------------------------------------------
    // Poll /webcam/latest and update UI
    // -------------------------------------------------------------------
    function pollLatestResult() {
        fetch("/webcam/latest")
            .then((res) => res.json())
            .then((data) => {
                updateResultUI(data);
            })
            .catch((err) => {
                console.error("Failed to fetch /webcam/latest:", err);
            });
    }

    function updateResultUI(data) {
        if (!data.face_detected) {
            emotionEmoji.textContent = "😐";
            emotionLabel.textContent = "No face detected";
            confidenceText.textContent = "Confidence: --%";
            return;
        }

        const emotion = data.emotion;
        const confidencePercent = Math.round((data.confidence || 0) * 100);

        emotionEmoji.textContent = emotionToEmoji(emotion);
        emotionLabel.textContent = capitalize(emotion);
        confidenceText.textContent = `Confidence: ${confidencePercent}%`;

        if (probabilityBars) {
            probabilityBars.innerHTML = buildProbabilityBarsHTML(data.probabilities);
        }

        // Update live trend chart with a rolling timestamp label
        if (liveTrendChart) {
            const now = new Date();
            const label = now.toLocaleTimeString("en-US", { hour12: false, minute: "2-digit", second: "2-digit" });
            appendToLiveTrendChart(liveTrendChart, label, confidencePercent, 30);
        }

        lastKnownEmotion = emotion;
    }

    // -------------------------------------------------------------------
    // Stop / Restart Camera
    // -------------------------------------------------------------------
    function stopCamera() {
        fetch("/webcam/stop", { method: "POST" })
            .then(() => {
                if (streamStatus) {
                    streamStatus.textContent = "Stopped";
                    streamStatus.className = "badge bg-secondary";
                }
                if (pollTimer) {
                    clearInterval(pollTimer);
                    pollTimer = null;
                }
                // Blank the image so the browser stops trying to render
                // the now-closed MJPEG stream
                streamImg.src = "";
            })
            .catch((err) => console.error("Failed to stop camera:", err));
    }

    function restartFeed() {
        if (streamStatus) {
            streamStatus.textContent = "Connecting...";
            streamStatus.className = "badge bg-secondary";
        }
        // Cache-bust the stream URL so the browser opens a fresh MJPEG connection
        streamImg.src = "/webcam/stream?t=" + Date.now();

        if (!pollTimer) {
            pollTimer = setInterval(pollLatestResult, POLL_INTERVAL_MS);
        }
    }

    // -------------------------------------------------------------------
    // Initialization
    // -------------------------------------------------------------------
    document.addEventListener("DOMContentLoaded", function () {
        if (typeof createLiveTrendChart === "function") {
            liveTrendChart = createLiveTrendChart("liveTrendChart");
        }

        pollTimer = setInterval(pollLatestResult, POLL_INTERVAL_MS);

        if (stopCameraBtn) {
            stopCameraBtn.addEventListener("click", stopCamera);
        }
        if (restartCameraBtn) {
            restartCameraBtn.addEventListener("click", restartFeed);
        }
    });

    // -------------------------------------------------------------------
    // Release camera when navigating away from this page
    // -------------------------------------------------------------------
    window.addEventListener("beforeunload", function () {
        // Use sendBeacon for a fire-and-forget request that survives
        // page unload (fetch() may be cancelled mid-flight otherwise)
        navigator.sendBeacon("/webcam/stop");
    });
})();
