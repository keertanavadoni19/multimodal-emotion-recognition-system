/**
 * speech.js
 * ==========
 * Speech Emotion Recognition + Speech-to-Text page interactivity.
 *
 * Responsibilities:
 *   - Request microphone access and record audio via MediaRecorder API
 *   - Show a recording timer + pulsing indicator while recording
 *   - Provide playback of the recorded clip before submitting
 *   - POST the recorded audio blob to /speech/analyze
 *   - Render both the Speech Emotion result and the Speech-to-Text
 *     transcription result independently (one can succeed while the
 *     other fails)
 *
 * FIX (secure-context detection): startRecording() previously gated
 * microphone access purely on window.isSecureContext. That single
 * browser-computed flag can incorrectly report false on genuine
 * localhost/127.0.0.1 origins in several real situations (VS Code's
 * Simple Browser / Live Preview webview, certain antivirus/firewall
 * HTTP proxies, browser security policies, or IP-literal loopback bugs
 * in some Chromium builds) — causing the app to falsely block
 * microphone access even when correctly opened at localhost.
 *
 * This has been replaced with isPrivilegedContext(), which explicitly
 * checks location.protocol/location.hostname against the spec-defined
 * secure-context rules (https:, localhost/*.localhost, the full
 * 127.0.0.0/8 loopback range, ::1, and file:), falling back to
 * window.isSecureContext only as a secondary signal rather than the
 * sole authority. Remote/LAN IP addresses (e.g. 192.168.x.x) still
 * correctly fail this check and are still blocked, per requirement 6.
 */

(function () {
    let mediaRecorder = null;
    let audioChunks = [];
    let recordedBlob = null;
    let recordingStartTime = null;
    let timerInterval = null;
    let mediaStream = null;

    const recordIndicator = document.getElementById("recordIndicator");
    const recordTimer = document.getElementById("recordTimer");
    const startRecordBtn = document.getElementById("startRecordBtn");
    const stopRecordBtn = document.getElementById("stopRecordBtn");
    const recordError = document.getElementById("recordError");
    const playbackContainer = document.getElementById("playbackContainer");
    const audioPlayback = document.getElementById("audioPlayback");
    const analyzeAudioBtn = document.getElementById("analyzeAudioBtn");
    const analyzingSpinner = document.getElementById("analyzingSpinner");

    const speechEmotionEmpty = document.getElementById("speechEmotionEmpty");
    const speechEmotionResult = document.getElementById("speechEmotionResult");
    const speechEmotionEmoji = document.getElementById("speechEmotionEmoji");
    const speechEmotionLabel = document.getElementById("speechEmotionLabel");
    const speechConfidenceText = document.getElementById("speechConfidenceText");
    const speechProbabilityBars = document.getElementById("speechProbabilityBars");
    const dimArousal = document.getElementById("dimArousal");
    const dimDominance = document.getElementById("dimDominance");
    const dimValence = document.getElementById("dimValence");

    const transcriptionEmpty = document.getElementById("transcriptionEmpty");
    const transcriptionResult = document.getElementById("transcriptionResult");
    const transcriptionText = document.getElementById("transcriptionText");
    const transcriptionErrorBox = document.getElementById("transcriptionErrorBox");

    // -------------------------------------------------------------------
    // FIX: Robust secure-context detection.
    //
    // Explicitly checks the actual hostname/protocol against the
    // spec-defined secure-context rules, instead of relying solely on
    // window.isSecureContext (which can be wrong in some browser/OS/
    // extension configurations even on genuine localhost origins).
    // -------------------------------------------------------------------
    function isPrivilegedContext() {
        const hostname = window.location.hostname;
        const protocol = window.location.protocol;

        // Any HTTPS origin is always a secure context.
        if (protocol === "https:") return true;

        // Exact "localhost" or any "*.localhost" subdomain.
        if (hostname === "localhost" || hostname.endsWith(".localhost")) return true;

        // Entire IPv4 loopback range 127.0.0.0/8 (127.0.0.1 is the
        // common case, but the whole /8 block is loopback).
        if (/^127(\.\d{1,3}){3}$/.test(hostname)) return true;

        // IPv6 loopback address, with or without bracket notation.
        if (hostname === "::1" || hostname === "[::1]") return true;

        // Local file access (rare here, but a legitimate secure context).
        if (protocol === "file:") return true;

        // Secondary fallback: trust the browser's own flag if none of
        // the explicit patterns matched, in case of some other
        // legitimate secure-context configuration.
        if (window.isSecureContext) return true;

        return false;
    }

    // -------------------------------------------------------------------
    // Wire up buttons defensively — guard against a missing element
    // (e.g. if this script is ever loaded on the wrong page) instead of
    // throwing and silently aborting the rest of the script.
    // -------------------------------------------------------------------
    if (startRecordBtn) {
        startRecordBtn.addEventListener("click", startRecording);
    } else {
        console.error("speech.js: #startRecordBtn not found in DOM.");
    }

    if (stopRecordBtn) {
        stopRecordBtn.addEventListener("click", stopRecording);
    }

    // -------------------------------------------------------------------
    // Start Recording
    // -------------------------------------------------------------------
    function startRecording() {
        hideRecordError();

        // ---- FIX: use the robust, explicit check instead of the raw
        // window.isSecureContext flag alone ----
        if (!isPrivilegedContext()) {
            showRecordError(
                "Microphone access requires a secure context. Please open this app " +
                "at http://localhost:5000 or http://127.0.0.1:5000 — not a network " +
                "IP address (e.g. http://192.168.x.x:5000 will NOT work for mic access)."
            );
            return;
        }

        if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
            showRecordError(
                "Your browser does not support microphone recording (getUserMedia " +
                "is unavailable). Please use an up-to-date version of Chrome or Edge."
            );
            return;
        }

        if (typeof window.MediaRecorder === "undefined") {
            showRecordError(
                "Your browser does not support the MediaRecorder API. " +
                "Please use an up-to-date version of Chrome or Edge."
            );
            return;
        }

        navigator.mediaDevices.getUserMedia({ audio: true })
            .then((stream) => {
                mediaStream = stream;
                audioChunks = [];

                // Use webm/opus if supported (Chrome/Edge default), otherwise
                // let the browser pick its default supported mime type
                const mimeType = MediaRecorder.isTypeSupported("audio/webm")
                    ? "audio/webm"
                    : "";

                try {
                    mediaRecorder = mimeType
                        ? new MediaRecorder(stream, { mimeType })
                        : new MediaRecorder(stream);
                } catch (recorderErr) {
                    showRecordError("Failed to initialize audio recorder: " + recorderErr.message);
                    console.error("MediaRecorder construction error:", recorderErr);
                    stream.getTracks().forEach((track) => track.stop());
                    return;
                }

                mediaRecorder.addEventListener("dataavailable", (e) => {
                    if (e.data.size > 0) audioChunks.push(e.data);
                });

                mediaRecorder.addEventListener("stop", onRecordingStopped);

                mediaRecorder.start();
                recordingStartTime = Date.now();

                recordIndicator.classList.add("recording");
                startRecordBtn.classList.add("d-none");
                stopRecordBtn.classList.remove("d-none");
                playbackContainer.classList.add("d-none");

                timerInterval = setInterval(updateTimerDisplay, 200);
            })
            .catch((err) => {
                // Handles: permission denied, no microphone device found,
                // device already in use by another application, etc.
                let message = "Microphone access denied or unavailable. Please allow " +
                               "microphone permissions in your browser and try again.";

                if (err.name === "NotFoundError") {
                    message = "No microphone was found on this device. Please connect a " +
                               "microphone and try again.";
                } else if (err.name === "NotAllowedError" || err.name === "SecurityError") {
                    message = "Microphone permission was denied. Click the padlock/camera " +
                               "icon in your browser's address bar to allow microphone access.";
                } else if (err.name === "NotReadableError") {
                    message = "Your microphone is already in use by another application. " +
                               "Close other apps using the mic (e.g. Zoom, Teams) and try again.";
                }

                showRecordError(message);
                console.error("getUserMedia error:", err);
            });
    }

    function stopRecording() {
        if (mediaRecorder && mediaRecorder.state !== "inactive") {
            mediaRecorder.stop();
        }
        if (mediaStream) {
            mediaStream.getTracks().forEach((track) => track.stop());
        }
        clearInterval(timerInterval);

        recordIndicator.classList.remove("recording");
        startRecordBtn.classList.remove("d-none");
        stopRecordBtn.classList.add("d-none");
    }

    function onRecordingStopped() {
        if (audioChunks.length === 0) {
            showRecordError("No audio was captured. Please try recording again.");
            return;
        }
        recordedBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        const audioUrl = URL.createObjectURL(recordedBlob);
        audioPlayback.src = audioUrl;
        playbackContainer.classList.remove("d-none");
    }

    function updateTimerDisplay() {
        const elapsedMs = Date.now() - recordingStartTime;
        const totalSeconds = Math.floor(elapsedMs / 1000);
        const minutes = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
        const seconds = String(totalSeconds % 60).padStart(2, "0");
        recordTimer.textContent = `${minutes}:${seconds}`;
    }

    // -------------------------------------------------------------------
    // Analyze recorded audio
    // -------------------------------------------------------------------
    if (analyzeAudioBtn) {
        analyzeAudioBtn.addEventListener("click", analyzeRecording);
    }

    function analyzeRecording() {
        if (!recordedBlob) {
            showRecordError("No recording available to analyze. Please record audio first.");
            return;
        }

        analyzingSpinner.classList.remove("d-none");
        analyzeAudioBtn.disabled = true;

        const formData = new FormData();
        const filename = "recording." + (recordedBlob.type.includes("webm") ? "webm" : "wav");
        formData.append("audio", recordedBlob, filename);

        fetch("/speech/analyze", { method: "POST", body: formData })
            .then((res) => {
                if (!res.ok) {
                    return res.json().then((errData) => {
                        throw new Error(errData.error || `Server returned status ${res.status}`);
                    });
                }
                return res.json();
            })
            .then((data) => {
                analyzingSpinner.classList.add("d-none");
                analyzeAudioBtn.disabled = false;

                renderSpeechEmotionResult(data.emotion);
                renderTranscriptionResult(data.transcription);
            })
            .catch((err) => {
                analyzingSpinner.classList.add("d-none");
                analyzeAudioBtn.disabled = false;
                showRecordError("Analysis request failed: " + err.message);
                console.error("Analyze request error:", err);
            });
    }

    // -------------------------------------------------------------------
    // Render Speech Emotion result
    // -------------------------------------------------------------------
    function renderSpeechEmotionResult(emotionData) {
        if (!emotionData || emotionData.error) {
            speechEmotionEmpty.textContent = (emotionData && emotionData.error) ||
                "Speech emotion analysis failed. Please try recording again.";
            speechEmotionEmpty.classList.remove("d-none");
            speechEmotionResult.classList.add("d-none");
            return;
        }

        speechEmotionEmpty.classList.add("d-none");
        speechEmotionResult.classList.remove("d-none");

        speechEmotionEmoji.textContent = emotionToEmoji(emotionData.emotion);
        speechEmotionLabel.textContent = capitalize(emotionData.emotion);
        speechConfidenceText.textContent = `Confidence: ${Math.round(emotionData.confidence * 100)}%`;

        speechProbabilityBars.innerHTML = buildProbabilityBarsHTML(emotionData.probabilities);

        const dims = emotionData.raw_dimensions || {};
        dimArousal.textContent = dims.arousal !== undefined ? dims.arousal.toFixed(2) : "--";
        dimDominance.textContent = dims.dominance !== undefined ? dims.dominance.toFixed(2) : "--";
        dimValence.textContent = dims.valence !== undefined ? dims.valence.toFixed(2) : "--";
    }

    // -------------------------------------------------------------------
    // Render Speech-to-Text result
    // -------------------------------------------------------------------
    function renderTranscriptionResult(transcriptionData) {
        transcriptionErrorBox.classList.add("d-none");

        if (!transcriptionData || !transcriptionData.success) {
            transcriptionResult.classList.add("d-none");
            transcriptionEmpty.classList.add("d-none");
            transcriptionErrorBox.textContent = (transcriptionData && transcriptionData.error) ||
                "Could not transcribe the audio.";
            transcriptionErrorBox.classList.remove("d-none");
            return;
        }

        transcriptionEmpty.classList.add("d-none");
        transcriptionResult.classList.remove("d-none");
        transcriptionText.textContent = `"${transcriptionData.text}"`;
    }

    // -------------------------------------------------------------------
    // Error helpers
    // -------------------------------------------------------------------
    function showRecordError(message) {
        recordError.textContent = message;
        recordError.classList.remove("d-none");
    }

    function hideRecordError() {
        recordError.classList.add("d-none");
    }

    // -------------------------------------------------------------------
    // Cleanup: stop any active mic stream when leaving the page
    // -------------------------------------------------------------------
    window.addEventListener("beforeunload", function () {
        if (mediaStream) {
            mediaStream.getTracks().forEach((track) => track.stop());
        }
    });
})();