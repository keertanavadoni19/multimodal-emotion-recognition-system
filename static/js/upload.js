/**
 * upload.js
 * ==========
 * Upload Video page interactivity.
 *
 * Responsibilities:
 *   - Drag-and-drop + click-to-browse file selection
 *   - Upload the video via POST /video/upload -> get job_id
 *   - Poll GET /video/status/<job_id> to drive the progress bar
 *   - On completion, fetch GET /video/timeline/<job_id> and render
 *     the emotion timeline + distribution charts + summary card
 */

(function () {
    const POLL_INTERVAL_MS = 1000;
    const MAX_FILE_SIZE_MB = 200;
    const ALLOWED_EXTENSIONS = ["mp4", "avi", "mov", "mkv"];

    let selectedFile = null;
    let currentJobId = null;
    let statusPollTimer = null;
    let timelineChartRef = null;
    let distributionChartRef = null;

    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("videoFileInput");
    const selectedFileInfo = document.getElementById("selectedFileInfo");
    const fileNameEl = document.getElementById("fileName");
    const fileSizeEl = document.getElementById("fileSize");
    const uploadBtn = document.getElementById("uploadBtn");
    const progressContainer = document.getElementById("progressContainer");
    const progressBar = document.getElementById("progressBar");
    const progressPercent = document.getElementById("progressPercent");
    const progressLabel = document.getElementById("progressLabel");
    const uploadError = document.getElementById("uploadError");
    const summaryCard = document.getElementById("summaryCard");
    const summaryDuration = document.getElementById("summaryDuration");
    const summaryDominant = document.getElementById("summaryDominant");
    const summaryFrames = document.getElementById("summaryFrames");
    const timelineEmptyState = document.getElementById("timelineEmptyState");

    // -------------------------------------------------------------------
    // File selection (drag-drop + click)
    // -------------------------------------------------------------------
    if (dropZone) {
        dropZone.addEventListener("click", () => fileInput.click());

        dropZone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });

        dropZone.addEventListener("dragleave", () => {
            dropZone.classList.remove("drag-over");
        });

        dropZone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
            if (e.dataTransfer.files.length > 0) {
                handleFileSelection(e.dataTransfer.files[0]);
            }
        });
    }

    if (fileInput) {
        fileInput.addEventListener("change", (e) => {
            if (e.target.files.length > 0) {
                handleFileSelection(e.target.files[0]);
            }
        });
    }

    function handleFileSelection(file) {
        hideError();

        const ext = file.name.split(".").pop().toLowerCase();
        if (!ALLOWED_EXTENSIONS.includes(ext)) {
            showError(`Unsupported file type ".${ext}". Allowed: ${ALLOWED_EXTENSIONS.join(", ")}`);
            return;
        }

        const sizeMB = file.size / (1024 * 1024);
        if (sizeMB > MAX_FILE_SIZE_MB) {
            showError(`File too large (${sizeMB.toFixed(1)}MB). Max allowed is ${MAX_FILE_SIZE_MB}MB.`);
            return;
        }

        selectedFile = file;
        fileNameEl.textContent = file.name;
        fileSizeEl.textContent = `${sizeMB.toFixed(1)} MB`;
        selectedFileInfo.classList.remove("d-none");
        uploadBtn.disabled = false;
    }

    // -------------------------------------------------------------------
    // Upload + processing flow
    // -------------------------------------------------------------------
    if (uploadBtn) {
        uploadBtn.addEventListener("click", startUpload);
    }

    function startUpload() {
        if (!selectedFile) return;

        hideError();
        uploadBtn.disabled = true;
        uploadBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Uploading...';

        const formData = new FormData();
        formData.append("video", selectedFile);

        fetch("/video/upload", { method: "POST", body: formData })
            .then((res) => res.json())
            .then((data) => {
                if (data.error) {
                    showError(data.error);
                    resetUploadButton();
                    return;
                }

                currentJobId = data.job_id;
                showProgress();
                statusPollTimer = setInterval(pollJobStatus, POLL_INTERVAL_MS);
            })
            .catch((err) => {
                showError("Upload failed: " + err.message);
                resetUploadButton();
            });
    }

    function pollJobStatus() {
        if (!currentJobId) return;

        fetch(`/video/status/${currentJobId}`)
            .then((res) => res.json())
            .then((data) => {
                if (data.error) {
                    clearInterval(statusPollTimer);
                    showError(data.error);
                    resetUploadButton();
                    return;
                }

                updateProgressUI(data.progress, data.status);

                if (data.status === "completed") {
                    clearInterval(statusPollTimer);
                    fetchTimelineResults();
                } else if (data.status === "error") {
                    clearInterval(statusPollTimer);
                    showError("Processing failed: " + (data.error || "Unknown error"));
                    resetUploadButton();
                }
            })
            .catch((err) => {
                console.error("Status poll failed:", err);
            });
    }

    function fetchTimelineResults() {
        progressLabel.textContent = "Finalizing results...";

        fetch(`/video/timeline/${currentJobId}`)
            .then((res) => res.json())
            .then((data) => {
                if (data.error) {
                    showError(data.error);
                    resetUploadButton();
                    return;
                }

                renderVideoResults(data.timeline, data.summary);
                progressContainer.classList.add("d-none");
                resetUploadButton("Analyze Another Video");
            })
            .catch((err) => {
                showError("Failed to load results: " + err.message);
                resetUploadButton();
            });
    }

    // -------------------------------------------------------------------
    // Render timeline, distribution chart, and summary card
    // -------------------------------------------------------------------
    function renderVideoResults(timeline, summary) {
        summaryDuration.textContent = `${summary.duration_sec}s`;
        summaryDominant.textContent = summary.dominant_emotion ? capitalize(summary.dominant_emotion) : "No face detected";
        summaryFrames.textContent = summary.total_sampled_frames;
        summaryCard.classList.remove("d-none");
        renderAudioResults(summary);

        // Charts last, so a charting problem never hides the results above.
        try {
            timelineChartRef = renderTimelineChart("timelineChart", timeline, timelineChartRef);
            if (summary.emotion_distribution && Object.keys(summary.emotion_distribution).length > 0) {
                distributionChartRef = renderDoughnutChart("distributionChart", summary.emotion_distribution, distributionChartRef);
            }
        } catch (err) {
            console.error("Chart rendering failed:", err);
        }
    }

    function renderAudioResults(summary) {
        const card = document.getElementById("audioCard");
        if (!card) return;
        const notice = document.getElementById("audioNotice");
        const notes = [];

        document.getElementById("audioEmotion").textContent =
            summary.voice_emotion ? capitalize(summary.voice_emotion) + " " + emotionToEmoji(summary.voice_emotion) : "--";
        document.getElementById("audioConfidence").textContent =
            typeof summary.voice_confidence === "number" ? Math.round(summary.voice_confidence * 100) + "%" : "--";
        document.getElementById("audioTranscription").textContent =
            summary.transcription ? `"${summary.transcription}"` : "--";

        if (summary.audio_status === "no_audio") notes.push("This video has no audio track.");
        else if (summary.audio_status === "error") notes.push(summary.audio_error || "Audio extraction failed.");
        if (summary.voice_error) notes.push("Speech emotion: " + summary.voice_error);
        if (summary.transcription_error) notes.push("Transcription: " + summary.transcription_error);

        notice.textContent = notes.join(" ");
        notice.classList.toggle("d-none", notes.length === 0);

        const saved = summary.saved_for_fusion || [];
        document.getElementById("savedForFusion").textContent =
            saved.length ? "Saved for Feature Fusion: " + saved.join(", ") : "Nothing from this video could be saved for fusion.";
        card.classList.remove("d-none");
    }

    // -------------------------------------------------------------------
    // UI helpers
    // -------------------------------------------------------------------
    function showProgress() {
        progressContainer.classList.remove("d-none");
        progressLabel.textContent = "Processing frames...";
        progressBar.style.width = "0%";
        progressPercent.textContent = "0%";
    }

    function updateProgressUI(percent, status) {
        const p = Math.round(percent || 0);
        progressBar.style.width = p + "%";
        progressPercent.textContent = p + "%";
        if (status === "processing") {
            progressLabel.textContent = p < 80 ? "Processing frames..." : "Analyzing audio track...";
        }
    }

    function showError(message) {
        uploadError.textContent = message;
        uploadError.classList.remove("d-none");
    }

    function hideError() {
        uploadError.classList.add("d-none");
    }

    function resetUploadButton(label) {
        uploadBtn.disabled = !selectedFile;
        uploadBtn.innerHTML = `<i class="bi bi-upload me-1"></i> ${label || "Analyze Video"}`;
    }
})();
