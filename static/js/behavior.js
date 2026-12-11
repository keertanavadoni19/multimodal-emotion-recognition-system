/**
 * behavior.js
 * ============
 * Behavioral Analysis page interactivity.
 *
 * (Renamed from behaviour.js - behavior.html loads "js/behavior.js", so the
 *  old file name made the script 404 and the page never updated.)
 *
 * Responsibilities:
 *   - Start the MJPEG stream from JS (so load/error handlers always exist)
 *   - Poll /behavior/latest every ~500ms: live frame metrics + session summary
 *   - "Capture Behavior Snapshot" -> POST /behavior/save (shows server message
 *     when there is not enough face data)
 *   - Stop / restart camera, reset metrics
 */

(function () {
    const POLL_INTERVAL_MS = 500;
    let pollTimer = null;

    const $ = (id) => document.getElementById(id);
    const behaviorStream = $("behaviorStream");
    const streamStatus = $("behaviorStreamStatus");
    const behaviorError = $("behaviorError");
    const snapshotError = $("snapshotError");
    const captureSnapshotBtn = $("captureSnapshotBtn");

    function setStatus(text, cls) {
        if (streamStatus) {
            streamStatus.textContent = text;
            streamStatus.className = "badge " + cls;
        }
    }

    function showError(el, msg) {
        if (!el) return;
        if (msg) {
            el.textContent = msg;
            el.classList.remove("d-none");
        } else {
            el.classList.add("d-none");
        }
    }

    function fmtPct(v) {
        return v === null || v === undefined ? "--" : Math.round(v * 100) + "%";
    }

    function fmtDeg(v) {
        return typeof v === "number" ? v.toFixed(1) + "°" : "--";
    }

    // -------------------------------------------------------------------
    // Stream handling
    // -------------------------------------------------------------------
    function startStream() {
        if (!behaviorStream) return;
        setStatus("Connecting...", "bg-secondary");
        showError(behaviorError, null);
        behaviorStream.onload = function () { setStatus("Live", "bg-success"); };
        behaviorStream.onerror = function () {
            setStatus("Camera Unavailable", "bg-danger");
            // Fetch the JSON error the server returned for the stream (503).
            fetch(behaviorStream.dataset.src, { method: "GET" })
                .then((res) => (res.headers.get("content-type") || "").includes("json") ? res.json() : null)
                .then((data) => { if (data && data.error) showError(behaviorError, data.error); })
                .catch(() => {});
        };
        behaviorStream.src = behaviorStream.dataset.src + "?t=" + Date.now();
        if (!pollTimer) pollTimer = setInterval(poll, POLL_INTERVAL_MS);
    }

    function stopStream() {
        fetch("/behavior/stop", { method: "POST" })
            .then(() => {
                setStatus("Stopped", "bg-secondary");
                behaviorStream.removeAttribute("src");
                if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
            })
            .catch((err) => console.error("Failed to stop camera:", err));
    }

    // -------------------------------------------------------------------
    // Polling
    // -------------------------------------------------------------------
    function poll() {
        fetch("/behavior/latest")
            .then((res) => res.json())
            .then(updateUI)
            .catch((err) => console.error("Failed to fetch /behavior/latest:", err));
    }

    function setBadge(id, iconId, state, yesText, noText, iconYes, iconNo) {
        const el = $(id);
        const icon = $(iconId);
        if (!el) return;
        if (state === null) {
            el.textContent = "No Face";
            el.className = "metric-status-badge status-neutral";
            if (icon) { icon.className = iconNo + " fs-2 text-muted"; icon.style.color = ""; }
        } else if (state) {
            el.textContent = yesText;
            el.className = "metric-status-badge status-positive";
            if (icon) { icon.className = iconYes + " fs-2"; icon.style.color = "var(--accent-success)"; }
        } else {
            el.textContent = noText;
            el.className = "metric-status-badge status-negative";
            if (icon) { icon.className = iconNo + " fs-2"; icon.style.color = "var(--accent-danger)"; }
        }
    }

    function updateUI(data) {
        if (data.mediapipe_error) showError(behaviorError, data.mediapipe_error);

        const frame = data.frame;
        const face = frame && frame.face_detected;

        // ---- live, per-frame indicators ----
        setBadge("eyeContactStatus", "eyeContactIcon", face ? frame.eye_contact : null,
                 "Eye Contact: Yes", "Eye Contact: No", "bi bi-eye-fill", "bi bi-eye-slash-fill");
        setBadge("smileStatus", "smileIcon", face ? frame.is_smiling : null,
                 "Smiling: Yes", "Smiling: No", "bi bi-emoji-laughing-fill", "bi bi-emoji-neutral");

        const pose = face ? frame.head_pose : null;
        $("poseYaw").textContent = pose ? fmtDeg(pose.yaw) : "--";
        $("posePitch").textContent = pose ? fmtDeg(pose.pitch) : "--";
        $("poseRoll").textContent = pose ? fmtDeg(pose.roll) : "--";

        // ---- session summary ----
        const s = data.summary || {};
        const statusEl = $("summaryStatus");
        if (statusEl) {
            if (s.status === "ok") {
                statusEl.textContent = `Summary over ${s.duration_sec}s (${s.face_frames} face frames).`;
                statusEl.className = "text-success small mb-2";
            } else {
                statusEl.textContent = s.message || "Waiting for video...";
                statusEl.className = "text-muted small mb-2";
            }
        }
        $("sumEyeContact").textContent = fmtPct(s.eye_contact_ratio);
        $("sumSmile").textContent = fmtPct(s.smile_ratio);
        $("sumFacePresence").textContent = s.frames_analyzed ? fmtPct(s.face_presence_ratio) : "--";
        $("sumHeadMovement").textContent = typeof s.head_movement_deg === "number" ? s.head_movement_deg.toFixed(1) + "°/f" : "--";
        $("sumFrames").textContent = s.frames_analyzed ?? "--";
        $("sumDuration").textContent = s.duration_sec ? s.duration_sec.toFixed(0) + "s" : "--";

        $("blinkCountValue").textContent = s.blink_count ?? "--";
        $("blinkRateValue").textContent = typeof s.blink_rate_per_min === "number"
            ? s.blink_rate_per_min.toFixed(1) : "--";
        captureSnapshotBtn.disabled = s.status !== "ok";
    }

    // -------------------------------------------------------------------
    // Snapshot
    // -------------------------------------------------------------------
    function captureSnapshot() {
        showError(snapshotError, null);
        captureSnapshotBtn.disabled = true;
        const original = captureSnapshotBtn.innerHTML;
        captureSnapshotBtn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Saving...';
        fetch("/behavior/save", { method: "POST" })
            .then((res) => res.json().then((body) => ({ ok: res.ok, body })))
            .then(({ ok, body }) => {
                if (ok) showToast();
                else showError(snapshotError, body.error || "Could not save snapshot.");
            })
            .catch((err) => showError(snapshotError, "Failed to save snapshot: " + err))
            .finally(() => {
                captureSnapshotBtn.disabled = false;
                captureSnapshotBtn.innerHTML = original;
            });
    }

    function showToast() {
        const toast = $("snapshotSavedToast");
        if (!toast) return;
        toast.classList.remove("d-none");
        setTimeout(() => toast.classList.add("d-none"), 2500);
    }

    // -------------------------------------------------------------------
    // Init
    // -------------------------------------------------------------------
    if (captureSnapshotBtn) captureSnapshotBtn.addEventListener("click", captureSnapshot);
    if ($("stopBehaviorCameraBtn")) $("stopBehaviorCameraBtn").addEventListener("click", stopStream);
    if ($("restartBehaviorCameraBtn")) $("restartBehaviorCameraBtn").addEventListener("click", startStream);
    if ($("resetBehaviorBtn")) {
        $("resetBehaviorBtn").addEventListener("click", function () {
            fetch("/behavior/reset", { method: "POST" }).then(poll);
        });
    }

    startStream();

    window.addEventListener("beforeunload", function () {
        navigator.sendBeacon("/behavior/stop");
    });
})();
