/**
 * behavior.js
 * ============
 * Behavioral Analysis page interactivity.
 *
 * Responsibilities:
 *   - Handle MJPEG stream load/error events for the behavior feed
 *   - Poll /behavior/latest every ~500ms to update eye contact, head
 *     pose, blink rate, and smile detection displays
 *   - Handle "Capture Behavior Snapshot" -> POST /behavior/save
 *   - Handle "Stop Camera"
 *   - Release the camera via /behavior/stop when navigating away
 */

(function () {
    const POLL_INTERVAL_MS = 500;

    let pollTimer = null;

    const behaviorStream = document.getElementById("behaviorStream");
    const behaviorStreamStatus = document.getElementById("behaviorStreamStatus");
    const stopBehaviorCameraBtn = document.getElementById("stopBehaviorCameraBtn");
    const captureSnapshotBtn = document.getElementById("captureSnapshotBtn");

    const eyeContactStatus = document.getElementById("eyeContactStatus");
    const eyeContactIcon = document.getElementById("eyeContactIcon");
    const poseYaw = document.getElementById("poseYaw");
    const posePitch = document.getElementById("posePitch");
    const poseRoll = document.getElementById("poseRoll");
    const blinkRateValue = document.getElementById("blinkRateValue");
    const blinkCountValue = document.getElementById("blinkCountValue");
    const smileStatus = document.getElementById("smileStatus");
    const smileIcon = document.getElementById("smileIcon");
    const snapshotSavedToast = document.getElementById("snapshotSavedToast");

    // -------------------------------------------------------------------
    // Stream load/error handlers
    // -------------------------------------------------------------------
    window.handleBehaviorStreamError = function () {
        if (behaviorStreamStatus) {
            behaviorStreamStatus.textContent = "Camera Unavailable";
            behaviorStreamStatus.className = "badge bg-danger";
        }
    };

    window.handleBehaviorStreamLoad = function () {
        if (behaviorStreamStatus) {
            behaviorStreamStatus.textContent = "Live";
            behaviorStreamStatus.className = "badge bg-success";
        }
    };

    // -------------------------------------------------------------------
    // Poll /behavior/latest and update UI
    // -------------------------------------------------------------------
    function pollLatestBehavior() {
        fetch("/behavior/latest")
            .then((res) => res.json())
            .then((data) => updateBehaviorUI(data))
            .catch((err) => console.error("Failed to fetch /behavior/latest:", err));
    }

    function updateBehaviorUI(data) {
        if (!data.face_detected) {
            eyeContactStatus.textContent = "No Face";
            eyeContactStatus.className = "metric-status-badge status-neutral";
            eyeContactIcon.className = "bi bi-eye-slash fs-2 text-muted";
            smileStatus.textContent = "No Face";
            smileStatus.className = "metric-status-badge status-neutral";
            smileIcon.className = "bi bi-emoji-neutral fs-2 text-muted";
            return;
        }

        // ---- Eye Contact ----
        if (data.eye_contact) {
            eyeContactStatus.textContent = "Eye Contact: Yes";
            eyeContactStatus.className = "metric-status-badge status-positive";
            eyeContactIcon.className = "bi bi-eye-fill fs-2";
            eyeContactIcon.style.color = "var(--accent-success)";
        } else {
            eyeContactStatus.textContent = "Eye Contact: No";
            eyeContactStatus.className = "metric-status-badge status-negative";
            eyeContactIcon.className = "bi bi-eye-slash-fill fs-2";
            eyeContactIcon.style.color = "var(--accent-danger)";
        }

        // ---- Head Pose ----
        const pose = data.head_pose || { yaw: 0, pitch: 0, roll: 0 };
        poseYaw.textContent = `${pose.yaw.toFixed(1)}°`;
        posePitch.textContent = `${pose.pitch.toFixed(1)}°`;
        poseRoll.textContent = `${pose.roll.toFixed(1)}°`;

        // ---- Blink Rate ----
        blinkRateValue.textContent = (data.blink_rate_per_min || 0).toFixed(1);
        blinkCountValue.textContent = data.blink_count || 0;

        // ---- Smile ----
        if (data.is_smiling) {
            smileStatus.textContent = "Smiling: Yes";
            smileStatus.className = "metric-status-badge status-positive";
            smileIcon.className = "bi bi-emoji-laughing-fill fs-2";
            smileIcon.style.color = "var(--accent-success)";
        } else {
            smileStatus.textContent = "Smiling: No";
            smileStatus.className = "metric-status-badge status-neutral";
            smileIcon.className = "bi bi-emoji-neutral fs-2";
            smileIcon.style.color = "var(--text-muted)";
        }
    }

    // -------------------------------------------------------------------
    // Capture Snapshot
    // -------------------------------------------------------------------
    if (captureSnapshotBtn) {
        captureSnapshotBtn.addEventListener("click", function () {
            captureSnapshotBtn.disabled = true;
            captureSnapshotBtn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Saving...';

            fetch("/behavior/save", { method: "POST" })
                .then((res) => res.json())
                .then(() => {
                    captureSnapshotBtn.disabled = false;
                    captureSnapshotBtn.innerHTML = '<i class="bi bi-camera-fill"></i> Capture Behavior Snapshot';
                    showToast();
                })
                .catch((err) => {
                    captureSnapshotBtn.disabled = false;
                    captureSnapshotBtn.innerHTML = '<i class="bi bi-camera-fill"></i> Capture Behavior Snapshot';
                    console.error("Failed to save snapshot:", err);
                });
        });
    }

    function showToast() {
        snapshotSavedToast.classList.remove("d-none");
        setTimeout(() => {
            snapshotSavedToast.classList.add("d-none");
        }, 2500);
    }

    // -------------------------------------------------------------------
    // Stop Camera
    // -------------------------------------------------------------------
    if (stopBehaviorCameraBtn) {
        stopBehaviorCameraBtn.addEventListener("click", function () {
            fetch("/behavior/stop", { method: "POST" })
                .then(() => {
                    behaviorStreamStatus.textContent = "Stopped";
                    behaviorStreamStatus.className = "badge bg-secondary";
                    if (pollTimer) {
                        clearInterval(pollTimer);
                        pollTimer = null;
                    }
                    behaviorStream.src = "";
                })
                .catch((err) => console.error("Failed to stop camera:", err));
        });
    }

    // -------------------------------------------------------------------
    // Initialization
    // -------------------------------------------------------------------
    document.addEventListener("DOMContentLoaded", function () {
        pollTimer = setInterval(pollLatestBehavior, POLL_INTERVAL_MS);
    });

    window.addEventListener("beforeunload", function () {
        navigator.sendBeacon("/behavior/stop");
    });
})();