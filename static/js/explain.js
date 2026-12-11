/**
 * explain.js
 * ===========
 * Explainable AI page (SHAP + LIME for text, face and speech).
 *
 * - Polls /explain/available to enable buttons for modalities that have
 *   been analysed.
 * - One shared runner for all six explanations: guards against double
 *   clicks, shows a spinner, and handles the three response kinds:
 *     HTTP 400/503 {error}            -> precondition / model problem
 *     HTTP 200 {success:false,message} -> explanation could not be computed
 *     HTTP 200 {success:true,...}      -> render chart + top features
 *
 * FIX: the previous LIME-face handler passed errorId:"limeFaceResult" and
 * no resultId, so resultBox was null and the result never displayed.
 */

(function () {
    const EXPLANATIONS = [
        { key: "text_shap", url: "/explain/text/shap", prefix: "shapText" },
        { key: "text_lime", url: "/explain/text/lime", prefix: "limeText" },
        { key: "face_shap", url: "/explain/face/shap", prefix: "shapFace" },
        { key: "face_lime", url: "/explain/face/lime", prefix: "limeFace" },
        { key: "speech_shap", url: "/explain/speech/shap", prefix: "shapSpeech" },
        { key: "speech_lime", url: "/explain/speech/lime", prefix: "limeSpeech" },
    ];

    const el = (id) => document.getElementById(id);

    function cap(s) {
        return typeof capitalize === "function" ? capitalize(s) : String(s || "");
    }

    function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }

    // -------------------------------------------------------------------
    // Availability
    // -------------------------------------------------------------------
    function refreshAvailability() {
        fetch("/explain/available")
            .then((res) => res.json())
            .then((data) => {
                EXPLANATIONS.forEach(({ key, prefix }) => {
                    const badge = el(prefix + "Badge");
                    const btn = el(prefix + "Btn");
                    const ok = !!data[key];
                    if (badge) {
                        badge.textContent = ok ? "Ready" : "Not Available";
                        badge.className = "badge " + (ok ? "bg-success" : "bg-secondary");
                    }
                    if (btn && btn.dataset.generating !== "true") btn.disabled = !ok;
                });
            })
            .catch((err) => console.error("Failed to fetch /explain/available:", err));
    }

    // -------------------------------------------------------------------
    // Rendering
    // -------------------------------------------------------------------
    function summaryLine(data) {
        const label = data.predicted_label || data.predicted_emotion;
        const prob = data.probability ?? data.confidence;
        const parts = [`Explaining <strong>${escapeHtml(cap(label))}</strong>`];
        if (typeof prob === "number") parts.push(`model probability ${Math.round(prob * 100)}%`);
        if (typeof data.base_value === "number") {
            parts.push(`${escapeHtml(data.base_value_label || "SHAP base value")} ${data.base_value.toFixed(3)}`);
        }
        if (data.modality === "speech" && data.duration_sec) {
            parts.push(`${data.duration_sec} s ${escapeHtml(data.audio_source || "")} recording`.replace("  ", " "));
        }
        if (typeof data.local_fit_r2 === "number") parts.push(`LIME local fit R² ${data.local_fit_r2.toFixed(2)}`);
        if (data.num_superpixels) parts.push(`${data.num_superpixels} superpixels`);
        return parts.join(" · ");
    }

    function featuresHtml(features) {
        if (!Array.isArray(features) || !features.length) return "";
        const fmt = (v) => {
            const a = Math.abs(v);
            if (a === 0) return "0";
            return a < 0.001 ? v.toExponential(2) : v.toFixed(4);
        };
        return features.map((f) => {
            const positive = f.value >= 0;
            return `<li><span class="xai-feature">${escapeHtml(f.feature)}</span>` +
                `<span class="xai-value ${positive ? "xai-pos" : "xai-neg"}">${positive ? "+" : ""}${fmt(f.value)}</span></li>`;
        }).join("");
    }

    function render(prefix, data) {
        el(prefix + "Img").src = data.plot_base64;
        el(prefix + "Summary").innerHTML = summaryLine(data);
        el(prefix + "Features").innerHTML = featuresHtml(data.top_features);
    }

    // -------------------------------------------------------------------
    // Runner
    // -------------------------------------------------------------------
    function run({ url, prefix }) {
        const btn = el(prefix + "Btn");
        if (!btn || btn.dataset.generating === "true") return;
        btn.dataset.generating = "true";
        btn.disabled = true;

        const spinner = el(prefix + "Spinner");
        const errorBox = el(prefix + "Error");
        const resultBox = el(prefix + "Result");
        errorBox.classList.add("d-none");
        resultBox.classList.add("d-none");
        spinner.classList.remove("d-none");

        const showError = (msg) => {
            errorBox.textContent = msg;
            errorBox.classList.remove("d-none");
        };

        fetch(url, { method: "POST" })
            .then((res) => res.json().catch(() => ({ error: `Server returned HTTP ${res.status}` })))
            .then((data) => {
                if (data.error) return showError(data.error);
                if (data.success === false) return showError(data.message || "Explanation could not be computed.");
                if (!data.plot_base64) return showError("The server returned no explanation chart.");
                render(prefix, data);
                resultBox.classList.remove("d-none");
            })
            .catch((err) => showError("Explanation request failed: " + err.message))
            .finally(() => {
                spinner.classList.add("d-none");
                btn.dataset.generating = "false";
                refreshAvailability();
            });
    }

    EXPLANATIONS.forEach((cfg) => {
        const btn = el(cfg.prefix + "Btn");
        if (btn) btn.addEventListener("click", () => run(cfg));
    });

    refreshAvailability();
})();
