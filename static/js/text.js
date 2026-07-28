/**
 * text.js
 * ========
 * Text Sentiment Analysis page interactivity.
 *
 * Responsibilities:
 *   - Character counter for the textarea
 *   - "Use Transcribed Text" button -> fetch /text/latest-transcription
 *   - Sample text chips -> instantly fill the textarea (demo safety net)
 *   - POST typed/loaded text to /text/analyze and render sentiment result
 *     (probability bars, unified emotion badge, emoji)
 *
 * Note: this file was not explicitly listed in the original spec's file
 * list, but text_sentiment.html requires it — generated to keep the app
 * complete and fully runnable end-to-end.
 */

(function () {
    const textInput = document.getElementById("textInput");
    const charCount = document.getElementById("charCount");
    const analyzeTextBtn = document.getElementById("analyzeTextBtn");
    const useTranscriptionBtn = document.getElementById("useTranscriptionBtn");
    const textAnalyzeError = document.getElementById("textAnalyzeError");
    const textAnalyzingSpinner = document.getElementById("textAnalyzingSpinner");

    const textResultEmpty = document.getElementById("textResultEmpty");
    const textResultContent = document.getElementById("textResultContent");
    const sentimentEmoji = document.getElementById("sentimentEmoji");
    const sentimentLabel = document.getElementById("sentimentLabel");
    const sentimentConfidence = document.getElementById("sentimentConfidence");
    const positivePercent = document.getElementById("positivePercent");
    const positiveBar = document.getElementById("positiveBar");
    const negativePercent = document.getElementById("negativePercent");
    const negativeBar = document.getElementById("negativeBar");
    const unifiedEmotionBadge = document.getElementById("unifiedEmotionBadge");

    const MAX_CHARS = 2000;

    // -------------------------------------------------------------------
    // Character counter
    // -------------------------------------------------------------------
    if (textInput) {
        textInput.addEventListener("input", updateCharCount);
        updateCharCount();
    }

    function updateCharCount() {
        const len = textInput.value.length;
        charCount.textContent = `${len} / ${MAX_CHARS}`;
        charCount.classList.toggle("text-danger", len >= MAX_CHARS);
    }

    // -------------------------------------------------------------------
    // Sample text chips
    // -------------------------------------------------------------------
    document.querySelectorAll(".sample-text-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            textInput.value = btn.getAttribute("data-text");
            updateCharCount();
            textInput.focus();
        });
    });

    // -------------------------------------------------------------------
    // Use Transcribed Text
    // -------------------------------------------------------------------
    if (useTranscriptionBtn) {
        useTranscriptionBtn.addEventListener("click", () => {
            useTranscriptionBtn.disabled = true;
            useTranscriptionBtn.innerHTML = '<span class="spinner-border spinner-border-sm"></span>';

            fetch("/text/latest-transcription")
                .then((res) => res.json())
                .then((data) => {
                    useTranscriptionBtn.disabled = false;
                    useTranscriptionBtn.innerHTML = '<i class="bi bi-mic-fill"></i> Use Transcribed Text';

                    if (data.text && data.text.trim().length > 0) {
                        textInput.value = data.text;
                        updateCharCount();
                        textInput.focus();
                    } else {
                        showError("No transcription available yet. Record something on the Speech page first.");
                    }
                })
                .catch((err) => {
                    useTranscriptionBtn.disabled = false;
                    useTranscriptionBtn.innerHTML = '<i class="bi bi-mic-fill"></i> Use Transcribed Text';
                    showError("Failed to fetch transcription: " + err.message);
                });
        });
    }

    // -------------------------------------------------------------------
    // Analyze sentiment
    // -------------------------------------------------------------------
    if (analyzeTextBtn) {
        analyzeTextBtn.addEventListener("click", analyzeText);
    }

    function analyzeText() {
        const text = textInput.value.trim();
        hideError();

        if (!text) {
            showError("Please enter some text to analyze.");
            return;
        }

        analyzeTextBtn.disabled = true;
        textAnalyzingSpinner.classList.remove("d-none");

        fetch("/text/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text }),
        })
            .then((res) => res.json())
            .then((data) => {
                analyzeTextBtn.disabled = false;
                textAnalyzingSpinner.classList.add("d-none");

                if (data.error) {
                    showError(data.error);
                    return;
                }

                renderSentimentResult(data);
            })
            .catch((err) => {
                analyzeTextBtn.disabled = false;
                textAnalyzingSpinner.classList.add("d-none");
                showError("Analysis request failed: " + err.message);
            });
    }

    function renderSentimentResult(data) {
        textResultEmpty.classList.add("d-none");
        textResultContent.classList.remove("d-none");

        const isPositive = data.sentiment === "POSITIVE";
        sentimentEmoji.textContent = isPositive ? "😄" : "😞";
        sentimentLabel.textContent = data.sentiment;
        sentimentConfidence.textContent = `Confidence: ${Math.round(data.confidence * 100)}%`;

        const posProb = data.probabilities.POSITIVE || 0;
        const negProb = data.probabilities.NEGATIVE || 0;

        positivePercent.textContent = Math.round(posProb * 100) + "%";
        positiveBar.style.width = Math.round(posProb * 100) + "%";
        negativePercent.textContent = Math.round(negProb * 100) + "%";
        negativeBar.style.width = Math.round(negProb * 100) + "%";

        // Derive the same unified_emotion mapping shown server-side, if
        // the backend included it; otherwise infer a display-only label
        const unifiedEmotion = data.unified_emotion || (isPositive ? "happy" : "sad");
        unifiedEmotionBadge.textContent = capitalize(unifiedEmotion);
    }

    // -------------------------------------------------------------------
    // Error helpers
    // -------------------------------------------------------------------
    function showError(message) {
        textAnalyzeError.textContent = message;
        textAnalyzeError.classList.remove("d-none");
    }

    function hideError() {
        textAnalyzeError.classList.add("d-none");
    }
})();