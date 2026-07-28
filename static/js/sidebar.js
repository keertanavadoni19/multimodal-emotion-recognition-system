/**
 * sidebar.js
 * ===========
 * Handles mobile sidebar toggle (hamburger button) and closes the sidebar
 * when clicking outside of it on small screens. Loaded on every page via
 * base.html, so it must be defensive about elements that may or may not
 * exist depending on viewport.
 */

document.addEventListener("DOMContentLoaded", function () {
    const sidebar = document.getElementById("sidebar");
    const toggleBtn = document.getElementById("sidebarToggle");

    if (!sidebar || !toggleBtn) return;

    toggleBtn.addEventListener("click", function (e) {
        e.stopPropagation();
        sidebar.classList.toggle("open");
    });

    // Close sidebar when clicking anywhere outside of it (mobile only)
    document.addEventListener("click", function (e) {
        const isMobile = window.innerWidth <= 991.98;
        if (!isMobile) return;

        const clickedInsideSidebar = sidebar.contains(e.target);
        const clickedToggleBtn = toggleBtn.contains(e.target);

        if (!clickedInsideSidebar && !clickedToggleBtn && sidebar.classList.contains("open")) {
            sidebar.classList.remove("open");
        }
    });

    // Close sidebar automatically when a nav link is clicked (mobile)
    const navLinks = sidebar.querySelectorAll(".sidebar-nav a");
    navLinks.forEach(function (link) {
        link.addEventListener("click", function () {
            if (window.innerWidth <= 991.98) {
                sidebar.classList.remove("open");
            }
        });
    });

    // Close sidebar if window is resized to desktop width while open
    window.addEventListener("resize", function () {
        if (window.innerWidth > 991.98) {
            sidebar.classList.remove("open");
        }
    });
});

/**
 * Shared utility: format a Unix timestamp (seconds) as HH:MM:SS,
 * used by multiple pages (webcam, behavior, speech) for display purposes.
 * Exposed globally since several page-specific JS files reference it.
 */
function formatTimestamp(unixSeconds) {
    if (!unixSeconds) return "--:--:--";
    const date = new Date(unixSeconds * 1000);
    return date.toLocaleTimeString("en-US", { hour12: false });
}

/**
 * Shared utility: capitalize the first letter of a string.
 * Used across webcam.js, speech.js, text.js, fusion.js for emotion labels.
 */
function capitalize(str) {
    if (!str) return "";
    return str.charAt(0).toUpperCase() + str.slice(1);
}

/**
 * Shared utility: map an emotion string to an emoji for display.
 * Used across webcam.js, speech.js, fusion.js, results page rendering.
 */
const EMOTION_EMOJI_MAP = {
    happy: "😄",
    sad: "😢",
    angry: "😠",
    fear: "😨",
    surprise: "😲",
    disgust: "🤢",
    neutral: "😐",
};

function emotionToEmoji(emotion) {
    if (!emotion) return "😐";
    return EMOTION_EMOJI_MAP[emotion.toLowerCase()] || "😐";
}

/**
 * Shared utility: build probability bar HTML given a {label: value} dict.
 * Used by webcam.js, speech.js, text.js to render probability distributions
 * consistently using the .prob-bar-row / .prob-bar-fill CSS classes.
 */
function buildProbabilityBarsHTML(probabilities) {
    if (!probabilities || Object.keys(probabilities).length === 0) {
        return '<p class="text-muted small">No probability data available.</p>';
    }

    const sortedEntries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

    let html = "";
    sortedEntries.forEach(([label, value]) => {
        const percent = Math.round(value * 100);
        html += `
            <div class="prob-bar-row">
                <div class="prob-label-row">
                    <span>${capitalize(label)}</span>
                    <span>${percent}%</span>
                </div>
                <div class="prob-bar-track">
                    <div class="prob-bar-fill" style="width:${percent}%"></div>
                </div>
            </div>
        `;
    });

    return html;
}// sidebar placeholder
