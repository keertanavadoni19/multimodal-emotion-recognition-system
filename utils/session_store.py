"""
utils/session_store.py
========================
A lightweight, thread-safe, in-memory store shared across all Flask
routes for this single-session demo application.

Design rationale:
------------------
This is a live, one-machine, one-presenter demo app (not a multi-user
production system), so a proper database/Redis layer would be
over-engineering for a one-day build. Instead, we use a simple
singleton-style in-memory dict, protected by a lock for thread safety
(Flask's dev server runs multi-threaded since app.py sets
threaded=True).

Every route module imports `SessionStore` and instantiates it — because
of how the class is implemented (a module-level singleton dict), every
instance shares the same underlying data. This lets Webcam, Video,
Speech, Text, and Behavior routes all write into the same store, and
Fusion/Explain/Results read from it, without any file I/O or database
setup.

NOTE: This state resets whenever the Flask process restarts. That's
intentional and fine for a demo — `/results/reset` provides an explicit
"soft reset" without restarting the server.
"""

import threading
import time
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton state (shared by ALL SessionStore() instances)
# ---------------------------------------------------------------------------
_store_lock = threading.Lock()
_store_data = {}
_store_timestamps = {}


class SessionStore:
    """
    Thread-safe key-value store shared across the whole Flask process.

    Usage:
        store = SessionStore()
        store.set_modality_result("text", {...})
        result = store.get_modality_result("text")
    """

    def set_modality_result(self, key: str, value):
        """Store a result under `key` (e.g. 'face_video', 'voice', 'text',
        'behavior', 'fusion', 'transcription')."""
        with _store_lock:
            _store_data[key] = value
            _store_timestamps[key] = time.time()
        logger.debug("SessionStore: set '%s'", key)

    def get_modality_result(self, key: str, default=None):
        """Retrieve the stored result for `key`, or `default` if not present."""
        with _store_lock:
            return _store_data.get(key, default)

    def get_timestamp(self, key: str):
        """Return the unix timestamp of when `key` was last set, or None."""
        with _store_lock:
            return _store_timestamps.get(key)

    def has(self, key: str) -> bool:
        """Check whether `key` currently has a stored result."""
        with _store_lock:
            return key in _store_data and _store_data[key] is not None

    def get_all(self) -> dict:
        """Return a shallow copy of the entire store (for debugging/results page)."""
        with _store_lock:
            return dict(_store_data)

    def clear_all(self):
        """Wipe all stored modality results. Used by /results/reset."""
        with _store_lock:
            _store_data.clear()
            _store_timestamps.clear()
        logger.info("SessionStore: cleared all data")

    def clear_key(self, key: str):
        """Remove a single key from the store, if present."""
        with _store_lock:
            _store_data.pop(key, None)
            _store_timestamps.pop(key, None)