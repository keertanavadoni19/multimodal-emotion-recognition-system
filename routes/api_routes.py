"""
routes/api_routes.py
======================
REST API for external clients such as the planned Unity AR app.

Base URL: /api/v1   (all responses are JSON)

  GET    /health              model / dependency status
  POST   /face                camera frame (JPEG/PNG) -> facial emotion
                              (+ optional behaviour metrics)
  POST   /speech              audio clip (wav/webm/ogg/mp3/m4a) -> speech
                              emotion (+ optional transcription)
  POST   /text                {"text": "..."} -> sentiment
  POST   /fusion              fuse this client session's latest results
  GET    /session             what is stored for this client session
  DELETE /session             clear this client session

The client identifies its session with the header ``X-Session-Id`` (or a
``session_id`` query/form/JSON field). Each session has its own result
store, so several Unity clients never mix data with each other or with the
dashboard. The API NEVER opens the server webcam or microphone - frames and
audio always come from the client. If MERS_API_KEY is set, every request
must send ``X-API-Key``.

The same model instances as the dashboard are used (utils/model_registry.py).
"""

import base64
import binascii
import hmac
import logging
import os
import re
import tempfile
import threading
import time
import collections

from flask import Blueprint, jsonify, request

import config
from utils import model_registry
from utils.audio_utils import convert_to_wav
from utils.face_emotion import decode_image_bytes, summarize_face_timeline
from utils.fusion_engine import FusionEngine

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)

API_VERSION = "1.0"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_engine = FusionEngine()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def _ok(payload, status=200):
    body = {"success": True, "api_version": API_VERSION}
    body.update(payload)
    return jsonify(body), status


@api_bp.errorhandler(ApiError)
def _handle_api_error(e):
    body = {"success": False, "error": {"code": e.code, "message": e.message}}
    if e.details:
        body["error"]["details"] = e.details
    return jsonify(body), e.status


def json_error_response(status, code, message):
    """Used by app-level handlers (404/405/413/500) for /api/* paths."""
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status


# ---------------------------------------------------------------------------
# Per-client sessions
# ---------------------------------------------------------------------------
class ApiSession:
    def __init__(self, session_id):
        self.id = session_id
        self.lock = threading.RLock()
        self.results = {}       # modality -> (value, unix_ts)
        self.face_history = collections.deque(maxlen=config.WEBCAM_TIMELINE_MAX_POINTS)
        self.behavior_analyzer = None
        self.behavior_session = None
        self.created_at = self.last_used = time.time()

    def set(self, key, value):
        self.results[key] = (value, time.time())

    def get(self, key):
        item = self.results.get(key)
        return item[0] if item else None

    def ts(self, key):
        item = self.results.get(key)
        return item[1] if item else None

    def close(self):
        if self.behavior_analyzer is not None:
            self.behavior_analyzer.close()
            self.behavior_analyzer = None


class ApiSessionManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions = {}

    def get(self, session_id, create=True):
        now = time.time()
        with self._lock:
            self._evict(now)
            sess = self._sessions.get(session_id)
            if sess is None and create:
                if len(self._sessions) >= config.API_MAX_SESSIONS:
                    oldest = min(self._sessions.values(), key=lambda s: s.last_used)
                    self._sessions.pop(oldest.id).close()
                sess = self._sessions[session_id] = ApiSession(session_id)
            if sess is not None:
                sess.last_used = now
            return sess

    def delete(self, session_id):
        with self._lock:
            sess = self._sessions.pop(session_id, None)
        if sess:
            sess.close()
        return sess is not None

    def clear(self):
        with self._lock:
            for s in self._sessions.values():
                s.close()
            self._sessions.clear()

    def _evict(self, now):
        expired = [sid for sid, s in self._sessions.items()
                   if now - s.last_used > config.API_SESSION_TTL_SEC]
        for sid in expired:
            self._sessions.pop(sid).close()


sessions = ApiSessionManager()


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------
@api_bp.before_request
def _check_api_key():
    if request.method == "OPTIONS" or not config.API_KEY:
        return None
    supplied = request.headers.get("X-API-Key", "")
    if not hmac.compare_digest(supplied, config.API_KEY):
        raise ApiError(401, "unauthorized", "Missing or invalid X-API-Key header.")
    return None


def _json_body():
    if not request.is_json or not request.data:
        return {}
    body = request.get_json(silent=True)
    if body is None:
        raise ApiError(400, "invalid_json", "Request body is not valid JSON.")
    if not isinstance(body, dict):
        raise ApiError(400, "invalid_json", "JSON body must be an object.")
    return body


def _session_id(body=None):
    sid = (request.headers.get("X-Session-Id")
           or request.args.get("session_id")
           or request.form.get("session_id")
           or (body or {}).get("session_id")
           or "default")
    sid = str(sid)
    if not _SESSION_ID_RE.match(sid):
        raise ApiError(400, "invalid_session_id",
                       "session_id must be 1-64 characters: letters, digits, '_', '-', '.'")
    return sid


def _flag(name, default, body=None):
    value = request.args.get(name, request.form.get(name))
    if value is None and body is not None:
        value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _decode_base64(value, field):
    if not isinstance(value, str) or not value:
        raise ApiError(400, "invalid_input", f"'{field}' must be a non-empty base64 string.")
    if value.startswith("data:") and "," in value:  # data URL
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(400, "invalid_base64", f"'{field}' is not valid base64.")


def _read_upload(field_names, max_bytes, kind, body):
    """Get raw bytes from multipart file, JSON base64 or a raw request body."""
    for name in field_names:
        f = request.files.get(name)
        if f is not None:
            data = f.read(max_bytes + 1)
            filename = f.filename or ""
            break
    else:
        b64_field = next((k for k in (f"{field_names[0]}_base64", f"{kind}_base64") if k in body), None)
        if b64_field:
            data, filename = _decode_base64(body[b64_field], b64_field), ""
        elif request.content_type and request.content_type.split(";")[0].strip().lower().startswith(f"{kind}/"):
            data, filename = request.get_data(cache=False)[: max_bytes + 1], ""
        else:
            raise ApiError(
                400, "missing_input",
                f"Send the {kind} as multipart field '{field_names[0]}', as JSON "
                f"'{field_names[0]}_base64', or as a raw body with Content-Type {kind}/*.")
    if not data:
        raise ApiError(400, "empty_input", f"The {kind} is empty.")
    if len(data) > max_bytes:
        raise ApiError(413, "payload_too_large", f"The {kind} exceeds {max_bytes // (1024 * 1024)} MB.")
    return data, filename


def _model(getter, name):
    try:
        return getter()
    except Exception as e:
        logger.exception("Model '%s' failed to load", name)
        raise ApiError(503, "model_unavailable", f"The {name} model is unavailable: {e}")


def _public_face_summary(summary):
    return {k: v for k, v in summary.items() if k != "timeline"}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@api_bp.route("/health", methods=["GET"])
def health():
    from utils.behavior_analysis import MEDIAPIPE_ERROR
    return _ok({
        "status": "ok",
        "models": {
            "face": {"file_present": os.path.exists(config.FER_MODEL_PATH),
                     "loaded": model_registry.is_loaded("face")},
            "speech_emotion": {"name": config.SER_MODEL_NAME, "loaded": model_registry.is_loaded("ser")},
            "text_sentiment": {"name": config.TEXT_SENTIMENT_MODEL_NAME,
                               "loaded": model_registry.is_loaded("text")},
            "behavior": {"available": MEDIAPIPE_ERROR is None, "error": MEDIAPIPE_ERROR},
        },
        "auth_required": bool(config.API_KEY),
        "server_time": time.time(),
    })


@api_bp.route("/face", methods=["POST"])
def face():
    body = _json_body()
    sid = _session_id(body)
    include_behavior = _flag("behavior", False, body)
    data, _ = _read_upload(["frame", "image"], config.API_MAX_IMAGE_BYTES, "image", body)

    frame = decode_image_bytes(data)
    if frame is None:
        raise ApiError(400, "invalid_image", "Could not decode the image (send JPEG or PNG).")
    h, w = frame.shape[:2]
    if h < 32 or w < 32 or h * w > 4096 * 4096:
        raise ApiError(400, "invalid_image", "Image must be between 32x32 and 4096x4096 pixels.")

    detector = _model(model_registry.get_face_detector, "facial emotion")
    now = time.time()
    result = detector.predict(frame, cache=False)

    sess = sessions.get(sid)
    with sess.lock:
        sess.face_history.append({
            "timestamp": now,
            "timestamp_sec": round(now - sess.created_at, 2),
            "face_detected": result["face_detected"],
            "emotion": result["emotion"],
            "confidence": result["confidence"] if result["face_detected"] else 0.0,
            "probabilities": result["probabilities"],
        })
        window = [e for e in sess.face_history
                  if config.WEBCAM_RESULT_WINDOW_SEC <= 0 or e["timestamp"] >= now - config.WEBCAM_RESULT_WINDOW_SEC]
        summary = summarize_face_timeline(window, source="unity")
        if summary["dominant_emotion"] is not None:
            sess.set("face", summary)

        behavior_payload = None
        if include_behavior:
            behavior_payload = _analyze_behavior(sess, frame, now)

    payload = {
        "session_id": sid,
        "timestamp": now,
        "face": {
            "face_detected": result["face_detected"],
            "bbox": list(result["bbox"]) if result["bbox"] else None,
            "emotion": result["emotion"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
        },
        "session_face_summary": _public_face_summary(summary) if summary["dominant_emotion"] else None,
    }
    if include_behavior:
        payload["behavior"] = behavior_payload
    return _ok(payload)


def _analyze_behavior(sess, frame, now):
    from utils.behavior_analysis import BehaviorAnalyzer, BehaviorSession, public_frame_result
    try:
        if sess.behavior_analyzer is None:
            sess.behavior_analyzer = BehaviorAnalyzer()
            sess.behavior_session = BehaviorSession()
    except Exception as e:
        return {"available": False, "error": str(e)}
    frame_result = sess.behavior_analyzer.analyze(frame, timestamp=now)
    sess.behavior_session.add(frame_result)
    summary = sess.behavior_session.summary(now=now)
    if summary["status"] == "ok":
        sess.set("behavior", summary)
    return {"available": True, "frame": public_frame_result(frame_result), "summary": summary}


@api_bp.route("/speech", methods=["POST"])
def speech():
    body = _json_body()
    sid = _session_id(body)
    do_transcribe = _flag("transcribe", True, body)
    data, filename = _read_upload(["audio"], config.API_MAX_AUDIO_BYTES, "audio", body)

    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext and ext not in config.Config.ALLOWED_AUDIO_EXTENSIONS:
        raise ApiError(400, "unsupported_format",
                       f"Unsupported audio format '.{ext}'. Allowed: "
                       f"{', '.join(sorted(config.Config.ALLOWED_AUDIO_EXTENSIONS))}")

    tmp_dir = tempfile.mkdtemp(prefix="mers_api_", dir=config.AUDIO_UPLOAD_DIR)
    raw_path = os.path.join(tmp_dir, "input." + (ext or "bin"))
    wav_path = os.path.join(tmp_dir, "audio.wav")
    try:
        with open(raw_path, "wb") as f:
            f.write(data)
        try:
            convert_to_wav(raw_path, wav_path)
        except Exception as e:
            raise ApiError(400, "invalid_audio", f"Could not decode the audio: {e}")

        ser = _model(model_registry.get_ser_model, "speech emotion")
        try:
            emotion = ser.predict(wav_path)
        except ValueError as e:  # too short / silent
            raise ApiError(422, "unusable_audio", str(e))

        transcription = None
        if do_transcribe:
            from utils.speech_to_text import transcribe_audio
            transcription = transcribe_audio(wav_path)
    finally:
        for p in (raw_path, wav_path):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    now = time.time()
    sess = sessions.get(sid)
    with sess.lock:
        sess.set("voice", dict(emotion, source="unity", updated_at=now))
        if transcription and transcription.get("success") and transcription.get("text"):
            sess.set("transcription", transcription["text"])

    return _ok({"session_id": sid, "timestamp": now, "emotion": emotion,
                "transcription": transcription})


@api_bp.route("/text", methods=["POST"])
def text():
    body = _json_body()
    if not body:
        raise ApiError(400, "invalid_json", "Send JSON: {\"text\": \"...\"} with Content-Type application/json.")
    sid = _session_id(body)
    value = body.get("text")
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "missing_input", "'text' must be a non-empty string.")
    value = value.strip()
    if len(value) > config.API_MAX_TEXT_CHARS:
        raise ApiError(400, "text_too_long", f"'text' is limited to {config.API_MAX_TEXT_CHARS} characters.")

    model = _model(model_registry.get_text_model, "text sentiment")
    result = model.predict(value)
    now = time.time()
    stored = {"text": value, **result}
    sess = sessions.get(sid)
    with sess.lock:
        sess.set("text", stored)
    return _ok({"session_id": sid, "timestamp": now, "result": stored})


@api_bp.route("/fusion", methods=["GET", "POST"])
def fusion():
    body = _json_body()
    sid = _session_id(body)
    max_age = body.get("max_age_sec", request.args.get("max_age_sec"))
    if max_age is not None:
        try:
            max_age = float(max_age)
            if max_age < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ApiError(400, "invalid_input", "'max_age_sec' must be a non-negative number.")

    sess = sessions.get(sid, create=False)
    if sess is None:
        raise ApiError(404, "no_session_data",
                       "No results for this session yet. Call /face, /speech or /text first.")
    with sess.lock:
        inputs = {m: sess.get(m) for m in ("face", "voice", "text", "behavior")}
        timestamps = {m: sess.ts(m) for m in inputs}
    if not any(inputs.values()):
        raise ApiError(404, "no_session_data",
                       "No usable results for this session yet. Call /face, /speech or /text first.")
    try:
        result = _engine.fuse(face_result=inputs["face"], voice_result=inputs["voice"],
                              text_result=inputs["text"], behavior_result=inputs["behavior"],
                              timestamps=timestamps, max_age_sec=max_age)
    except ValueError as e:
        raise ApiError(422, "no_usable_modalities", str(e))
    with sess.lock:
        sess.set("fusion", result)
    return _ok({"session_id": sid, "fusion": result})


@api_bp.route("/session", methods=["GET"])
def session_info():
    sid = _session_id()
    sess = sessions.get(sid, create=False)
    if sess is None:
        return _ok({"session_id": sid, "exists": False, "modalities": {}})
    with sess.lock:
        modalities = {k: {"timestamp": ts} for k, (_, ts) in sess.results.items()}
        latest = {k: (_public_face_summary(v) if k == "face" else v) for k, (v, _) in sess.results.items()}
    return _ok({"session_id": sid, "exists": True, "modalities": modalities, "results": latest})


@api_bp.route("/session", methods=["DELETE"])
def session_delete():
    sid = _session_id()
    existed = sessions.delete(sid)
    return _ok({"session_id": sid, "deleted": existed})
