"""
utils/behavior_analysis.py
============================
Behavioral Analysis module using MediaPipe Face Mesh (478 landmarks incl.
iris, ``refine_landmarks=True``). Requires mediapipe < 0.10.30 (the legacy
``mp.solutions`` API) - requirements.txt pins 0.10.21.

Per frame (BehaviorAnalyzer.analyze):
  - Head pose      : yaw / pitch / roll from solvePnP against MediaPipe's
                     canonical 3D face model (12 landmarks).
  - Gaze           : horizontal iris position between the eye corners.
  - Eye contact    : head roughly facing the camera AND irises centred.
  - Blinks         : Eye Aspect Ratio (Soukupova & Cech) with a
                     consecutive-frame rule.
  - Smile          : mouth width relative to inter-ocular distance (vs. a
                     per-user neutral baseline) AND mouth corners raised
                     above the lip midline, measured in a roll-aligned face
                     frame. (The old width/height ratio flagged almost every
                     frame as smiling.)

Over time (BehaviorSession):
  - eye-contact %, smile %, face-presence %, blink rate per minute of
    face-visible time, mean/std head pose and head-movement, with
    timestamps. Snapshots with too little face data are marked
    "insufficient_data" instead of reporting misleading values.

Used by routes/behavior_routes.py and the Unity API (single frames).
"""

import collections
import logging
import time

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    MEDIAPIPE_ERROR = None
except Exception as e:  # pragma: no cover - depends on installed version
    mp = None
    mp_face_mesh = None
    MEDIAPIPE_ERROR = (
        f"MediaPipe Face Mesh is unavailable ({e}). Install the pinned version: "
        "pip install mediapipe==0.10.21"
    )

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh landmark indices.
# "Left/right" are from the SUBJECT's point of view; on a non-mirrored camera
# image the subject's right eye (33/133) appears on the image's left side.
# ---------------------------------------------------------------------------
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # EAR points p1..p6
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

RIGHT_EYE_OUTER, RIGHT_EYE_INNER = 33, 133
LEFT_EYE_INNER, LEFT_EYE_OUTER = 362, 263
RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER = 468, 473  # only with refine_landmarks

MOUTH_RIGHT_CORNER = 61    # subject's right (image left)
MOUTH_LEFT_CORNER = 291
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14

# Backwards-compatible names used by draw_annotations
MOUTH_LEFT = MOUTH_RIGHT_CORNER
MOUTH_RIGHT = MOUTH_LEFT_CORNER
MOUTH_TOP = UPPER_LIP_INNER
MOUTH_BOTTOM = LOWER_LIP_INNER

# Head-pose reference points taken from MediaPipe's canonical face model
# (mediapipe/modules/face_geometry/data/canonical_face_model.obj, Apache-2.0),
# so the 3D model matches the landmark topology exactly. The canonical model
# uses y-up / z-toward-viewer; it is converted below to OpenCV camera axes
# (x -> image right, y -> image down, z -> away from camera).
_CANONICAL_POINTS = {
    1: (0.000000, -1.126865, 7.475604),     # nose tip
    152: (0.000000, -9.403378, 4.264492),   # chin
    263: (4.445859, 2.663991, 3.173422),    # subject's left eye outer corner
    33: (-4.445859, 2.663991, 3.173422),    # subject's right eye outer corner
    362: (1.856432, 2.585245, 3.757904),    # left eye inner corner
    133: (-1.856432, 2.585245, 3.757904),   # right eye inner corner
    291: (2.456206, -4.342621, 4.283884),   # left mouth corner
    61: (-2.456206, -4.342621, 4.283884),   # right mouth corner
    10: (0.000000, 8.261778, 4.481535),     # forehead
    168: (0.000000, 3.271027, 5.236015),    # nose bridge
    454: (7.664182, 0.673132, -2.435867),   # left cheek/ear side
    234: (-7.664182, 0.673132, -2.435867),  # right cheek/ear side
}
POSE_LANDMARK_IDS = list(_CANONICAL_POINTS.keys())
FACE_MODEL_3D = np.array(
    [(x, -y, -z) for (x, y, z) in _CANONICAL_POINTS.values()], dtype=np.float64
)

GAZE_CENTER_TOLERANCE = 0.15  # |iris position - 0.5| allowed for eye contact


def _pt(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)"""
    p1, p2, p3, p4, p5, p6 = (_pt(landmarks, i, w, h) for i in eye_indices)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.3
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal))


def smile_geometry(landmarks, w, h):
    """
    Return (width_ratio, corner_lift) measured in a roll-aligned face frame.
      width_ratio = mouth corner distance / outer-eye-corner distance
      corner_lift = (lip midline y - mean corner y) / outer-eye-corner distance
                    (positive when the corners are raised)
    """
    eye_r = _pt(landmarks, RIGHT_EYE_OUTER, w, h)
    eye_l = _pt(landmarks, LEFT_EYE_OUTER, w, h)
    iod_vec = eye_l - eye_r
    iod = np.linalg.norm(iod_vec)
    if iod < 1e-6:
        return 0.0, 0.0
    x_axis = iod_vec / iod
    y_axis = np.array([-x_axis[1], x_axis[0]])  # perpendicular, pointing "down" the face

    def to_face(p):
        d = p - eye_r
        return np.array([d @ x_axis, d @ y_axis]) / iod

    c_r = to_face(_pt(landmarks, MOUTH_RIGHT_CORNER, w, h))
    c_l = to_face(_pt(landmarks, MOUTH_LEFT_CORNER, w, h))
    top = to_face(_pt(landmarks, UPPER_LIP_INNER, w, h))
    bottom = to_face(_pt(landmarks, LOWER_LIP_INNER, w, h))

    width_ratio = float(np.linalg.norm(c_l - c_r))
    lip_mid_y = (top[1] + bottom[1]) / 2.0
    corner_y = (c_l[1] + c_r[1]) / 2.0
    corner_lift = float(lip_mid_y - corner_y)
    return width_ratio, corner_lift


def gaze_position(landmarks, w, h):
    """
    Horizontal iris position within each eye (0 = outer corner, 1 = inner
    corner), averaged over both eyes. ~0.5 means looking straight ahead.
    Returns None if iris landmarks are unavailable.
    """
    if len(landmarks) <= LEFT_IRIS_CENTER:
        return None
    positions = []
    for outer, inner, iris in ((RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_IRIS_CENTER),
                               (LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_IRIS_CENTER)):
        o, i, c = _pt(landmarks, outer, w, h), _pt(landmarks, inner, w, h), _pt(landmarks, iris, w, h)
        axis = i - o
        n = float(axis @ axis)
        if n < 1e-6:
            continue
        positions.append(float(((c - o) @ axis) / n))
    return float(np.mean(positions)) if positions else None


def estimate_head_pose(landmarks, w, h):
    """
    Return ({"yaw", "pitch", "roll"} in degrees, success_flag).

    Angles are measured RELATIVE TO THE LINE OF SIGHT to the camera: a face
    that is off-centre in the image but turned toward the lens reads ~0/0.
    (Raw camera-axis angles would report e.g. 20 deg pitch for a face in the
    top of the frame that is looking straight at the camera.)
    """
    image_points = np.array([_pt(landmarks, i, w, h) for i in POSE_LANDMARK_IDS], dtype=np.float64)
    focal = float(w)
    camera_matrix = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(FACE_MODEL_3D, image_points, camera_matrix,
                                  np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}, False
    rmat, _ = cv2.Rodrigues(rvec)

    # Rotate the camera frame so its optical axis points at the face.
    t = tvec.reshape(3).astype(np.float64)
    norm = np.linalg.norm(t)
    if norm > 1e-9 and t[2] > 0:
        ray = t / norm
        z = np.array([0.0, 0.0, 1.0])
        axis = np.cross(ray, z)
        s_ang = np.linalg.norm(axis)
        if s_ang > 1e-9:
            angle = np.arctan2(s_ang, float(ray @ z))
            r_ray, _ = cv2.Rodrigues(axis / s_ang * angle)
            rmat = r_ray @ rmat
    angles = cv2.RQDecomp3x3(rmat)[0]  # (x=pitch, y=yaw, z=roll) degrees
    pitch, yaw, roll = (float(a) for a in angles)
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}, True


class BehaviorAnalyzer:
    """
    Per-frame behavioural metrics. Stateful (blink counter, smile baseline),
    so use one instance per video stream / client.
    """

    def __init__(self, static_image_mode=False):
        if mp_face_mesh is None:
            raise RuntimeError(MEDIAPIPE_ERROR)
        self.static_image_mode = static_image_mode
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.reset_blink_counter()
        self._width_samples = []
        self.smile_baseline = None

    def close(self):
        try:
            self.face_mesh.close()
        except Exception:
            pass

    # -------------------------------------------------------------------
    def reset_blink_counter(self):
        self.total_blinks = 0
        self._consec_low_ear_frames = 0
        self._blink_in_progress = False
        self.last_blink_time = None

    def reset(self):
        self.reset_blink_counter()
        self._width_samples = []
        self.smile_baseline = None

    # -------------------------------------------------------------------
    def _update_smile_baseline(self, width_ratio, corner_lift):
        """Learn this user's neutral mouth width from non-smiling frames."""
        if self.smile_baseline is not None or self.static_image_mode:
            return
        if corner_lift < config.SMILE_CORNER_LIFT_THRESHOLD:
            self._width_samples.append(width_ratio)
        if len(self._width_samples) >= config.SMILE_BASELINE_FRAMES:
            self.smile_baseline = float(np.median(self._width_samples))

    def _is_smiling(self, width_ratio, corner_lift):
        if corner_lift < config.SMILE_CORNER_LIFT_THRESHOLD:
            return False
        if self.smile_baseline is not None:
            if width_ratio >= self.smile_baseline * config.SMILE_WIDTH_GAIN_OVER_BASELINE:
                return True
        return width_ratio >= config.SMILE_WIDTH_RATIO_THRESHOLD

    # -------------------------------------------------------------------
    def analyze(self, frame, timestamp=None):
        """
        Analyse one BGR frame. Returns a dict (see keys below); "landmarks"
        is only for drawing and must not be JSON-serialised.
        """
        timestamp = time.time() if timestamp is None else timestamp
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = self.face_mesh.process(rgb)

        if not mp_results.multi_face_landmarks:
            # A lost face ends any blink in progress without counting it.
            self._consec_low_ear_frames = 0
            return {
                "face_detected": False,
                "timestamp": timestamp,
                "eye_contact": False,
                "gaze_position": None,
                "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                "is_smiling": False,
                "smile_width_ratio": None,
                "smile_corner_lift": None,
                "ear_avg": None,
                "blink_detected": False,
                "landmarks": None,
            }

        landmarks = mp_results.multi_face_landmarks[0].landmark

        # ---- Blink / EAR ----
        ear_avg = (eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                   + eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)) / 2.0
        blink_detected = False
        if ear_avg < config.EAR_BLINK_THRESHOLD:
            self._consec_low_ear_frames += 1
        else:
            if self._consec_low_ear_frames >= config.BLINK_CONSEC_FRAMES:
                self.total_blinks += 1
                self.last_blink_time = timestamp
                blink_detected = True
            self._consec_low_ear_frames = 0

        # ---- Head pose + gaze -> eye contact ----
        head_pose, pose_ok = estimate_head_pose(landmarks, w, h)
        gaze = gaze_position(landmarks, w, h)
        head_facing = (pose_ok
                       and abs(head_pose["yaw"]) <= config.EYE_CONTACT_YAW_LIMIT
                       and abs(head_pose["pitch"]) <= config.HEAD_POSE_PITCH_THRESHOLD)
        gaze_centered = gaze is None or abs(gaze - 0.5) <= GAZE_CENTER_TOLERANCE
        eye_contact = bool(head_facing and gaze_centered)

        # ---- Smile ----
        width_ratio, corner_lift = smile_geometry(landmarks, w, h)
        self._update_smile_baseline(width_ratio, corner_lift)
        is_smiling = self._is_smiling(width_ratio, corner_lift)

        return {
            "face_detected": True,
            "timestamp": timestamp,
            "eye_contact": eye_contact,
            "gaze_position": None if gaze is None else round(gaze, 3),
            "head_pose": head_pose,
            "is_smiling": bool(is_smiling),
            "smile_width_ratio": round(width_ratio, 3),
            "smile_corner_lift": round(corner_lift, 4),
            "ear_avg": round(float(ear_avg), 3),
            "blink_detected": blink_detected,
            "landmarks": landmarks,
        }

    # -------------------------------------------------------------------
    def draw_annotations(self, frame, result):
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        if not result.get("face_detected") or result.get("landmarks") is None:
            cv2.putText(annotated, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return annotated

        landmarks = result["landmarks"]
        for idx in LEFT_EYE + RIGHT_EYE:
            cv2.circle(annotated, (int(landmarks[idx].x * w), int(landmarks[idx].y * h)), 2, (0, 255, 255), -1)
        for idx in [MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM]:
            cv2.circle(annotated, (int(landmarks[idx].x * w), int(landmarks[idx].y * h)), 3, (255, 0, 255), -1)

        ec = result["eye_contact"]
        cv2.putText(annotated, f"Eye Contact: {'YES' if ec else 'NO'}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if ec else (0, 0, 220), 2)
        pose = result["head_pose"]
        cv2.putText(annotated,
                    f"Yaw: {pose['yaw']:.1f}  Pitch: {pose['pitch']:.1f}  Roll: {pose['roll']:.1f}",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        sm = result["is_smiling"]
        cv2.putText(annotated, f"Smiling: {'YES' if sm else 'NO'}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if sm else (200, 200, 200), 2)
        cv2.putText(annotated, f"Blinks: {self.total_blinks}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        return annotated


def public_frame_result(result):
    """Strip non-serialisable fields from an analyze() result."""
    return {k: v for k, v in result.items() if k != "landmarks"}


class BehaviorSession:
    """
    Accumulates per-frame behaviour results over time and produces a
    summary (the "behavior snapshot" used by fusion, results and report).
    """

    def __init__(self, max_frames=20000):
        self.frames = collections.deque(maxlen=max_frames)
        self.started_at = None

    def reset(self):
        self.frames.clear()
        self.started_at = None

    def add(self, result):
        ts = result.get("timestamp") or time.time()
        if self.started_at is None:
            self.started_at = ts
        self.frames.append({
            "t": ts,
            "face": bool(result.get("face_detected")),
            "eye_contact": bool(result.get("eye_contact")),
            "smiling": bool(result.get("is_smiling")),
            "blink": bool(result.get("blink_detected")),
            "yaw": result.get("head_pose", {}).get("yaw"),
            "pitch": result.get("head_pose", {}).get("pitch"),
            "roll": result.get("head_pose", {}).get("roll"),
        })

    def summary(self, window_sec=None, now=None):
        window_sec = config.BEHAVIOR_SUMMARY_WINDOW_SEC if window_sec is None else window_sec
        now = time.time() if now is None else now
        frames = list(self.frames)
        if window_sec and window_sec > 0:
            frames = [f for f in frames if f["t"] >= now - window_sec]

        face_frames = [f for f in frames if f["face"]]
        n_face = len(face_frames)
        base = {
            "frames_analyzed": len(frames),
            "face_frames": n_face,
            "face_presence_ratio": round(n_face / len(frames), 3) if frames else 0.0,
            "window_start": frames[0]["t"] if frames else None,
            "window_end": frames[-1]["t"] if frames else None,
            "duration_sec": round(frames[-1]["t"] - frames[0]["t"], 2) if len(frames) > 1 else 0.0,
            "timestamp": now,
        }

        if n_face < config.BEHAVIOR_MIN_FACE_FRAMES:
            base.update({
                "status": "no_face" if n_face == 0 else "insufficient_data",
                "message": ("No face was detected." if n_face == 0 else
                            f"Only {n_face} frames with a face; need at least "
                            f"{config.BEHAVIOR_MIN_FACE_FRAMES} for reliable metrics."),
                "face_detected": n_face > 0,
                "eye_contact": None, "eye_contact_ratio": None,
                "is_smiling": None, "smile_ratio": None,
                "blink_count": None, "blink_rate_per_min": None,
                "head_pose": None, "head_pose_std": None, "head_movement_deg": None,
            })
            return base

        eye_ratio = sum(f["eye_contact"] for f in face_frames) / n_face
        smile_ratio = sum(f["smiling"] for f in face_frames) / n_face
        blink_count = sum(f["blink"] for f in frames)

        # Face-visible time: sum of inter-frame gaps where the face was present
        # (gaps capped at 1 s so pauses/stalls don't inflate the duration).
        visible_sec = 0.0
        for prev, cur in zip(frames, frames[1:]):
            if prev["face"] and cur["face"]:
                visible_sec += min(cur["t"] - prev["t"], 1.0)
        blink_rate = round(blink_count / (visible_sec / 60.0), 1) if visible_sec >= 5.0 else None

        def stats(key):
            vals = np.array([f[key] for f in face_frames if f[key] is not None], dtype=float)
            if vals.size == 0:
                return 0.0, 0.0
            return round(float(vals.mean()), 1), round(float(vals.std()), 1)

        (yaw_m, yaw_s), (pitch_m, pitch_s), (roll_m, roll_s) = stats("yaw"), stats("pitch"), stats("roll")
        moves = [abs(b["yaw"] - a["yaw"]) + abs(b["pitch"] - a["pitch"])
                 for a, b in zip(face_frames, face_frames[1:])
                 if a["yaw"] is not None and b["yaw"] is not None]

        base.update({
            "status": "ok",
            "message": None,
            "face_detected": True,
            "eye_contact_ratio": round(eye_ratio, 3),
            "eye_contact": eye_ratio >= 0.5,
            "smile_ratio": round(smile_ratio, 3),
            "is_smiling": smile_ratio >= 0.3,
            "blink_count": int(blink_count),
            "blink_rate_per_min": blink_rate,
            "face_visible_sec": round(visible_sec, 1),
            "head_pose": {"yaw": yaw_m, "pitch": pitch_m, "roll": roll_m},
            "head_pose_std": {"yaw": yaw_s, "pitch": pitch_s, "roll": roll_s},
            "head_movement_deg": round(float(np.mean(moves)), 2) if moves else 0.0,
        })
        return base
