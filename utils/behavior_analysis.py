"""
utils/behavior_analysis.py
============================
Behavioral Analysis module using MediaPipe Face Mesh (468 3D landmarks).

Computes, per frame:
  - Eye Contact       : derived from head yaw/pitch (looking toward camera)
  - Head Pose         : yaw, pitch, roll via solvePnP with a generic 3D
                         face model matched to 6 key MediaPipe landmarks
  - Blink Rate        : Eye Aspect Ratio (EAR) thresholding, accumulated
                         over the session as blinks/minute
  - Smile Detection   : mouth width-to-height ratio against landmarks

Used by:
  - routes/behavior_routes.py (Behavioral Analysis page)
"""

import logging

import cv2
import numpy as np
import mediapipe as mp

import config

logger = logging.getLogger(__name__)

mp_face_mesh = mp.solutions.face_mesh

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh landmark indices used throughout this module.
# (Indices are fixed by MediaPipe's 468-point topology.)
# ---------------------------------------------------------------------------
# Left eye (person's left, viewer's right) - used for EAR calculation
LEFT_EYE = [362, 385, 387, 263, 373, 380]
# Right eye
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Mouth corners + top/bottom lip center, for smile ratio
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14

# 6 landmarks used for solvePnP head pose estimation, matched against a
# generic 3D face model (units in mm, roughly anatomically proportioned)
POSE_LANDMARK_IDS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_corner": 263,
    "right_eye_corner": 33,
    "left_mouth_corner": 291,
    "right_mouth_corner": 61,
}

GENERIC_3D_FACE_MODEL = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, -63.6, -12.5),      # chin
    (-43.3, 32.7, -26.0),     # left eye corner
    (43.3, 32.7, -26.0),      # right eye corner
    (-28.9, -28.9, -24.1),    # left mouth corner
    (28.9, -28.9, -24.1),     # right mouth corner
], dtype=np.float64)


class BehaviorAnalyzer:
    """
    Loads MediaPipe Face Mesh once and exposes:
      - analyze(frame): full per-frame behavioral metrics
      - draw_annotations(frame, result): overlay mesh points, head pose axis,
        eye contact / smile indicators
      - reset_blink_counter(): call at the start of a new session
    """

    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Blink tracking state
        self.total_blinks = 0
        self._consec_low_ear_frames = 0
        self._blink_in_progress = False

    # -------------------------------------------------------------------
    def reset_blink_counter(self):
        """Reset blink count and internal EAR-tracking state for a new session."""
        self.total_blinks = 0
        self._consec_low_ear_frames = 0
        self._blink_in_progress = False

    # -------------------------------------------------------------------
    @staticmethod
    def _eye_aspect_ratio(landmarks, eye_indices, w, h):
        """
        Compute the Eye Aspect Ratio (EAR) for one eye given 6 landmark
        indices [p1..p6] following the standard Soukupová & Čech formula:

            EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

        A sharp drop in EAR indicates a blink (eye closing).
        """
        pts = np.array([
            (landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices
        ])
        p1, p2, p3, p4, p5, p6 = pts

        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)
        horizontal = np.linalg.norm(p1 - p4)

        if horizontal == 0:
            return 0.3  # fallback neutral EAR to avoid div-by-zero

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear

    # -------------------------------------------------------------------
    @staticmethod
    def _mouth_smile_ratio(landmarks, w, h):
        """
        Compute a simple mouth width-to-height ratio. A wider, flatter
        mouth (higher ratio) indicates smiling; a narrower/taller mouth
        indicates neutral or frowning.
        """
        left = np.array([landmarks[MOUTH_LEFT].x * w, landmarks[MOUTH_LEFT].y * h])
        right = np.array([landmarks[MOUTH_RIGHT].x * w, landmarks[MOUTH_RIGHT].y * h])
        top = np.array([landmarks[MOUTH_TOP].x * w, landmarks[MOUTH_TOP].y * h])
        bottom = np.array([landmarks[MOUTH_BOTTOM].x * w, landmarks[MOUTH_BOTTOM].y * h])

        width = np.linalg.norm(left - right)
        height = np.linalg.norm(top - bottom)

        if height == 0:
            return 0.0

        return width / height

    # -------------------------------------------------------------------
    def _estimate_head_pose(self, landmarks, w, h):
        """
        Estimate head yaw/pitch/roll using OpenCV's solvePnP, matching 6
        MediaPipe landmarks against a generic 3D face model. Returns
        angles in degrees.
        """
        image_points = np.array([
            (landmarks[POSE_LANDMARK_IDS["nose_tip"]].x * w,
             landmarks[POSE_LANDMARK_IDS["nose_tip"]].y * h),
            (landmarks[POSE_LANDMARK_IDS["chin"]].x * w,
             landmarks[POSE_LANDMARK_IDS["chin"]].y * h),
            (landmarks[POSE_LANDMARK_IDS["left_eye_corner"]].x * w,
             landmarks[POSE_LANDMARK_IDS["left_eye_corner"]].y * h),
            (landmarks[POSE_LANDMARK_IDS["right_eye_corner"]].x * w,
             landmarks[POSE_LANDMARK_IDS["right_eye_corner"]].y * h),
            (landmarks[POSE_LANDMARK_IDS["left_mouth_corner"]].x * w,
             landmarks[POSE_LANDMARK_IDS["left_mouth_corner"]].y * h),
            (landmarks[POSE_LANDMARK_IDS["right_mouth_corner"]].x * w,
             landmarks[POSE_LANDMARK_IDS["right_mouth_corner"]].y * h),
        ], dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))  # assume no lens distortion

        success, rotation_vec, _ = cv2.solvePnP(
            GENERIC_3D_FACE_MODEL, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}, None

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        proj_matrix = np.hstack((rotation_mat, np.zeros((3, 1))))
        euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]

        pitch, yaw, roll = [float(a[0]) for a in euler_angles]

        # Normalize angle wraparound (decomposeProjectionMatrix can return
        # values like 179 instead of -1; wrap into [-90, 90] for intuitive display)
        pitch = pitch - 180 if pitch > 90 else (pitch + 180 if pitch < -90 else pitch)

        return {
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
        }, rotation_vec

    # -------------------------------------------------------------------
    def analyze(self, frame):
        """
        Run full behavioral analysis on a single BGR frame.

        Returns:
            {
                "face_detected": bool,
                "eye_contact": bool,
                "head_pose": {"yaw": float, "pitch": float, "roll": float},
                "is_smiling": bool,
                "ear_avg": float,
                "landmarks": mediapipe landmarks object or None (for drawing)
            }
        """
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = self.face_mesh.process(rgb_frame)

        if not mp_results.multi_face_landmarks:
            return {
                "face_detected": False,
                "eye_contact": False,
                "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                "is_smiling": False,
                "ear_avg": 0.0,
                "landmarks": None,
            }

        landmarks = mp_results.multi_face_landmarks[0].landmark

        # ---- Blink / EAR ----
        left_ear = self._eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = self._eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        ear_avg = (left_ear + right_ear) / 2.0

        if ear_avg < config.EAR_BLINK_THRESHOLD:
            self._consec_low_ear_frames += 1
        else:
            if self._consec_low_ear_frames >= config.BLINK_CONSEC_FRAMES:
                self.total_blinks += 1
            self._consec_low_ear_frames = 0

        # ---- Head Pose ----
        head_pose, _ = self._estimate_head_pose(landmarks, w, h)

        # ---- Eye Contact ----
        eye_contact = (
            abs(head_pose["yaw"]) <= config.EYE_CONTACT_YAW_LIMIT
            and abs(head_pose["pitch"]) <= config.HEAD_POSE_PITCH_THRESHOLD
        )

        # ---- Smile ----
        mouth_ratio = self._mouth_smile_ratio(landmarks, w, h)
        is_smiling = mouth_ratio >= config.SMILE_MOUTH_RATIO_THRESHOLD

        return {
            "face_detected": True,
            "eye_contact": bool(eye_contact),
            "head_pose": head_pose,
            "is_smiling": bool(is_smiling),
            "ear_avg": round(float(ear_avg), 3),
            "landmarks": landmarks,
        }

    # -------------------------------------------------------------------
    def draw_annotations(self, frame, result):
        """
        Draw face mesh key points, head pose status, eye contact
        indicator, and smile indicator onto a copy of the frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        if not result.get("face_detected") or result.get("landmarks") is None:
            cv2.putText(
                annotated, "No face detected", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
            )
            return annotated

        landmarks = result["landmarks"]

        # Draw small dots on key landmark groups (eyes + mouth) for visual feedback
        for idx in LEFT_EYE + RIGHT_EYE:
            pt = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
            cv2.circle(annotated, pt, 2, (0, 255, 255), -1)

        for idx in [MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM]:
            pt = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
            cv2.circle(annotated, pt, 3, (255, 0, 255), -1)

        # Status text overlay
        eye_contact_color = (0, 200, 0) if result["eye_contact"] else (0, 0, 220)
        eye_contact_text = "Eye Contact: YES" if result["eye_contact"] else "Eye Contact: NO"
        cv2.putText(annotated, eye_contact_text, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_contact_color, 2)

        pose = result["head_pose"]
        cv2.putText(
            annotated,
            f"Yaw: {pose['yaw']:.1f}  Pitch: {pose['pitch']:.1f}  Roll: {pose['roll']:.1f}",
            (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )

        smile_color = (0, 200, 0) if result["is_smiling"] else (200, 200, 200)
        smile_text = "Smiling: YES" if result["is_smiling"] else "Smiling: NO"
        cv2.putText(annotated, smile_text, (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, smile_color, 2)

        cv2.putText(
            annotated, f"Blinks: {self.total_blinks}", (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
        )

        return annotated