"""
Feature Extraction Utilities
==============================
Uses MediaPipe Face Mesh (468 landmarks) for:
  • Eye Aspect Ratio (EAR)
  • Mouth Aspect Ratio (MAR) — yawn detection
  • Blink rate over rolling window
  • Head-pose estimation (pitch/yaw/roll)
  • Perclos (% eye closure over 1 min)

Novel contribution: Weighted Fusion Score combining all cues.
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import LANDMARK_CONFIG, INFERENCE_CONFIG


mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils


# ─────────────────────────────────────────────────────────────
#  Initialise MediaPipe Face Mesh
# ─────────────────────────────────────────────────────────────
def get_face_mesh():
    return mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )


# ─────────────────────────────────────────────────────────────
#  Geometry helpers
# ─────────────────────────────────────────────────────────────
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def get_landmark_coords(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


# ─────────────────────────────────────────────────────────────
#  Eye Aspect Ratio  (Soukupová & Čech, 2016)
# ─────────────────────────────────────────────────────────────
def compute_ear(landmarks, eye_indices, w, h):
    """
    EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 · ‖p1−p4‖)
    eye_indices: [p1, p2, p3, p4, p5, p6] — corner, top×2, corner, bottom×2
    """
    pts = [get_landmark_coords(landmarks, i, w, h) for i in eye_indices]
    A = euclidean(pts[1], pts[5])
    B = euclidean(pts[2], pts[4])
    C = euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)


# ─────────────────────────────────────────────────────────────
#  Mouth Aspect Ratio  (yawn detection)
# ─────────────────────────────────────────────────────────────
def compute_mar(landmarks, mouth_indices, w, h):
    """
    MAR = mean(vertical distances) / horizontal distance
    """
    pts = [get_landmark_coords(landmarks, i, w, h) for i in mouth_indices]
    # Vertical: pts[1]↔pts[7], pts[2]↔pts[6], pts[3]↔pts[5]
    A = euclidean(pts[1], pts[7])
    B = euclidean(pts[2], pts[6])
    C = euclidean(pts[3], pts[5])
    # Horizontal: pts[0]↔pts[4]
    D = euclidean(pts[0], pts[4])
    return (A + B + C) / (3.0 * D + 1e-6)


# ─────────────────────────────────────────────────────────────
#  Head Pose Estimation
# ─────────────────────────────────────────────────────────────
def estimate_head_pose(landmarks, frame_shape):
    """
    Returns (pitch_deg, yaw_deg, roll_deg).
    Pitch > threshold → head nodding down (drowsiness).
    """
    h, w = frame_shape[:2]
    model_pts = np.array(LANDMARK_CONFIG["POSE_POINTS_3D"], dtype=np.float64)
    lm_ids    = LANDMARK_CONFIG["POSE_LANDMARK_IDS"]

    image_pts = np.array([
        [landmarks[i].x * w, landmarks[i].y * h] for i in lm_ids
    ], dtype=np.float64)

    focal = w
    cam_matrix = np.array([[focal, 0, w / 2],
                            [0, focal, h / 2],
                            [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        model_pts, image_pts, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE)

    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    proj_matrix = np.hstack([rmat, tvec])
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_matrix)
    pitch = float(euler[0][0])
    yaw   = float(euler[1][0])
    roll  = float(euler[2][0])
    return pitch, yaw, roll


# ─────────────────────────────────────────────────────────────
#  Eye crop extraction
# ─────────────────────────────────────────────────────────────
def extract_eye_region(frame, landmarks, eye_indices, w, h, padding=10):
    """Returns a cropped, resized eye patch (64×64)."""
    pts = [get_landmark_coords(landmarks, i, w, h) for i in eye_indices]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(w, max(xs) + padding)
    y2 = min(h, max(ys) + padding)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    return cv2.resize(crop, (64, 64))


# ─────────────────────────────────────────────────────────────
#  Drowsiness State Tracker
# ─────────────────────────────────────────────────────────────
class DrowsinessTracker:
    """
    Stateful tracker that fuses EAR, MAR, head-pose, blink rate,
    and DL confidence into a single weighted drowsiness score.
    """

    def __init__(self, cfg=INFERENCE_CONFIG):
        self.cfg = cfg
        self.ear_counter   = 0   # consecutive frames below EAR threshold
        self.mar_counter   = 0
        self.head_counter  = 0
        self.blink_count   = 0
        self.was_closed    = False

        self.ear_history   = deque(maxlen=150)  # ~5 s at 30 fps
        self.dl_history    = deque(maxlen=30)
        self.blink_times   = deque()            # timestamps
        self.score_history = deque(maxlen=30)

        self.alert_level   = 0   # 0=alert, 1=mild, 2=moderate, 3=severe
        self.start_time    = time.time()

    def update(self, ear, mar, pitch, dl_prob):
        """
        Call once per frame.
        Returns (alert_level, fusion_score, blink_rate).
        """
        now = time.time()
        fw = self.cfg["FUSION_WEIGHTS"]

        # ── EAR ──
        self.ear_history.append(ear)
        ear_closed = ear < self.cfg["EAR_THRESHOLD"]
        if ear_closed:
            self.ear_counter += 1
        else:
            if self.was_closed:
                self.blink_count += 1
                self.blink_times.append(now)
            self.ear_counter = 0
        self.was_closed = ear_closed

        ear_score = min(1.0, self.ear_counter /
                        self.cfg["EAR_CONSEC_FRAMES"])

        # ── MAR (yawn) ──
        yawning = mar > self.cfg["MAR_THRESHOLD"]
        if yawning:
            self.mar_counter += 1
        else:
            self.mar_counter = max(0, self.mar_counter - 1)
        mar_score = min(1.0, self.mar_counter /
                        self.cfg["MAR_CONSEC_FRAMES"])

        # ── Blink rate ──
        window = self.cfg["BLINK_RATE_WINDOW"]
        self.blink_times = deque(
            [t for t in self.blink_times if now - t < window])
        blink_rate = len(self.blink_times) * 60 / window
        blink_score = min(1.0, blink_rate / self.cfg["HIGH_BLINK_RATE"])

        # ── Head pose ──
        head_down = abs(pitch) > self.cfg["HEAD_PITCH_THRESHOLD"]
        if head_down:
            self.head_counter += 1
        else:
            self.head_counter = max(0, self.head_counter - 1)
        head_score = min(1.0, self.head_counter /
                         self.cfg["HEAD_PITCH_CONSEC"])

        # ── DL model ──
        self.dl_history.append(dl_prob)
        dl_score = np.mean(list(self.dl_history))

        # ── PERCLOS (% time eyes closed in last 150 frames) ──
        if len(self.ear_history) >= 10:
            perclos = sum(e < self.cfg["EAR_THRESHOLD"]
                          for e in self.ear_history) / len(self.ear_history)
        else:
            perclos = 0.0

        # ── Weighted fusion score ──
        fusion_score = (
            fw["ear"]       * ear_score +
            fw["mar"]       * mar_score +
            fw["blink"]     * blink_score +
            fw["head_pose"] * head_score +
            fw["dl_model"]  * dl_score
        )
        # Boost if PERCLOS high
        fusion_score = min(1.0, fusion_score + 0.15 * perclos)

        self.score_history.append(fusion_score)
        smooth_score = np.mean(list(self.score_history))

        # ── Alert level ──
        thresholds = self.cfg["ALERT_SCORE_THRESHOLDS"]
        if smooth_score < thresholds[0]:
            self.alert_level = 0
        elif smooth_score < thresholds[1]:
            self.alert_level = 1
        elif smooth_score < thresholds[2]:
            self.alert_level = 2
        else:
            self.alert_level = 3

        return self.alert_level, float(smooth_score), float(blink_rate)

    def get_stats(self):
        return {
            "alert_level": self.alert_level,
            "ear_counter": self.ear_counter,
            "mar_counter": self.mar_counter,
            "blink_count": self.blink_count,
            "uptime_sec":  time.time() - self.start_time,
        }
