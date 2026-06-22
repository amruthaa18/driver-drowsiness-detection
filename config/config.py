"""
Configuration file for Driver Drowsiness Detection System
Novel Multi-Modal Attention-Based Architecture (MMABA)
"""

import os

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
SOUNDS_DIR = os.path.join(ASSETS_DIR, "sounds")

# ─────────────────────────────────────────────
#  DATASET CONFIG  (MRL Eye Dataset + NTHU-DDD)
# ─────────────────────────────────────────────
DATASET_CONFIG = {
    "mrl_eye": {
        "name": "MRL Eye Dataset",
        "classes": ["Closed", "Open"],
        "train_split": 0.70,
        "val_split": 0.15,
        "test_split": 0.15,
        "url": "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip",
    },
    "nthu_ddd": {
        "name": "NTHU Driver Drowsiness Detection Dataset",
        "classes": ["Drowsy", "Alert"],
        "train_split": 0.70,
        "val_split": 0.15,
        "test_split": 0.15,
    },
}

# ─────────────────────────────────────────────
#  MODEL CONFIG
# ─────────────────────────────────────────────
MODEL_CONFIG = {
    "input_shape": (64, 64, 3),         # eye-crop input
    "face_input_shape": (128, 128, 3),  # full-face input (novel branch)
    "num_classes": 2,
    "backbone": "EfficientNetB3",       # stronger than MobileNet / VGG used in prior work
    "dropout_rate": 0.4,
    "l2_reg": 1e-4,
    "use_attention": True,              # CBAM channel + spatial attention (novelty)
    "use_temporal": True,               # LSTM over frame sequence  (novelty)
    "temporal_window": 10,              # frames fed to LSTM
    "fusion": "weighted_concat",        # eye + face + landmark fusion (novelty)
}

# ─────────────────────────────────────────────
#  TRAINING CONFIG
# ─────────────────────────────────────────────
TRAIN_CONFIG = {
    "batch_size": 32,
    "epochs": 60,
    "learning_rate": 1e-3,
    "lr_schedule": "cosine_restart",
    "warmup_epochs": 5,
    "early_stopping_patience": 12,
    "class_weights": "auto",           # handles MRL imbalance automatically
    "augmentation": True,
    "mixed_precision": True,
    "seed": 42,
}

# ─────────────────────────────────────────────
#  INFERENCE / REAL-TIME CONFIG
# ─────────────────────────────────────────────
INFERENCE_CONFIG = {
    # Eye Aspect Ratio thresholds
    "EAR_THRESHOLD": 0.25,
    "EAR_CONSEC_FRAMES": 20,
    # Mouth Aspect Ratio (yawn)
    "MAR_THRESHOLD": 0.65,
    "MAR_CONSEC_FRAMES": 15,
    # Blink rate
    "BLINK_RATE_WINDOW": 60,           # seconds
    "HIGH_BLINK_RATE": 30,             # blinks/min → fatigue
    # Head-pose
    "HEAD_PITCH_THRESHOLD": 15,        # degrees down = nodding
    "HEAD_PITCH_CONSEC": 10,
    # Deep-learning confidence
    "DL_CONFIDENCE_THRESHOLD": 0.72,
    # Fusion weights (novel weighted voting)
    "FUSION_WEIGHTS": {
        "ear": 0.25,
        "mar": 0.15,
        "blink": 0.10,
        "head_pose": 0.15,
        "dl_model": 0.35,
    },
    # Alert levels
    "ALERT_LEVELS": {
        "ALERT": 0,
        "MILD_DROWSY": 1,
        "MODERATE_DROWSY": 2,
        "SEVERE_DROWSY": 3,
    },
    "ALERT_SCORE_THRESHOLDS": [0.3, 0.55, 0.75],
    # Camera
    "CAMERA_INDEX": 0,
    "FRAME_WIDTH": 640,
    "FRAME_HEIGHT": 480,
    "FPS_TARGET": 30,
}

# ─────────────────────────────────────────────
#  LANDMARK INDICES  (MediaPipe 468-point mesh)
# ─────────────────────────────────────────────
LANDMARK_CONFIG = {
    # Left eye
    "LEFT_EYE": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "LEFT_EYE_EAR": [362, 385, 387, 263, 373, 380],
    # Right eye
    "RIGHT_EYE": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "RIGHT_EYE_EAR": [33, 160, 158, 133, 153, 144],
    # Mouth
    "MOUTH": [61, 291, 39, 181, 0, 17, 269, 405, 291, 61, 185, 40, 39, 37, 0, 267, 269, 270, 409],
    "MOUTH_MAR": [61, 291, 39, 181, 0, 17, 269, 405],
    # Face oval for head pose
    "FACE_OVAL": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
    # 3-D head pose reference points
    "POSE_POINTS_3D": [
        (0.0, 0.0, 0.0),        # Nose tip
        (0.0, -330.0, -65.0),   # Chin
        (-225.0, 170.0, -135.0),# Left eye left corner
        (225.0, 170.0, -135.0), # Right eye right corner
        (-150.0, -150.0, -125.0),# Left mouth corner
        (150.0, -150.0, -125.0),# Right mouth corner
    ],
    "POSE_LANDMARK_IDS": [1, 152, 263, 33, 287, 57],
}
