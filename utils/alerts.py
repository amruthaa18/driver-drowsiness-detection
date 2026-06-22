"""
Alert System
============
Multi-level alert:
  Level 0 – ALERT       : Green overlay, no sound
  Level 1 – MILD        : Yellow overlay, soft beep
  Level 2 – MODERATE    : Orange overlay, repeated beep + TTS
  Level 3 – SEVERE      : Red flashing overlay + continuous alarm
"""

import cv2
import numpy as np
import threading
import time
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import INFERENCE_CONFIG, ASSETS_DIR, SOUNDS_DIR

LEVEL_COLORS = {
    0: (0,   200, 0),    # Green
    1: (0,   200, 255),  # Yellow (BGR)
    2: (0,   140, 255),  # Orange
    3: (0,   0,   255),  # Red
}
LEVEL_LABELS = {
    0: "ALERT",
    1: "MILD DROWSINESS",
    2: "MODERATE DROWSINESS – WAKE UP!",
    3: "SEVERE DROWSINESS – PULL OVER!",
}


# ─────────────────────────────────────────────────────────────
#  Beep generator (pure Python, no external file needed)
# ─────────────────────────────────────────────────────────────
def _generate_beep_wav(path, freq=880, duration=0.4, volume=0.8):
    """Writes a simple sine-wave WAV file."""
    import wave, struct, math
    sample_rate = 44100
    n_samples   = int(sample_rate * duration)
    with wave.open(path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for i in range(n_samples):
            val = int(volume * 32767 *
                      math.sin(2 * math.pi * freq * i / sample_rate))
            f.writeframes(struct.pack("<h", val))


def ensure_sounds():
    os.makedirs(SOUNDS_DIR, exist_ok=True)
    files = {
        "mild_alert.wav":     (660, 0.3),
        "moderate_alert.wav": (880, 0.6),
        "severe_alert.wav":   (1100, 0.9),
    }
    for fname, (freq, vol) in files.items():
        fpath = os.path.join(SOUNDS_DIR, fname)
        if not os.path.exists(fpath):
            _generate_beep_wav(fpath, freq=freq, duration=0.5, volume=vol)


# ─────────────────────────────────────────────────────────────
#  Audio player (non-blocking)
# ─────────────────────────────────────────────────────────────
class AudioAlerter:
    def __init__(self):
        ensure_sounds()
        self._playing = False
        self._thread  = None
        self._stop_ev = threading.Event()

    def _play(self, wav_path, repeat=False):
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(wav_path)
            pygame.mixer.music.play(-1 if repeat else 0)
        except Exception:
            # Fallback: system beep
            try:
                import subprocess
                while not self._stop_ev.is_set():
                    subprocess.Popen(["aplay", wav_path],
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
                    if not repeat:
                        break
                    time.sleep(1.0)
            except Exception:
                pass

    def play(self, level):
        self.stop()
        self._stop_ev.clear()
        sounds = {
            1: ("mild_alert.wav",     False),
            2: ("moderate_alert.wav", True),
            3: ("severe_alert.wav",   True),
        }
        if level not in sounds:
            return
        fname, repeat = sounds[level]
        fpath = os.path.join(SOUNDS_DIR, fname)
        self._thread = threading.Thread(
            target=self._play, args=(fpath, repeat), daemon=True)
        self._thread.start()
        self._playing = True

    def stop(self):
        self._stop_ev.set()
        try:
            import pygame
            pygame.mixer.music.stop()
        except Exception:
            pass
        self._playing = False


_audio = AudioAlerter()
_last_level = -1


# ─────────────────────────────────────────────────────────────
#  Frame overlay renderer
# ─────────────────────────────────────────────────────────────
def render_overlay(frame, alert_level, fusion_score,
                   ear, mar, blink_rate, pitch,
                   fps=0.0, flash_state=True):
    """
    Draws HUD on the frame in-place.
    Returns annotated frame.
    """
    global _last_level

    h, w = frame.shape[:2]
    color = LEVEL_COLORS[alert_level]
    label = LEVEL_LABELS[alert_level]

    # ── Alert banner ──
    alpha = 0.35 if alert_level > 0 else 0.15
    overlay = frame.copy()

    if alert_level == 3 and flash_state:
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
    else:
        cv2.rectangle(overlay, (0, 0), (w, 60), color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # ── Label text ──
    cv2.putText(frame, label, (10, 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)

    # ── Metrics panel (bottom-left) ──
    panel_items = [
        f"EAR: {ear:.3f}",
        f"MAR: {mar:.3f}",
        f"Blink/min: {blink_rate:.0f}",
        f"Head pitch: {pitch:.1f}°",
        f"Score: {fusion_score:.2f}",
        f"FPS: {fps:.1f}",
    ]
    panel_colors = [
        (0, 0, 255) if ear < INFERENCE_CONFIG["EAR_THRESHOLD"] else (255, 255, 255),
        (0, 0, 255) if mar > INFERENCE_CONFIG["MAR_THRESHOLD"] else (255, 255, 255),
        (255, 255, 255),
        (0, 0, 255) if abs(pitch) > INFERENCE_CONFIG["HEAD_PITCH_THRESHOLD"]
                    else (255, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
    ]
    bg = frame.copy()
    cv2.rectangle(bg, (0, h - 165), (220, h), (20, 20, 20), -1)
    frame = cv2.addWeighted(bg, 0.6, frame, 0.4, 0)

    for i, (txt, col) in enumerate(zip(panel_items, panel_colors)):
        cv2.putText(frame, txt, (8, h - 150 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

    # ── Score bar ──
    bar_w = int(w * fusion_score)
    bar_col = (0, 255, 0) if fusion_score < 0.4 else \
              (0, 165, 255) if fusion_score < 0.7 else (0, 0, 255)
    cv2.rectangle(frame, (0, h - 10), (w, h), (50, 50, 50), -1)
    cv2.rectangle(frame, (0, h - 10), (bar_w, h), bar_col, -1)
    cv2.putText(frame, "Drowsiness Score",
                (w // 2 - 65, h - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)

    # ── Trigger audio ──
    if alert_level != _last_level:
        if alert_level == 0:
            _audio.stop()
        else:
            _audio.play(alert_level)
        _last_level = alert_level

    return frame
