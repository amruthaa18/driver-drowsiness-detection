"""
Real-Time Driver Drowsiness Detection
======================================
Run:  python detect.py
      python detect.py --model models/lightweight_ddd_final.h5
      python detect.py --video path/to/video.mp4  --no-display
"""

import cv2
import numpy as np
import tensorflow as tf
import argparse, time, os, sys
import mediapipe as mp

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config.config import (INFERENCE_CONFIG, LANDMARK_CONFIG,
                            MODEL_DIR, LOG_DIR)
from utils.features import (get_face_mesh, compute_ear, compute_mar,
                             estimate_head_pose, extract_eye_region,
                             DrowsinessTracker)
from utils.alerts import render_overlay

os.makedirs(LOG_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
#  Load model
# ─────────────────────────────────────────────────────────────
def load_model(model_path=None):
    if model_path and os.path.exists(model_path):
        print(f"[INFO] Loading model: {model_path}")
        model = tf.keras.models.load_model(model_path, compile=False)
        return model, False   # (model, is_tflite)

    # Try TFLite
    tflite_path = os.path.join(MODEL_DIR, "lightweight_ddd.tflite")
    if os.path.exists(tflite_path):
        print(f"[INFO] Loading TFLite model: {tflite_path}")
        interp = tf.lite.Interpreter(model_path=tflite_path)
        interp.allocate_tensors()
        return interp, True

    print("[WARN] No trained model found. Using threshold-only mode.")
    return None, False


def predict_keras(model, eye_crop):
    inp = eye_crop.astype(np.float32) / 255.0
    inp = np.expand_dims(inp, 0)
    pred = model.predict(inp, verbose=0)
    if pred.shape[-1] == 2:
        return float(pred[0][0])   # probability of closed / drowsy class
    return float(pred[0][0])


def predict_tflite(interp, eye_crop):
    in_det  = interp.get_input_details()
    out_det = interp.get_output_details()
    inp = eye_crop.astype(np.float32) / 255.0
    inp = np.expand_dims(inp, 0)
    interp.set_tensor(in_det[0]["index"], inp)
    interp.invoke()
    pred = interp.get_tensor(out_det[0]["index"])
    return float(pred[0][0])


# ─────────────────────────────────────────────────────────────
#  Main detection loop
# ─────────────────────────────────────────────────────────────
def run_detection(model_path=None, source=0, no_display=False,
                  record=False, log_csv=False):

    model, is_tflite = load_model(model_path)
    face_mesh = get_face_mesh()
    tracker   = DrowsinessTracker()

    # Video source
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  INFERENCE_CONFIG["FRAME_WIDTH"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INFERENCE_CONFIG["FRAME_HEIGHT"])
    cap.set(cv2.CAP_PROP_FPS,          INFERENCE_CONFIG["FPS_TARGET"])

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    # Recorder
    writer = None
    if record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = os.path.join(LOG_DIR, "output_recording.mp4")
        writer = cv2.VideoWriter(
            out_path, fourcc, 20,
            (INFERENCE_CONFIG["FRAME_WIDTH"], INFERENCE_CONFIG["FRAME_HEIGHT"]))
        print(f"[INFO] Recording to {out_path}")

    # CSV logger
    csv_file = None
    if log_csv:
        import csv
        csv_path = os.path.join(LOG_DIR, "detection_log.csv")
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["timestamp", "ear", "mar", "pitch",
                              "dl_prob", "fusion_score", "alert_level"])

    print("[INFO] Starting real-time detection … press 'q' to quit")

    fps_counter, fps_time = 0, time.time()
    fps_display   = 0.0
    flash_toggle  = True
    flash_counter = 0

    LEFT_EAR_PTS  = LANDMARK_CONFIG["LEFT_EYE_EAR"]
    RIGHT_EAR_PTS = LANDMARK_CONFIG["RIGHT_EYE_EAR"]
    MOUTH_PTS     = LANDMARK_CONFIG["MOUTH_MAR"]
    LEFT_EYE_FULL = LANDMARK_CONFIG["LEFT_EYE"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        ear, mar, pitch = 0.25, 0.0, 0.0
        dl_prob = 0.0

        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark

            # ── EAR ──
            left_ear  = compute_ear(lms, LEFT_EAR_PTS,  w, h)
            right_ear = compute_ear(lms, RIGHT_EAR_PTS, w, h)
            ear = (left_ear + right_ear) / 2.0

            # ── MAR ──
            mar = compute_mar(lms, MOUTH_PTS, w, h)

            # ── Head pose ──
            pitch, _, _ = estimate_head_pose(lms, frame.shape)

            # ── DL inference ──
            if model is not None:
                eye_crop = extract_eye_region(
                    frame, lms, LEFT_EYE_FULL, w, h)
                if is_tflite:
                    dl_prob = predict_tflite(model, eye_crop)
                else:
                    dl_prob = predict_keras(model, eye_crop)

        # ── Update tracker ──
        alert_level, fusion_score, blink_rate = tracker.update(
            ear, mar, pitch, dl_prob)

        # ── FPS ──
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_display  = fps_counter
            fps_counter  = 0
            fps_time     = time.time()

        # ── Flash toggle (severe alert) ──
        flash_counter += 1
        if flash_counter % 10 == 0:
            flash_toggle = not flash_toggle

        # ── Overlay ──
        annotated = render_overlay(
            frame.copy(), alert_level, fusion_score,
            ear, mar, blink_rate, pitch,
            fps=fps_display, flash_state=flash_toggle)

        if csv_file:
            import datetime
            csv_writer.writerow([
                datetime.datetime.now().isoformat(),
                f"{ear:.4f}", f"{mar:.4f}", f"{pitch:.2f}",
                f"{dl_prob:.4f}", f"{fusion_score:.4f}", alert_level])

        if writer:
            writer.write(annotated)

        if not no_display:
            cv2.imshow("Driver Drowsiness Detection – MMABA", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                snap_path = os.path.join(
                    LOG_DIR, f"snapshot_{int(time.time())}.jpg")
                cv2.imwrite(snap_path, annotated)
                print(f"[INFO] Snapshot saved: {snap_path}")
        else:
            # Headless: print stats every 30 frames
            if fps_counter % 30 == 0:
                print(f"[DETECT] EAR={ear:.3f} MAR={mar:.3f} "
                      f"Score={fusion_score:.3f} Level={alert_level}")

    cap.release()
    if writer:
        writer.release()
    if csv_file:
        csv_file.close()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("[INFO] Detection stopped.")


# ─────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection – MMABA")
    parser.add_argument("--model",      type=str, default=None,
                        help="Path to .h5 or .tflite model")
    parser.add_argument("--video",      type=str, default=None,
                        help="Path to video file (default: webcam)")
    parser.add_argument("--camera-id",  type=int, default=0,
                        help="Camera index (default 0)")
    parser.add_argument("--no-display", action="store_true",
                        help="Headless mode (no GUI window)")
    parser.add_argument("--record",     action="store_true",
                        help="Save output video")
    parser.add_argument("--log-csv",    action="store_true",
                        help="Log metrics to CSV")
    args = parser.parse_args()

    source = args.video if args.video else args.camera_id
    run_detection(
        model_path=args.model,
        source=source,
        no_display=args.no_display,
        record=args.record,
        log_csv=args.log_csv,
    )
