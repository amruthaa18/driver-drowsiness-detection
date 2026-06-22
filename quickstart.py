"""
Quick-Start Script
==================
Run this first to train on the demo dataset and verify everything works.
Then replace with your real dataset path.

Usage:
    python quickstart.py                         # demo mode
    python quickstart.py --dataset /path/to/mrl  # real MRL dataset
    python quickstart.py --skip-train            # skip training, go to detect
"""

import os, sys, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import MODEL_DIR

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    type=str, default=None)
    parser.add_argument("--epochs",     type=int, default=15)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-detect",action="store_true")
    parser.add_argument("--dashboard",  action="store_true",
                        help="Launch Streamlit dashboard instead of CV window")
    args = parser.parse_args()

    print("=" * 60)
    print("  Driver Drowsiness Detection – MMABA Quick-Start")
    print("=" * 60)

    model_path = os.path.join(MODEL_DIR, "lightweight_ddd_final.h5")

    # ── Step 1: Train ──────────────────────────────────────────
    if not args.skip_train:
        from src.train import train_lightweight
        print("\n[STEP 1] Training model …")
        use_demo = args.dataset is None
        if use_demo:
            print("[INFO] No dataset provided – using synthetic demo data.")
            print("[INFO] For production results, download the MRL Eye Dataset:")
            print("       http://mrl.cs.vsb.cz/data/eyedataset/")
        model, hist, metrics = train_lightweight(
            dataset_path=args.dataset,
            use_demo=use_demo,
            epochs=args.epochs,
            model_name="lightweight_ddd",
        )
        print(f"\n[DONE] Training complete.")
        print(f"  Accuracy : {metrics.get('accuracy',0)*100:.2f}%")
        print(f"  AUC      : {metrics.get('auc',0)*100:.2f}%")
    else:
        print("[STEP 1] Skipped (--skip-train)")

    # ── Step 2: Evaluate ───────────────────────────────────────
    if os.path.exists(model_path) and not args.skip_train:
        from src.evaluate import evaluate_model
        print("\n[STEP 2] Evaluating model …")
        evaluate_model(model_path=model_path,
                       use_demo=(args.dataset is None),
                       dataset_path=args.dataset)

    # ── Step 3: Launch detector ────────────────────────────────
    if not args.skip_detect:
        if args.dashboard:
            print("\n[STEP 3] Launching Streamlit dashboard …")
            os.system("streamlit run dashboard.py")
        else:
            print("\n[STEP 3] Launching real-time detector …")
            print("  Press 'q' to quit, 's' to save snapshot")
            from detect import run_detection
            run_detection(model_path=model_path if os.path.exists(model_path)
                          else None)

if __name__ == "__main__":
    main()
