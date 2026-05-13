import os
import sys
import yaml
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from Scripts.STT.STT_VAD import run_stt_pipeline
from Scripts.Fuzzy.STT_Fuzzy import apply_fuzzy_correction
from Scripts.Fuzzy.STT_NLP_metrix import evaluate_mwer

def main():
    print("\n" + "="*60)
    print("  EGD STT Pipeline (STT -> Fuzzy -> mWER)")
    print("="*60 + "\n")

    config_path = os.path.join(PROJECT_ROOT, "config/endoscopy_stt.yaml")

    start_time = time.time()

    print(f"\n[Step 1] Running STT + VAD Pipeline")
    raw_csv_path = run_stt_pipeline(config_path=config_path)

    if not raw_csv_path or not os.path.exists(raw_csv_path):
        print("[Error] Step 1 failed. Exiting.")
        return

    print(f"\n[Step 2] Fuzzy Matching")
    fuzzy_csv_path = apply_fuzzy_correction(raw_csv_path)

    if not fuzzy_csv_path or not os.path.exists(fuzzy_csv_path):
        print("[Error] Step 2 failed. Exiting.")
        return

    # [Step 3] Medical NLP Metrics Evaluation (mWER)
    print(f"\n[Step 3] Evaluating Medical NLP Metrics (mWER)")
    evaluate_mwer(fuzzy_csv_path)

    total_duration = time.time() - start_time
    print("\n" + "="*60)
    print(f"  Unified Pipeline Completed in {total_duration:.2f} seconds.")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
