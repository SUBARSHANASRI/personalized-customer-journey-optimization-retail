"""
Day 1 - ML Level
Runs the full pipeline end-to-end: EDA -> feature engineering report ->
model training/comparison -> evaluation artifacts.

Usage (from day1_ML/src):
    python3 run_all.py
"""
import subprocess
import sys
import os
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Exploratory Data Analysis", "eda.py"),
    ("Feature Engineering Report", "feature_engineering.py"),
    ("Model Training & Comparison", "train_model.py"),
    ("Model Evaluation", "evaluate_model.py"),
]


def main():
    for title, script in STEPS:
        print("\n" + "=" * 70)
        print(f"STEP: {title}")
        print("=" * 70)
        script_path = os.path.join(CURRENT_DIR, script)
        result = subprocess.run([sys.executable, script_path])
        if result.returncode != 0:
            print(f"Step '{title}' failed. Aborting.")
            sys.exit(1)
    print("\nAll Day 1 (ML) steps completed successfully.")
    print("Outputs available in: ../outputs/")


if __name__ == "__main__":
    main()
