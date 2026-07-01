"""
Day 2 - Deep Learning Level
Runs the full DL pipeline end-to-end: train both models -> evaluation
artifacts -> comparison report against the Day 1 ML baseline.

Usage (from day2_DL/src):
    python3 run_all.py
"""
import subprocess
import sys

STEPS = [
    ("Train RNN + Deep MLP", "train.py"),
    ("Evaluation (confusion matrices, tuning report)", "evaluate.py"),
    ("Comparison with Day 1 ML baseline", "compare_with_ml.py"),
]


def main():
    for title, script in STEPS:
        print("\n" + "=" * 70)
        print(f"STEP: {title}")
        print("=" * 70)
        result = subprocess.run([sys.executable, f"src/{script}"])
        if result.returncode != 0:
            print(f"Step '{title}' failed. Aborting.")
            sys.exit(1)
    print("\nAll Day 2 (DL) steps completed successfully.")
    print("Outputs available in: ../outputs/")


if __name__ == "__main__":
    main()
