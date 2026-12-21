"""One-command runner for audit-repaired Step 3 & Step 5 pipeline."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "build_streaming_dataset_and_timing.py",
    "run_loso_classification.py",
    "run_regression_fairness_sensitivity.py",
    "run_latency_quantization_and_feedback.py",
    "make_step3_5_figures_and_report.py",
]


def main():
    for s in SCRIPTS:
        print(f"\n{'=' * 72}\nRunning {s}\n{'=' * 72}", flush=True)
        subprocess.run([sys.executable, str(ROOT / s)], check=True)


if __name__ == "__main__":
    main()
