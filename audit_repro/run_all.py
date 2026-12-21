"""Run full ds007537 (N=30) BIDS audit, Technical Validation reproduction, and report generation."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "step1_bids_ttl_audit.py",
    "step2_et_physio_gesture_repro.py",
    "step3_eeg_table1_repro.py",
    "step4_compile_report.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n{'=' * 70}\nRunning {script}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], check=True)


if __name__ == "__main__":
    main()
