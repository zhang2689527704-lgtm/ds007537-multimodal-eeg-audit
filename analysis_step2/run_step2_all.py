"""Run full Step 2 pipeline: 20-s TTL-aligned feature extraction, statistical analysis, figures & report."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ["build_20s_dataset.py", "--workers", "6"],
    ["run_step2_stats.py"],
    ["make_step2_figures.py"],
]


def main():
    for cmd in SCRIPTS:
        print(f"\n{'=' * 70}\nRunning {' '.join(cmd)}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, str(ROOT / cmd[0]), *cmd[1:]], check=True)


if __name__ == "__main__":
    main()
