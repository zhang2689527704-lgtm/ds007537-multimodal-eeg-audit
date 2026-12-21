"""Central configuration for ds007537 BIDS audit and Technical Validation reproduction."""
from pathlib import Path

WORKSPACE_ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS_ROOT = WORKSPACE_ROOT / "ds007537"
OFFICIAL_REPO = WORKSPACE_ROOT / "ecf-natural-smartphone-neurophysiology"
OUTPUT_DIR = WORKSPACE_ROOT / "audit_repro" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = [f"sub-{i:02d}" for i in range(1, 31)]

# Paper published reference metrics (Scientific Data, N=30, v2.0.2)
PAPER_REF = {
    "n_subjects": 30,
    "n_female": 10,
    "age_mean": 25.1,
    "app_counts": {"S": 15, "G": 13, "R": 2},
    "sas": {"cronbach_alpha": 0.928, "mean": 106.2, "sd": 26.8, "min": 36, "max": 161},
    "mppus": {"cronbach_alpha": 0.741, "mean": 135.4, "sd": 34.2, "min": 71, "max": 201},
    "et_duration": {
        "sm_mean_s": 609.90, "sm_sd_s": 0.01, "sm_min_s": 609.85, "sm_max_s": 609.91,
        "pv_mean_s": 309.90, "pv_sd_s": 0.18, "pv_min_s": 308.93, "pv_max_s": 309.96,
    },
    "et_metrics": {
        "pupil_range_mm": (2.76, 6.10),
        "bilateral_diff_sm_mm": 0.19,
        "bilateral_diff_pv_mm": 0.28,
        "bilateral_diff_sm_max_mm": 0.60,
        "bilateral_diff_pv_max_mm": 0.78,
        "gaze_x_sm": (0.528, 0.051),
        "gaze_x_pv": (0.493, 0.046),
        "gaze_y_sm": (0.570, 0.106),
        "gaze_y_pv": (0.315, 0.096),
        "accel_sm": (9.214, 2.122),
        "accel_pv": (9.838, 1.374),
        "gyro_sm": (1.631, 0.811),
        "gyro_pv": (1.382, 0.544),
        "gyro_sm_gt_pv_count": 21,
    },
    "ppg_gsr": {
        "hr_sm": (75.44, 10.76),
        "hr_pv": (74.02, 10.79),
        "hr_diff": (1.42, 2.70),
        "rmssd_sm": (57.39, 38.82),
        "rmssd_pv": (52.78, 30.65),
        "scr_rate_sm": (3.00, 1.31),
        "scr_rate_pv": (1.96, 1.21),
        "scr_pv_lt_sm_count": 24,
        "scr_amp_sm": (0.34, 0.43),
        "scr_amp_pv": (0.24, 0.30),
        "scl_sm": (6.13, 3.57),
        "scl_pv": (5.82, 3.44),
        "scl_range": (0.568, 21.283),
    },
    "eeg_qc": {
        "ica_eog_mean": 4.57, "ica_eog_min": 2, "ica_eog_max": 5,
        "bad_ch_mean": 9.60, "bad_ch_sd": 4.98, "bad_ch_min": 2, "bad_ch_max": 20,
        "sm_rej_mean_n": 2.8, "sm_rej_pct": 4.7,
        "pv_rej_mean_n": 1.9, "pv_rej_pct": 6.4,
    },
    "eeg_table1": {
        ("SM", "Delta"): {"mean": 14.30, "sd": 3.60, "median": 14.28, "min": 7.27, "max": 25.90},
        ("PV", "Delta"): {"mean": 15.28, "sd": 3.71, "median": 15.29, "min": 7.27, "max": 25.15},
        ("SM", "Theta"): {"mean": 9.57, "sd": 3.30, "median": 9.67, "min": 2.40, "max": 15.93},
        ("PV", "Theta"): {"mean": 10.28, "sd": 2.87, "median": 10.14, "min": 2.30, "max": 15.64},
        ("SM", "Alpha"): {"mean": 8.44, "sd": 3.56, "median": 8.13, "min": 0.26, "max": 16.14},
        ("PV", "Alpha"): {"mean": 10.90, "sd": 3.33, "median": 10.61, "min": 0.05, "max": 16.14},
        ("SM", "Beta"): {"mean": 5.22, "sd": 2.34, "median": 4.94, "min": 0.88, "max": 11.15},
        ("PV", "Beta"): {"mean": 6.07, "sd": 2.30, "median": 5.99, "min": -0.21, "max": 11.00},
        ("SM", "Gamma"): {"mean": 3.18, "sd": 1.03, "median": 3.24, "min": 1.32, "max": 5.16},
        ("PV", "Gamma"): {"mean": 3.07, "sd": 1.09, "median": 3.05, "min": 0.42, "max": 5.58},
    },
}
