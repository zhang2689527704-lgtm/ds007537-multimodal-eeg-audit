"""Step 2: Reproduce Eye-Tracking, PPG/GSR (cvxEDA), and derivatives/et_annotation behavioral events (N=30)."""
import json
import re
import warnings
from pathlib import Path

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt, find_peaks

from config import BIDS_ROOT, OUTPUT_DIR, SUBJECTS

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ONE_SEC_LO, ONE_SEC_HI = 0.95, 1.05
PD_MIN, PD_MAX = 1.5, 9.0
EDA_FS = 10
SCR_AMPLITUDE_MIN = 0.05


def split_consecutive(indices: np.ndarray) -> list[list[int]]:
    if len(indices) == 0:
        return []
    groups, cur = [], [int(indices[0])]
    for i in range(1, len(indices)):
        if int(indices[i]) == int(indices[i - 1]) + 1:
            cur.append(int(indices[i]))
        else:
            groups.append(cur)
            cur = [int(indices[i])]
    groups.append(cur)
    return groups


def read_bids_tsv_gz(tsv_path: Path) -> pd.DataFrame:
    json_path = Path(str(tsv_path).replace(".tsv.gz", ".json"))
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pd.read_csv(
        tsv_path, sep="\t", header=None, names=meta["Columns"],
        na_values="n/a", keep_default_na=True,
    )


def get_et_ttl_bounds_us(ev_et: pd.DataFrame, t0_us: float) -> tuple[tuple[float, float], tuple[float, float]]:
    ttl_in = ev_et[
        (ev_et["direction"].astype(str) == "in")
        & (pd.to_numeric(ev_et["value"], errors="coerce") == 1.0)
    ].copy()
    ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
    t_s = (ts_us - t0_us) / 1e6
    keep = t_s > 1.0
    ts_us = ts_us[keep]
    t_s = t_s[keep]
    diffs = np.diff(t_s)
    idx = np.where((diffs >= ONE_SEC_LO) & (diffs <= ONE_SEC_HI))[0]
    clusters = split_consecutive(idx)
    if len(clusters) < 4:
        raise ValueError(f"Expected >=4 TTL clusters, got {len(clusters)}")
    sm_bounds = (float(ts_us[clusters[0][0]]), float(ts_us[clusters[1][-1] + 1]))
    pv_bounds = (float(ts_us[clusters[2][0]]), float(ts_us[clusters[3][-1] + 1]))
    return sm_bounds, pv_bounds


def repro_et_subject(sub: str) -> list[dict]:
    beh = BIDS_ROOT / sub / "beh"
    et = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
    imu = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
    ev = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")

    for c in ["timestamp", "x_coordinate", "y_coordinate", "gaze_status",
              "gaze3d_x", "gaze3d_y", "gaze3d_z", "pupil_size_left", "pupil_size_right"]:
        if c in et.columns:
            et[c] = pd.to_numeric(et[c], errors="coerce")
    for c in ["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]:
        if c in imu.columns:
            imu[c] = pd.to_numeric(imu[c], errors="coerce")

    t0_us = float(np.nanmin([
        et["timestamp"].min(), imu["timestamp"].min(),
        pd.to_numeric(ev["onset"], errors="coerce").min(),
    ]))
    sm_bounds, pv_bounds = get_et_ttl_bounds_us(ev, t0_us)

    rows = []
    for label, (t_start, t_end) in [("SM", sm_bounds), ("PV", pv_bounds)]:
        et_s = et[(et["timestamp"] >= t_start) & (et["timestamp"] <= t_end)].copy()
        imu_s = imu[(imu["timestamp"] >= t_start) & (imu["timestamp"] <= t_end)].copy()
        et_s["t_rel_s"] = (et_s["timestamp"] - t_start) / 1e6

        rec = {
            "subject": sub,
            "session": label,
            "duration_s": round((t_end - t_start) / 1e6, 2),
        }

        # Pupil (left & right, status==0, 1.5-9.0 mm)
        for eye in ("left", "right"):
            col = f"pupil_size_{eye}"
            sub_p = et_s[(et_s["gaze_status"] == 0) & et_s[col].notna()]
            vals = sub_p[col].values
            t_min = sub_p["t_rel_s"].values / 60.0
            mask = (vals >= PD_MIN) & (vals <= PD_MAX)
            v_clean = vals[mask]
            t_clean = t_min[mask]
            if len(v_clean) > 2:
                sl = stats.linregress(t_clean, v_clean).slope
                rec[f"pupil_mean_{eye}"] = round(float(np.mean(v_clean)), 4)
                rec[f"pupil_sd_{eye}"] = round(float(np.std(v_clean)), 4)
                rec[f"pupil_median_{eye}"] = round(float(np.median(v_clean)), 4)
                rec[f"pupil_n_{eye}"] = int(len(v_clean))
                rec[f"pupil_slope_{eye}"] = round(float(sl), 5)
            else:
                for k in ("mean", "sd", "median", "n", "slope"):
                    rec[f"pupil_{k}_{eye}"] = np.nan

        if np.isfinite(rec["pupil_mean_left"]) and np.isfinite(rec["pupil_mean_right"]):
            rec["pupil_bilateral_abs_diff"] = round(abs(rec["pupil_mean_left"] - rec["pupil_mean_right"]), 4)
        else:
            rec["pupil_bilateral_abs_diff"] = np.nan

        # 2D & 3D gaze (status==0)
        gp = et_s[(et_s["gaze_status"] == 0) & et_s["x_coordinate"].notna() & et_s["y_coordinate"].notna()]
        rec["gaze_n"] = int(len(gp))
        rec["gaze_x_mean"] = round(float(gp["x_coordinate"].mean()), 4) if len(gp) else np.nan
        rec["gaze_x_sd"] = round(float(gp["x_coordinate"].std(ddof=1)), 4) if len(gp) > 1 else np.nan
        rec["gaze_y_mean"] = round(float(gp["y_coordinate"].mean()), 4) if len(gp) else np.nan
        rec["gaze_y_sd"] = round(float(gp["y_coordinate"].std(ddof=1)), 4) if len(gp) > 1 else np.nan
        gp3 = et_s[(et_s["gaze_status"] == 0) & et_s["gaze3d_z"].notna()]
        rec["gaze3d_z_mean_mm"] = round(float(gp3["gaze3d_z"].mean()), 2) if len(gp3) else np.nan
        rec["gaze3d_z_sd_mm"] = round(float(gp3["gaze3d_z"].std(ddof=1)), 2) if len(gp3) > 1 else np.nan

        # Tracking quality % (gaze_status == 0 over all cyclopean samples)
        valid_rate = float((et_s["gaze_status"] == 0).mean() * 100.0) if len(et_s) else np.nan
        rec["gaze_valid_pct"] = round(valid_rate, 2)

        # IMU accelerometer & gyroscope Euclidean magnitude
        ac = imu_s[["accel_x", "accel_y", "accel_z"]].dropna()
        gy = imu_s[["gyro_x", "gyro_y", "gyro_z"]].dropna()
        if len(ac):
            ac_mag = np.sqrt((ac.to_numpy() ** 2).sum(axis=1))
            rec["accel_mag_mean"] = round(float(ac_mag.mean()), 4)
            rec["accel_mag_sd"] = round(float(ac_mag.std()), 4)
            rec["accel_zero_pct"] = round(float((ac_mag < 1.0).mean() * 100.0), 2)
        else:
            rec["accel_mag_mean"] = rec["accel_mag_sd"] = rec["accel_zero_pct"] = np.nan

        if len(gy):
            gy_mag = np.sqrt((gy.to_numpy() ** 2).sum(axis=1))
            rec["gyro_mag_mean"] = round(float(gy_mag.mean()), 4)
            rec["gyro_mag_sd"] = round(float(gy_mag.std()), 4)
        else:
            rec["gyro_mag_mean"] = rec["gyro_mag_sd"] = np.nan

        rows.append(rec)
    return rows


# --- PPG & GSR ---
def bandpass_filter(signal: np.ndarray, fs: float, low: float = 0.5, high: float = 5.0, order: int = 2) -> np.ndarray:
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def compute_ppg_sqi(signal: np.ndarray, fs: float) -> tuple[int, float]:
    if len(signal) < fs * 10 or np.std(signal) < 1e-6:
        return 0, np.nan
    filtered = bandpass_filter(signal, fs)
    peaks, _ = find_peaks(filtered, distance=fs * 0.4, prominence=np.std(filtered) * 0.3)
    if len(peaks) < 5:
        return 0, np.nan
    ibi = np.diff(peaks) / fs
    ibi_sd = float(np.std(ibi))
    return (0 if ibi_sd > 0.25 else 1), ibi_sd


def compute_hrv(ppg_signal: np.ndarray, fs: float) -> tuple[float, float, float, int]:
    sqi, _ = compute_ppg_sqi(ppg_signal, fs)
    if sqi == 0:
        return np.nan, np.nan, np.nan, 0
    filtered = bandpass_filter(ppg_signal, fs)
    peaks, _ = find_peaks(filtered, distance=fs * 0.4, prominence=np.std(filtered) * 0.5)
    if len(peaks) < 5:
        return np.nan, np.nan, np.nan, 0
    ibi = np.diff(peaks) / fs
    if len(ibi) < 3:
        return np.nan, np.nan, np.nan, 0
    hr = 60.0 / float(np.mean(ibi))
    if hr < 40.0 or hr > 180.0:
        hr = np.nan
    rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000.0)
    if rmssd > 300.0:
        rmssd = np.nan
    sdnn = float(np.std(ibi, ddof=1) * 1000.0)
    return hr, rmssd, sdnn, sqi


def compute_eda_metrics(gsr_signal: np.ndarray, fs: float) -> tuple[float, float, float, int]:
    if np.std(gsr_signal) < 1e-6:
        return np.nan, np.nan, np.nan, 0
    eda = nk.signal_resample(gsr_signal, sampling_rate=fs, desired_sampling_rate=EDA_FS)
    eda = nk.eda_clean(eda, sampling_rate=EDA_FS)
    decomp = nk.eda_phasic(eda, sampling_rate=EDA_FS, method="cvxeda")
    tonic = decomp["EDA_Tonic"].to_numpy()
    phasic = decomp["EDA_Phasic"].to_numpy()
    _, info = nk.eda_peaks(phasic, sampling_rate=EDA_FS, method="neurokit", amplitude_min=SCR_AMPLITUDE_MIN)
    n_scr = len(info["SCR_Peaks"])
    amp = float(np.nanmean(info["SCR_Amplitude"])) if n_scr > 0 else np.nan
    return float(np.mean(tonic)), float(n_scr), amp, 1


def repro_ppg_gsr_subject(sub: str) -> dict:
    vhdr_path = BIDS_ROOT / sub / "eeg" / f"{sub}_task-phoneuse_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=False, verbose=False)
    fs = float(raw.info["sfreq"])
    events, event_id = mne.events_from_annotations(raw, verbose=False)

    # Normalize marker names (BrainVision uses 'Stimulus/S 12' or 'Stimulus/S   12')
    def find_first_sample(code_num: str) -> int:
        pat = re.compile(rf"S\s*{code_num}$")
        for k, v in event_id.items():
            if pat.search(k.strip()):
                hits = events[events[:, 2] == v, 0]
                if len(hits):
                    return int(hits[0])
        raise ValueError(f"Marker S {code_num} not found in {sub}")

    s12, s13 = find_first_sample("12"), find_first_sample("13")
    s22, s23 = find_first_sample("22"), find_first_sample("23")

    raw_aux = raw.pick(["PPG", "GSR"]).load_data()
    ppg_all = raw_aux.get_data(picks="PPG")[0]
    gsr_all = raw_aux.get_data(picks="GSR")[0]

    ppg_sm, gsr_sm = ppg_all[s12:s13 + 1], gsr_all[s12:s13 + 1]
    ppg_pv, gsr_pv = ppg_all[s22:s23 + 1], gsr_all[s22:s23 + 1]
    dur_sm = (s13 - s12) / fs
    dur_pv = (s23 - s22) / fs

    hr_sm, rmssd_sm, sdnn_sm, ppg_sqi_sm = compute_hrv(ppg_sm, fs)
    hr_pv, rmssd_pv, sdnn_pv, ppg_sqi_pv = compute_hrv(ppg_pv, fs)
    scl_sm, scr_n_sm, scr_amp_sm, gsr_sqi_sm = compute_eda_metrics(gsr_sm, fs)
    scl_pv, scr_n_pv, scr_amp_pv, gsr_sqi_pv = compute_eda_metrics(gsr_pv, fs)

    return {
        "subject": sub,
        "dur_sm_s": round(dur_sm, 2),
        "dur_pv_s": round(dur_pv, 2),
        "HR_SM": round(hr_sm, 3) if np.isfinite(hr_sm) else np.nan,
        "HR_PV": round(hr_pv, 3) if np.isfinite(hr_pv) else np.nan,
        "RMSSD_SM": round(rmssd_sm, 3) if np.isfinite(rmssd_sm) else np.nan,
        "RMSSD_PV": round(rmssd_pv, 3) if np.isfinite(rmssd_pv) else np.nan,
        "SDNN_SM": round(sdnn_sm, 3) if np.isfinite(sdnn_sm) else np.nan,
        "SDNN_PV": round(sdnn_pv, 3) if np.isfinite(sdnn_pv) else np.nan,
        "EDA_SCL_SM": round(scl_sm, 4) if np.isfinite(scl_sm) else np.nan,
        "EDA_SCL_PV": round(scl_pv, 4) if np.isfinite(scl_pv) else np.nan,
        "SCR_perMin_SM": round(scr_n_sm / dur_sm * 60.0, 4) if np.isfinite(scr_n_sm) else np.nan,
        "SCR_perMin_PV": round(scr_n_pv / dur_pv * 60.0, 4) if np.isfinite(scr_n_pv) else np.nan,
        "SCR_Amp_SM": round(scr_amp_sm, 4) if np.isfinite(scr_amp_sm) else np.nan,
        "SCR_Amp_PV": round(scr_amp_pv, 4) if np.isfinite(scr_amp_pv) else np.nan,
        "PPG_SQI_SM": ppg_sqi_sm,
        "PPG_SQI_PV": ppg_sqi_pv,
        "GSR_SQI_SM": gsr_sqi_sm,
        "GSR_SQI_PV": gsr_sqi_pv,
    }


# --- derivatives/et_annotation/ Behavioral Event & I-VT Audit ---
def audit_et_annotation_subject(sub: str) -> tuple[dict, list[dict]]:
    path = BIDS_ROOT / "derivatives" / "et_annotation" / f"{sub}_event_annotated_physio.tsv"
    usecols = [
        "Recording timestamp [μs]", "Sensor", "Event", "Event value",
        "Eye movement type", "Validity left", "Validity right",
    ]
    event_rows = []
    et_samples = []  # (ts_us, move_type, val_l, val_r)
    n_total_rows = 0

    for chunk in pd.read_csv(
        path, sep="\t", usecols=lambda c: c in usecols,
        chunksize=100_000, low_memory=False,
    ):
        n_total_rows += len(chunk)
        ev_sub = chunk[chunk["Event"].notna()][["Recording timestamp [μs]", "Event", "Event value"]]
        if len(ev_sub):
            event_rows.append(ev_sub)
        et_sub = chunk[chunk["Sensor"] == "Eye Tracker"][
            ["Recording timestamp [μs]", "Eye movement type", "Validity left", "Validity right"]
        ]
        if len(et_sub):
            et_samples.append(et_sub)

    ev_df = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame(columns=["Recording timestamp [μs]", "Event", "Event value"])
    et_df = pd.concat(et_samples, ignore_index=True) if et_samples else pd.DataFrame()

    ev_df["ts_us"] = pd.to_numeric(ev_df["Recording timestamp [μs]"], errors="coerce")
    ev_df["Event_clean"] = ev_df["Event"].astype(str).str.strip()

    # Align SyncPortInHigh bursts
    sync_hi = np.sort(ev_df.loc[ev_df["Event_clean"] == "SyncPortInHigh", "ts_us"].dropna().values)
    sync_hi_s = sync_hi / 1e6
    keep = sync_hi_s > 1.0
    sync_hi = sync_hi[keep]
    sync_hi_s = sync_hi_s[keep]
    diffs = np.diff(sync_hi_s)
    clusters = split_consecutive(np.where((diffs >= ONE_SEC_LO) & (diffs <= ONE_SEC_HI))[0])

    sm_start = sm_end = pv_start = pv_end = np.nan
    if len(clusters) >= 4:
        sm_start = float(sync_hi[clusters[0][0]])
        sm_end = float(sync_hi[clusters[1][-1] + 1])
        pv_start = float(sync_hi[clusters[2][0]])
        pv_end = float(sync_hi[clusters[3][-1] + 1])

    system_events = {
        "RecordingStart", "RecordingEnd", "SyncPortInHigh", "SyncPortInLow",
        "SyncPortOutHigh", "SyncPortOutLow", "Eye tracker Calibration start",
        "Eye tracker Calibration end",
    }
    beh_ev = ev_df[~ev_df["Event_clean"].isin(system_events)].copy()

    def assign_sess(ts: float) -> tuple[str, float]:
        if np.isfinite(sm_start) and sm_start <= ts <= sm_end:
            return "SM", (ts - sm_start) / 1e6
        if np.isfinite(pv_start) and pv_start <= ts <= pv_end:
            return "PV", (ts - pv_start) / 1e6
        return "Outside", np.nan

    gesture_records = []
    for _, r in beh_ev.iterrows():
        sess, rel_s = assign_sess(float(r["ts_us"]))
        gesture_records.append({
            "subject": sub,
            "timestamp_us": float(r["ts_us"]),
            "session": sess,
            "rel_time_s": round(rel_s, 3) if np.isfinite(rel_s) else np.nan,
            "event": r["Event_clean"],
            "event_value": "" if pd.isna(r["Event value"]) else str(r["Event value"]),
        })

    g_df = pd.DataFrame(gesture_records)
    unique_beh_labels = sorted(g_df["event"].unique().tolist()) if len(g_df) else []

    def count_ev(label_set: set[str], sess: str | None = None) -> int:
        if len(g_df) == 0:
            return 0
        sub_g = g_df[g_df["event"].str.lower().isin(label_set)]
        if sess is not None:
            sub_g = sub_g[sub_g["session"] == sess]
        return int(len(sub_g))

    # Note: dataset_description.json documents 'tab' (typo for tap), check both 'tab' and 'tap'
    n_tab_sm = count_ev({"tab", "tap"}, "SM")
    n_swipe_sm = count_ev({"swipe"}, "SM")
    n_drag_sm = count_ev({"drag"}, "SM")
    n_other_beh = int(len(g_df[~g_df["event"].str.lower().isin({"tab", "tap", "swipe", "drag"})])) if len(g_df) else 0
    n_beh_total = int(len(g_df))
    n_beh_sm = int((g_df["session"] == "SM").sum()) if len(g_df) else 0
    n_beh_pv = int((g_df["session"] == "PV").sum()) if len(g_df) else 0
    n_beh_out = int((g_df["session"] == "Outside").sum()) if len(g_df) else 0

    sm_dur_s = (sm_end - sm_start) / 1e6 if np.isfinite(sm_start) else np.nan
    pv_dur_s = (pv_end - pv_start) / 1e6 if np.isfinite(pv_start) else np.nan

    # I-VT Eye movement type proportions during SM & PV
    ivt_stats = {}
    if len(et_df) and np.isfinite(sm_start):
        et_df["ts_us"] = pd.to_numeric(et_df["Recording timestamp [μs]"], errors="coerce")
        for sess_name, (a, b) in [("sm", (sm_start, sm_end)), ("pv", (pv_start, pv_end))]:
            s = et_df[(et_df["ts_us"] >= a) & (et_df["ts_us"] <= b)]
            n_s = len(s)
            if n_s > 0:
                vc = s["Eye movement type"].value_counts(normalize=True) * 100.0
                ivt_stats[f"{sess_name}_fixation_pct"] = round(float(vc.get("Fixation", 0.0)), 2)
                ivt_stats[f"{sess_name}_saccade_pct"] = round(float(vc.get("Saccade", 0.0)), 2)
                ivt_stats[f"{sess_name}_eyesnotfound_pct"] = round(float(vc.get("EyesNotFound", 0.0)), 2)
                ivt_stats[f"{sess_name}_both_valid_pct"] = round(
                    float(((s["Validity left"] == "Valid") & (s["Validity right"] == "Valid")).mean() * 100.0), 2
                )
            else:
                for k in ("fixation_pct", "saccade_pct", "eyesnotfound_pct", "both_valid_pct"):
                    ivt_stats[f"{sess_name}_{k}"] = np.nan

    summary_row = {
        "subject": sub,
        "n_tsv_rows": n_total_rows,
        "sync_clusters": len(clusters),
        "annot_sm_dur_s": round(sm_dur_s, 2) if np.isfinite(sm_dur_s) else np.nan,
        "annot_pv_dur_s": round(pv_dur_s, 2) if np.isfinite(pv_dur_s) else np.nan,
        "unique_beh_labels": ",".join(unique_beh_labels),
        "n_beh_total": n_beh_total,
        "n_beh_sm": n_beh_sm,
        "n_beh_pv": n_beh_pv,
        "n_beh_outside": n_beh_out,
        "n_tab_sm": n_tab_sm,
        "n_swipe_sm": n_swipe_sm,
        "n_drag_sm": n_drag_sm,
        "n_other_beh": n_other_beh,
        "gesture_rate_sm_per_min": round(n_beh_sm / (sm_dur_s / 60.0), 2) if np.isfinite(sm_dur_s) and sm_dur_s > 0 else np.nan,
        **ivt_stats,
    }
    return summary_row, gesture_records


def main():
    print("=== Step 2: ET, PPG/GSR (cvxEDA), and et_annotation Reproduction (N=30) ===")

    # 1) Eye-Tracking
    et_rows = []
    for sub in SUBJECTS:
        et_rows.extend(repro_et_subject(sub))
    et_df = pd.DataFrame(et_rows)
    et_df.to_csv(OUTPUT_DIR / "step2_et_repro.csv", index=False)

    sm_et = et_df[et_df["session"] == "SM"].set_index("subject")
    pv_et = et_df[et_df["session"] == "PV"].set_index("subject")
    pupil_all = pd.concat([et_df["pupil_mean_left"], et_df["pupil_mean_right"]]).dropna()
    print(f"\n[ET] Pupil range: {pupil_all.min():.2f}-{pupil_all.max():.2f} mm (ref 2.76-6.10)")
    print(f"[ET] Bilateral diff: SM mean={sm_et['pupil_bilateral_abs_diff'].mean():.2f} (max {sm_et['pupil_bilateral_abs_diff'].max():.2f}), "
          f"PV mean={pv_et['pupil_bilateral_abs_diff'].mean():.2f} (max {pv_et['pupil_bilateral_abs_diff'].max():.2f})")
    print(f"[ET] Gaze X: SM {sm_et['gaze_x_mean'].mean():.3f}±{sm_et['gaze_x_mean'].std(ddof=1):.3f}, "
          f"PV {pv_et['gaze_x_mean'].mean():.3f}±{pv_et['gaze_x_mean'].std(ddof=1):.3f}")
    print(f"[ET] Gaze Y: SM {sm_et['gaze_y_mean'].mean():.3f}±{sm_et['gaze_y_mean'].std(ddof=1):.3f}, "
          f"PV {pv_et['gaze_y_mean'].mean():.3f}±{pv_et['gaze_y_mean'].std(ddof=1):.3f}")
    print(f"[ET] Accel mag: SM {sm_et['accel_mag_mean'].mean():.3f}±{sm_et['accel_mag_mean'].std(ddof=1):.3f}, "
          f"PV {pv_et['accel_mag_mean'].mean():.3f}±{pv_et['accel_mag_mean'].std(ddof=1):.3f}")
    print(f"[ET] Gyro mag: SM {sm_et['gyro_mag_mean'].mean():.3f}±{sm_et['gyro_mag_mean'].std(ddof=1):.3f}, "
          f"PV {pv_et['gyro_mag_mean'].mean():.3f}±{pv_et['gyro_mag_mean'].std(ddof=1):.3f} | "
          f"SM>PV: {int((sm_et['gyro_mag_mean'] > pv_et['gyro_mag_mean']).sum())}/30 (ref 21/30)")

    # 2) PPG & GSR
    phys_rows = []
    for sub in SUBJECTS:
        phys_rows.append(repro_ppg_gsr_subject(sub))
    phys_df = pd.DataFrame(phys_rows)
    phys_df.to_csv(OUTPUT_DIR / "step2_ppg_gsr_repro.csv", index=False)

    print(f"\n[PPG/GSR] HR: SM {phys_df['HR_SM'].mean():.2f}±{phys_df['HR_SM'].std(ddof=1):.2f}, "
          f"PV {phys_df['HR_PV'].mean():.2f}±{phys_df['HR_PV'].std(ddof=1):.2f}, "
          f"diff={(phys_df['HR_SM'] - phys_df['HR_PV']).mean():.2f}±{(phys_df['HR_SM'] - phys_df['HR_PV']).std(ddof=1):.2f}")
    print(f"[PPG/GSR] RMSSD: SM {phys_df['RMSSD_SM'].mean():.2f}±{phys_df['RMSSD_SM'].std(ddof=1):.2f}, "
          f"PV {phys_df['RMSSD_PV'].mean():.2f}±{phys_df['RMSSD_PV'].std(ddof=1):.2f}")
    print(f"[PPG/GSR] SCL: SM {phys_df['EDA_SCL_SM'].mean():.2f}±{phys_df['EDA_SCL_SM'].std(ddof=1):.2f}, "
          f"PV {phys_df['EDA_SCL_PV'].mean():.2f}±{phys_df['EDA_SCL_PV'].std(ddof=1):.2f} "
          f"[{pd.concat([phys_df['EDA_SCL_SM'], phys_df['EDA_SCL_PV']]).min():.3f}-"
          f"{pd.concat([phys_df['EDA_SCL_SM'], phys_df['EDA_SCL_PV']]).max():.3f}]")
    print(f"[PPG/GSR] SCR rate: SM {phys_df['SCR_perMin_SM'].mean():.2f}±{phys_df['SCR_perMin_SM'].std(ddof=1):.2f}, "
          f"PV {phys_df['SCR_perMin_PV'].mean():.2f}±{phys_df['SCR_perMin_PV'].std(ddof=1):.2f} | "
          f"PV<SM: {int((phys_df['SCR_perMin_PV'] < phys_df['SCR_perMin_SM']).sum())}/30 (ref 24/30)")
    print(f"[PPG/GSR] SCR amp: SM {phys_df['SCR_Amp_SM'].mean():.2f}±{phys_df['SCR_Amp_SM'].std(ddof=1):.2f}, "
          f"PV {phys_df['SCR_Amp_PV'].mean():.2f}±{phys_df['SCR_Amp_PV'].std(ddof=1):.2f}")

    # 3) derivatives/et_annotation/
    annot_summary_rows = []
    all_gestures = []
    for sub in SUBJECTS:
        s_row, g_rows = audit_et_annotation_subject(sub)
        annot_summary_rows.append(s_row)
        all_gestures.extend(g_rows)

    annot_sum_df = pd.DataFrame(annot_summary_rows)
    gest_df = pd.DataFrame(all_gestures)
    annot_sum_df.to_csv(OUTPUT_DIR / "step2_et_annotation_summary.csv", index=False)
    gest_df.to_csv(OUTPUT_DIR / "step2_et_annotation_events.csv", index=False)

    print(f"\n[et_annotation] Total behavioral events: {len(gest_df)} across {len(annot_sum_df)} subjects")
    if len(gest_df):
        print(f"  Event types: {gest_df['event'].value_counts().to_dict()}")
        print(f"  By session:  {gest_df['session'].value_counts().to_dict()}")
        print(f"  Subjects with 0 SM gestures: {annot_sum_df.loc[annot_sum_df['n_beh_sm'] == 0, 'subject'].tolist()}")


if __name__ == "__main__":
    main()
