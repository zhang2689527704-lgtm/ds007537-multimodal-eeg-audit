"""Step 2A: Build unified 20-second TTL-aligned multimodal window dataset (N=30 x 45 unique windows = 1,350).

Aligns all modalities on the exact hardware 20-s TTL grid (30 unique SM windows + 15 unique PV windows):
  - EEG (64-ch): FIR 50 Hz notch + 0.5-95 Hz 2nd-order Butterworth + fast 250 Hz-fitted ICA EOG removal
    + bad-channel detection/interpolation + CAR -> global & regional 5-band log-power, relative power,
    SNR, theta/alpha & beta/(alpha+theta) indices, frontal alpha asymmetry, plus 64x5 channel tensor (NPZ).
  - Eye-Tracking & IMU (BIDS beh/): pupil (L/R/mean/diff/slope), 2D gaze (X/Y mean/SD/dispersion/stability/
    velocity), 3D gaze depth Z, valid %, IMU accel (masked for <1 m/s^2 drop-zero) & gyro magnitude,
    plus normalized 2D gaze histogram grids (50x50) per subject x session for heatmap visualization.
  - PPG & GSR (BrainVision AUX1/AUX2): full-session bandpass PPG peaks + cvxEDA decomposition sliced onto
    each 20-s window -> HR, RMSSD, SDNN, tonic SCL mean/slope, phasic mean, SCR count & amplitude.
  - Behavioral annotations (derivatives/et_annotation/): per-window tap/swipe/drag counts & I-VT Fixation/
    Saccade/EyesNotFound proportions.
"""
import argparse
import concurrent.futures
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from scipy import stats
from scipy.signal import butter, filtfilt, find_peaks, welch

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

WORKSPACE_ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS_ROOT = WORKSPACE_ROOT / "ds007537"
AUDIT_OUT = WORKSPACE_ROOT / "audit_repro" / "outputs"
OUT_DIR = WORKSPACE_ROOT / "analysis_step2" / "outputs"
CACHE_DIR = OUT_DIR / "subject_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = [f"sub-{i:02d}" for i in range(1, 31)]
SEED = 97
EPOCH_SEC = 20.0
AMP_REJECT_V = 300e-6
WELCH_WINDOW_S = 4.0
ONE_SEC_LO, ONE_SEC_HI = 0.95, 1.05
PD_MIN, PD_MAX = 1.5, 9.0
EDA_FS = 10
SCR_AMP_MIN = 0.05

BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}
EOG_CHANNELS = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8"]

# Standard anatomical scalp ROIs (extended 10-20)
ROIS = {
    "frontal_mid": ["AFz", "Fz", "FCz", "F1", "F2", "FC1", "FC2"],
    "frontal_all": ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
    "central": ["FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4"],
    "parietal": ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "CP3", "CP1", "CPz", "CP2", "CP4"],
    "occipital": ["PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"],
    "temporal": ["FT9", "FT7", "T7", "TP9", "TP7", "FT8", "FT10", "T8", "TP8", "TP10"],
}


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


def load_bids_eeg_and_aux(sub: str) -> tuple[mne.io.BaseRaw, np.ndarray, np.ndarray, float, pd.DataFrame]:
    eeg_dir = BIDS_ROOT / sub / "eeg"
    raw = mne.io.read_raw_brainvision(str(eeg_dir / f"{sub}_task-phoneuse_eeg.vhdr"), preload=True, verbose=False)
    sfreq = float(raw.info["sfreq"])

    ch_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_channels.tsv", sep="\t")
    type_map = {str(r["name"]): ("eeg" if str(r["type"]).upper() == "EEG" else "misc")
                for _, r in ch_df.iterrows() if str(r["name"]) in raw.ch_names}
    raw.set_channel_types(type_map, verbose=False)

    ppg_all = raw.get_data(picks="PPG")[0].copy()
    gsr_all = raw.get_data(picks="GSR")[0].copy()
    raw.pick_types(eeg=True, eog=False, ecg=False, misc=False, stim=False, exclude="bads")

    elec_df = pd.read_csv(eeg_dir / f"{sub}_space-CapTrak_electrodes.tsv", sep="\t")
    with open(eeg_dir / f"{sub}_space-CapTrak_coordsystem.json", "r", encoding="utf-8") as f:
        coord_meta = json.load(f)
    ch_pos = {}
    for _, r in elec_df.iterrows():
        name = str(r["name"])
        if name in raw.ch_names:
            try:
                xyz = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=float)
                if np.all(np.isfinite(xyz)):
                    ch_pos[name] = xyz
            except (ValueError, TypeError):
                pass
    lm = coord_meta.get("AnatomicalLandmarkCoordinates", {})
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.array(lm["NAS"], dtype=float) if "NAS" in lm else None,
        lpa=np.array(lm["LPA"], dtype=float) if "LPA" in lm else None,
        rpa=np.array(lm["RPA"], dtype=float) if "RPA" in lm else None,
        coord_frame="head",
    )
    raw.set_montage(montage, on_missing="warn", verbose=False)
    ev_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_events.tsv", sep="\t")
    return raw, ppg_all, gsr_all, sfreq, ev_df


def clean_eeg_fast(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, int, int]:
    """Fast reproducible EEG cleaning: FIR 50 Hz notch + 0.5-95 Hz IIR + 250 Hz-fitted ICA + bad interp + CAR."""
    raw.notch_filter(freqs=[50.0], method="fir", verbose=False)
    raw.filter(l_freq=0.5, h_freq=95.0, method="iir",
               iir_params=dict(order=2, ftype="butter"), verbose=False)

    # Fit ICA on 1-45 Hz 250 Hz downsampled copy (MNE recommended for speed & convergence), apply to 1000 Hz raw
    raw_ica = raw.copy().filter(1.0, 45.0, verbose=False).resample(250.0, verbose=False)
    ica = ICA(n_components=None, method="fastica", max_iter=300, random_state=SEED, verbose=False)
    ica.fit(raw_ica, verbose=False)
    eog_idx, _ = ica.find_bads_eog(raw_ica, ch_name=EOG_CHANNELS, verbose=False)
    ica.exclude = [int(i) for i in eog_idx[:5]]
    ica.apply(raw, verbose=False)

    # Bad channel detection (var |z|>3 or 6-NN corr <0.35 on 0.5-45 Hz copy)
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    raw_bad = raw.copy().filter(0.5, 45.0, verbose=False)
    data = raw_bad.get_data(picks=picks)
    var = np.var(data, axis=1)
    z_var = (var - var.mean()) / (var.std() + 1e-12)
    var_bads = {raw_bad.ch_names[picks[i]] for i in np.where(np.abs(z_var) > 3.0)[0]}

    pos = np.array([raw_bad.info["chs"][p]["loc"][:3] for p in picks])
    corr_mat = np.corrcoef(data)
    corr_bads = set()
    for i in range(len(picks)):
        dists = np.linalg.norm(pos - pos[i], axis=1)
        dists[i] = np.inf
        nn_idx = np.argsort(dists)[:6]
        if float(np.nanmean(corr_mat[i, nn_idx])) < 0.35:
            corr_bads.add(raw_bad.ch_names[picks[i]])
    all_bads = sorted(var_bads | corr_bads)
    if all_bads:
        raw.info["bads"] = all_bads
        raw.interpolate_bads(reset_bads=True, verbose=False)

    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj()
    return raw, len(all_bads), len(ica.exclude)


def compute_eeg_window_features(seg: np.ndarray, sfreq: float, ch_names: list[str]) -> tuple[dict, np.ndarray]:
    """Compute global + regional 5-band EEG features for one 20-s window (64 x N)."""
    max_uv = float(np.max(np.abs(seg)) * 1e6)
    freqs, psd = welch(seg, fs=sfreq, nperseg=int(sfreq * WELCH_WINDOW_S), axis=-1)

    noise_mask = (freqs >= 45.0) & (freqs <= 95.0) & ~((freqs >= 48.0) & (freqs <= 52.0))
    noise_pow = psd[:, noise_mask].mean(axis=-1)
    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_pow = psd[:, total_mask].mean(axis=-1) + 1e-30

    ch_idx = {ch: i for i, ch in enumerate(ch_names)}
    band_logp = {}
    band_relp = {}
    band_snr = {}
    tensor_64x5 = np.zeros((len(ch_names), len(BANDS)), dtype=np.float32)

    for b_i, (bname, (flo, fhi)) in enumerate(BANDS.items()):
        bmask = (freqs >= flo) & (freqs <= fhi)
        bpow = psd[:, bmask].mean(axis=-1)
        logp = 10.0 * np.log10(bpow + 1e-30)
        relp = bpow / total_pow
        snr = 10.0 * np.log10((bpow + 1e-30) / (noise_pow + 1e-30))
        band_logp[bname] = logp
        band_relp[bname] = relp
        band_snr[bname] = snr
        tensor_64x5[:, b_i] = logp.astype(np.float32)

    feats = {
        "eeg_max_uv": round(max_uv, 2),
        "eeg_clean_flag": int(max_uv <= AMP_REJECT_V * 1e6),
    }
    for bname in BANDS:
        feats[f"eeg_snr_{bname}"] = round(float(band_snr[bname].mean()), 4)
        feats[f"eeg_logp_{bname}"] = round(float(band_logp[bname].mean()), 4)
        feats[f"eeg_relp_{bname}"] = round(float(band_relp[bname].mean()), 5)

    # Regional band log-power & SNR
    for roi_name, roi_chs in ROIS.items():
        idxs = [ch_idx[c] for c in roi_chs if c in ch_idx]
        if not idxs:
            continue
        for bname in ("Delta", "Theta", "Alpha", "Beta", "Gamma"):
            feats[f"eeg_{roi_name}_logp_{bname}"] = round(float(band_logp[bname][idxs].mean()), 4)

    # Key psychophysiological indices
    fm_theta = feats["eeg_frontal_mid_logp_Theta"]
    post_alpha = feats["eeg_occipital_logp_Alpha"]
    feats["eeg_theta_alpha_diff_db"] = round(fm_theta - post_alpha, 4)  # log-ratio = dB difference
    feats["eeg_global_alpha_minus_theta_snr"] = round(feats["eeg_snr_Alpha"] - feats["eeg_snr_Theta"], 4)
    # Engagement index: Beta / (Alpha + Theta) in linear power averaged across channels
    eng_idx = float(np.mean(band_relp["Beta"] / (band_relp["Alpha"] + band_relp["Theta"] + 1e-12)))
    feats["eeg_engagement_beta_at"] = round(eng_idx, 5)
    # Frontal Alpha Asymmetry (log power F4 - F3)
    if "F4" in ch_idx and "F3" in ch_idx:
        feats["eeg_faa_f4_f3"] = round(float(band_logp["Alpha"][ch_idx["F4"]] - band_logp["Alpha"][ch_idx["F3"]]), 4)
    else:
        feats["eeg_faa_f4_f3"] = np.nan

    return feats, tensor_64x5


def prepare_session_ppg_gsr(ppg_seg: np.ndarray, gsr_seg: np.ndarray, fs: float) -> dict:
    """Compute session-level PPG peaks and cvxEDA tonic/phasic curves for clean 20-s window slicing."""
    nyq = fs / 2.0
    b, a = butter(2, [0.5 / nyq, 5.0 / nyq], btype="band")
    ppg_filt = filtfilt(b, a, ppg_seg)
    peaks, _ = find_peaks(ppg_filt, distance=fs * 0.4, prominence=np.std(ppg_filt) * 0.5)
    peak_times_s = peaks / fs

    eda_10 = nk.signal_resample(gsr_seg, sampling_rate=fs, desired_sampling_rate=EDA_FS)
    eda_clean = nk.eda_clean(eda_10, sampling_rate=EDA_FS)
    decomp = nk.eda_phasic(eda_clean, sampling_rate=EDA_FS, method="cvxeda")
    tonic = decomp["EDA_Tonic"].to_numpy()
    phasic = decomp["EDA_Phasic"].to_numpy()
    _, info = nk.eda_peaks(phasic, sampling_rate=EDA_FS, method="neurokit", amplitude_min=SCR_AMP_MIN)
    scr_peaks_s = np.asarray(info["SCR_Peaks"], dtype=float) / EDA_FS
    scr_amps = np.asarray(info["SCR_Amplitude"], dtype=float)
    return {
        "peak_times_s": peak_times_s,
        "tonic_10hz": tonic,
        "phasic_10hz": phasic,
        "scr_peaks_s": scr_peaks_s,
        "scr_amps": scr_amps,
    }


def slice_ppg_gsr_window(sess_phys: dict, rel_start_s: float, rel_end_s: float) -> dict:
    # PPG beats inside [rel_start_s, rel_end_s]
    pt = sess_phys["peak_times_s"]
    w_peaks = pt[(pt >= rel_start_s) & (pt <= rel_end_s)]
    hr = rmssd = sdnn = np.nan
    if len(w_peaks) >= 5:
        ibi = np.diff(w_peaks)
        # Filter physiological IBIs (0.33-1.5 s => 40-180 bpm)
        ibi_valid = ibi[(ibi >= 0.333) & (ibi <= 1.5)]
        if len(ibi_valid) >= 4:
            hr = float(60.0 / np.mean(ibi_valid))
            sdnn = float(np.std(ibi_valid, ddof=1) * 1000.0)
            diffs = np.diff(ibi_valid)
            if len(diffs) >= 2:
                rmssd = float(np.sqrt(np.mean(diffs ** 2)) * 1000.0)
                if rmssd > 300.0:
                    rmssd = np.nan

    # GSR 10 Hz tonic/phasic slice
    i0 = max(0, int(round(rel_start_s * EDA_FS)))
    i1 = min(len(sess_phys["tonic_10hz"]), int(round(rel_end_s * EDA_FS)))
    if i1 - i0 >= 10:
        t_seg = sess_phys["tonic_10hz"][i0:i1]
        p_seg = sess_phys["phasic_10hz"][i0:i1]
        scl_mean = float(np.mean(t_seg))
        t_axis = np.arange(len(t_seg), dtype=float) / EDA_FS
        scl_slope = float(stats.linregress(t_axis, t_seg).slope)
        phasic_mean = float(np.mean(np.clip(p_seg, 0, None)))
    else:
        scl_mean = scl_slope = phasic_mean = np.nan

    scr_t = sess_phys["scr_peaks_s"]
    scr_a = sess_phys["scr_amps"]
    mask_scr = (scr_t >= rel_start_s) & (scr_t < rel_end_s)
    scr_count = int(mask_scr.sum())
    scr_amp = float(np.nanmean(scr_a[mask_scr])) if scr_count > 0 else np.nan

    return {
        "ppg_n_beats": int(len(w_peaks)),
        "ppg_hr_bpm": round(hr, 3) if np.isfinite(hr) else np.nan,
        "ppg_rmssd_ms": round(rmssd, 3) if np.isfinite(rmssd) else np.nan,
        "ppg_sdnn_ms": round(sdnn, 3) if np.isfinite(sdnn) else np.nan,
        "gsr_scl_mean_uS": round(scl_mean, 4) if np.isfinite(scl_mean) else np.nan,
        "gsr_scl_slope_uS_s": round(scl_slope, 5) if np.isfinite(scl_slope) else np.nan,
        "gsr_phasic_mean_uS": round(phasic_mean, 4) if np.isfinite(phasic_mean) else np.nan,
        "gsr_scr_count": scr_count,
        "gsr_scr_rate_per_min": round(scr_count * (60.0 / EPOCH_SEC), 2),
        "gsr_scr_amp_uS": round(scr_amp, 4) if np.isfinite(scr_amp) else np.nan,
    }


def load_et_and_annotation(sub: str) -> dict:
    """Load BIDS ET, IMU, TTL events, and Tobii Pro Lab et_annotation gestures/I-VT."""
    beh = BIDS_ROOT / sub / "beh"
    et = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
    imu = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
    ev = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")

    for c in ["timestamp", "x_coordinate", "y_coordinate", "gaze_status",
              "gaze3d_z", "pupil_size_left", "pupil_size_right"]:
        et[c] = pd.to_numeric(et[c], errors="coerce")
    for c in ["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]:
        imu[c] = pd.to_numeric(imu[c], errors="coerce")

    t0_us = float(np.nanmin([
        et["timestamp"].min(), imu["timestamp"].min(),
        pd.to_numeric(ev["onset"], errors="coerce").min(),
    ]))
    ttl_in = ev[(ev["direction"].astype(str) == "in") & (pd.to_numeric(ev["value"], errors="coerce") == 1.0)]
    ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
    t_s = (ts_us - t0_us) / 1e6
    ts_us = ts_us[t_s > 1.0]
    t_s = t_s[t_s > 1.0]
    clusters = split_consecutive(np.where((np.diff(t_s) >= ONE_SEC_LO) & (np.diff(t_s) <= ONE_SEC_HI))[0])

    # In SM & PV start bursts, cluster[-1]+1 is the FIRST S 12 / S 22 trigger (6th pulse of 6-pulse cluster;
    # for sub-12 PV which had 5 pulses, verify against the 14 subsequent 20-s pulses!)
    sm_first_s12_us = float(ts_us[clusters[0][-1] + 1])
    sm_end_us = float(ts_us[clusters[1][0]])
    pv_mid = ts_us[(ts_us > ts_us[clusters[2][-1] + 1] + 0.5e6) & (ts_us < ts_us[clusters[3][0]] - 0.5e6)]
    # Exact S 22 start is 20 s before the first periodic mid-PV pulse (handles sub-12 cleanly too!)
    pv_first_s22_us = float(pv_mid[0] - 20.0e6) if len(pv_mid) == 14 else float(ts_us[clusters[2][-1] + 1])
    pv_end_us = float(ts_us[clusters[3][0]])

    # Also compute 50x50 2D gaze density histograms for SM and PV (status==0, x,y in [0,1])
    gaze_hists = {}
    for sess_name, (a, b) in [("SM", (sm_first_s12_us, sm_end_us)), ("PV", (pv_first_s22_us, pv_end_us))]:
        g = et[(et["timestamp"] >= a) & (et["timestamp"] <= b) & (et["gaze_status"] == 0)]
        gx = g["x_coordinate"].to_numpy()
        gy = g["y_coordinate"].to_numpy()
        valid = np.isfinite(gx) & np.isfinite(gy) & (gx >= 0) & (gx <= 1) & (gy >= 0) & (gy <= 1)
        h, _, _ = np.histogram2d(gx[valid], gy[valid], bins=50, range=[[0.0, 1.0], [0.0, 1.0]])
        gaze_hists[sess_name] = h.astype(np.float32)

    # Stream et_annotation for per-window I-VT & behavioral gestures
    annot_path = BIDS_ROOT / "derivatives" / "et_annotation" / f"{sub}_event_annotated_physio.tsv"
    usecols = ["Recording timestamp [μs]", "Sensor", "Event", "Eye movement type"]
    ev_chunks, ivt_chunks = [], []
    for chunk in pd.read_csv(annot_path, sep="\t", usecols=lambda c: c in usecols, chunksize=100_000, low_memory=False):
        c_ev = chunk[chunk["Event"].notna()][["Recording timestamp [μs]", "Event"]]
        if len(c_ev):
            ev_chunks.append(c_ev)
        c_et = chunk[chunk["Sensor"] == "Eye Tracker"][["Recording timestamp [μs]", "Eye movement type"]]
        if len(c_et):
            ivt_chunks.append(c_et)
    ev_ann = pd.concat(ev_chunks, ignore_index=True)
    ivt_ann = pd.concat(ivt_chunks, ignore_index=True)
    ev_ann["ts_us"] = pd.to_numeric(ev_ann["Recording timestamp [μs]"], errors="coerce")
    ev_ann["Event_clean"] = ev_ann["Event"].astype(str).str.strip().str.lower()
    ivt_ann["ts_us"] = pd.to_numeric(ivt_ann["Recording timestamp [μs]"], errors="coerce")

    sync_hi = np.sort(ev_ann.loc[ev_ann["Event_clean"] == "syncportinhigh", "ts_us"].dropna().values)
    sync_hi = sync_hi[sync_hi / 1e6 > 1.0]
    ann_clusters = split_consecutive(np.where((np.diff(sync_hi / 1e6) >= ONE_SEC_LO) & (np.diff(sync_hi / 1e6) <= ONE_SEC_HI))[0])
    ann_sm_s12_us = float(sync_hi[ann_clusters[0][-1] + 1])
    ann_pv_mid = sync_hi[(sync_hi > sync_hi[ann_clusters[2][-1] + 1] + 0.5e6) & (sync_hi < sync_hi[ann_clusters[3][0]] - 0.5e6)]
    ann_pv_s22_us = float(ann_pv_mid[0] - 20.0e6) if len(ann_pv_mid) == 14 else float(sync_hi[ann_clusters[2][-1] + 1])

    gest_ann = ev_ann[ev_ann["Event_clean"].isin({"tap", "tab", "swipe", "drag"})].copy()

    return {
        "et": et,
        "imu": imu,
        "sm_t0_us": sm_first_s12_us,
        "pv_t0_us": pv_first_s22_us,
        "gaze_hists": gaze_hists,
        "gest_ann": gest_ann,
        "ivt_ann": ivt_ann,
        "ann_sm_t0_us": ann_sm_s12_us,
        "ann_pv_t0_us": ann_pv_s22_us,
    }


def slice_et_window(et_pack: dict, sess: str, rel_start_s: float, rel_end_s: float) -> dict:
    et = et_pack["et"]
    imu = et_pack["imu"]
    t0 = et_pack["sm_t0_us"] if sess == "SM" else et_pack["pv_t0_us"]
    a_us = t0 + rel_start_s * 1e6
    b_us = t0 + rel_end_s * 1e6

    et_w = et[(et["timestamp"] >= a_us) & (et["timestamp"] < b_us)]
    imu_w = imu[(imu["timestamp"] >= a_us) & (imu["timestamp"] < b_us)]

    valid_pct = float((et_w["gaze_status"] == 0).mean() * 100.0) if len(et_w) else np.nan
    et_v = et_w[et_w["gaze_status"] == 0]

    # Pupil
    p_l = et_v["pupil_size_left"].dropna().to_numpy()
    p_l = p_l[(p_l >= PD_MIN) & (p_l <= PD_MAX)]
    p_r = et_v["pupil_size_right"].dropna().to_numpy()
    p_r = p_r[(p_r >= PD_MIN) & (p_r <= PD_MAX)]
    pl_m = float(p_l.mean()) if len(p_l) >= 5 else np.nan
    pr_m = float(p_r.mean()) if len(p_r) >= 5 else np.nan
    p_mean = float(np.nanmean([pl_m, pr_m])) if (np.isfinite(pl_m) or np.isfinite(pr_m)) else np.nan
    p_sd = float(np.nanmean([p_l.std() if len(p_l) >= 5 else np.nan, p_r.std() if len(p_r) >= 5 else np.nan]))
    p_diff = abs(pl_m - pr_m) if (np.isfinite(pl_m) and np.isfinite(pr_m)) else np.nan

    # Gaze position, dispersion, stability, velocity, 3D depth
    gp = et_v[["timestamp", "x_coordinate", "y_coordinate"]].dropna()
    if len(gp) >= 5:
        gx, gy = gp["x_coordinate"].to_numpy(), gp["y_coordinate"].to_numpy()
        gt = gp["timestamp"].to_numpy() / 1e6
        gx_m, gx_sd = float(gx.mean()), float(gx.std())
        gy_m, gy_sd = float(gy.mean()), float(gy.std())
        disp = float(np.sqrt(gx_sd ** 2 + gy_sd ** 2))
        stab = float(1.0 / (1.0 + disp * 10.0))  # bounded (0,1], higher = more stable gaze
        dt = np.diff(gt)
        valid_dt = dt > 1e-4
        if valid_dt.sum() >= 3:
            vel = np.sqrt(np.diff(gx)[valid_dt] ** 2 + np.diff(gy)[valid_dt] ** 2) / dt[valid_dt]
            g_vel = float(np.median(vel))
        else:
            g_vel = np.nan
    else:
        gx_m = gx_sd = gy_m = gy_sd = disp = stab = g_vel = np.nan

    gz = et_v["gaze3d_z"].dropna().to_numpy()
    gz = gz[(gz > 50.0) & (gz < 10000.0)]
    gz_m = float(np.median(gz)) if len(gz) >= 5 else np.nan
    gz_sd = float(np.std(gz)) if len(gz) >= 5 else np.nan

    # IMU (enforce physical gravity magnitude bounds [7.0, 13.0] m/s^2 to catch partial-axis/scaling corruption)
    ac = imu_w[["accel_x", "accel_y", "accel_z"]].dropna().to_numpy()
    if len(ac) >= 5:
        ac_mag = np.sqrt((ac ** 2).sum(axis=1))
        ac_valid = (ac_mag >= 7.0) & (ac_mag <= 13.0)
        drop_pct = float((~ac_valid).mean() * 100.0)
        ac_clean = ac_mag[ac_valid]
        # Require >=50% physically valid samples inside the 20-s window
        ac_m = float(ac_clean.mean()) if len(ac_clean) >= max(5, int(0.5 * len(ac_mag))) else np.nan
        ac_sd = float(ac_clean.std()) if len(ac_clean) >= max(5, int(0.5 * len(ac_mag))) else np.nan
    else:
        ac_m = ac_sd = drop_pct = np.nan

    gyr = imu_w[["gyro_x", "gyro_y", "gyro_z"]].dropna().to_numpy()
    if len(gyr) >= 5:
        gyr_mag = np.sqrt((gyr ** 2).sum(axis=1))
        gyr_m = float(gyr_mag.mean())
        gyr_sd = float(gyr_mag.std())
    else:
        gyr_m = gyr_sd = np.nan

    # et_annotation gestures & I-VT
    ann_t0 = et_pack["ann_sm_t0_us"] if sess == "SM" else et_pack["ann_pv_t0_us"]
    aa_us = ann_t0 + rel_start_s * 1e6
    ab_us = ann_t0 + rel_end_s * 1e6

    g_ann = et_pack["gest_ann"]
    gw = g_ann[(g_ann["ts_us"] >= aa_us) & (g_ann["ts_us"] < ab_us)]
    n_tap = int(gw["Event_clean"].isin({"tap", "tab"}).sum())
    n_swipe = int((gw["Event_clean"] == "swipe").sum())
    n_drag = int((gw["Event_clean"] == "drag").sum())

    ivt = et_pack["ivt_ann"]
    iw = ivt[(ivt["ts_us"] >= aa_us) & (ivt["ts_us"] < ab_us)]
    if len(iw) >= 5:
        vc = iw["Eye movement type"].value_counts(normalize=True) * 100.0
        fix_pct = float(vc.get("Fixation", 0.0))
        sac_pct = float(vc.get("Saccade", 0.0))
        enf_pct = float(vc.get("EyesNotFound", 0.0))
    else:
        fix_pct = sac_pct = enf_pct = np.nan

    return {
        "et_valid_pct": round(valid_pct, 2) if np.isfinite(valid_pct) else np.nan,
        "et_pupil_left_mm": round(pl_m, 4) if np.isfinite(pl_m) else np.nan,
        "et_pupil_right_mm": round(pr_m, 4) if np.isfinite(pr_m) else np.nan,
        "et_pupil_mean_mm": round(p_mean, 4) if np.isfinite(p_mean) else np.nan,
        "et_pupil_sd_mm": round(p_sd, 4) if np.isfinite(p_sd) else np.nan,
        "et_pupil_diff_mm": round(p_diff, 4) if np.isfinite(p_diff) else np.nan,
        "et_gaze_x_mean": round(gx_m, 4) if np.isfinite(gx_m) else np.nan,
        "et_gaze_x_sd": round(gx_sd, 4) if np.isfinite(gx_sd) else np.nan,
        "et_gaze_y_mean": round(gy_m, 4) if np.isfinite(gy_m) else np.nan,
        "et_gaze_y_sd": round(gy_sd, 4) if np.isfinite(gy_sd) else np.nan,
        "et_gaze_dispersion": round(disp, 4) if np.isfinite(disp) else np.nan,
        "et_gaze_stability": round(stab, 4) if np.isfinite(stab) else np.nan,
        "et_gaze_vel_med": round(g_vel, 4) if np.isfinite(g_vel) else np.nan,
        "et_gaze3d_z_med_mm": round(gz_m, 2) if np.isfinite(gz_m) else np.nan,
        "et_gaze3d_z_sd_mm": round(gz_sd, 2) if np.isfinite(gz_sd) else np.nan,
        "imu_accel_clean_mean": round(ac_m, 4) if np.isfinite(ac_m) else np.nan,
        "imu_accel_clean_sd": round(ac_sd, 4) if np.isfinite(ac_sd) else np.nan,
        "imu_accel_drop_pct": round(drop_pct, 2) if np.isfinite(drop_pct) else np.nan,
        "imu_gyro_mean": round(gyr_m, 4) if np.isfinite(gyr_m) else np.nan,
        "imu_gyro_sd": round(gyr_sd, 4) if np.isfinite(gyr_sd) else np.nan,
        "beh_n_tap": n_tap,
        "beh_n_swipe": n_swipe,
        "beh_n_drag": n_drag,
        "beh_n_gestures": n_tap + n_swipe + n_drag,
        "et_ivt_fixation_pct": round(fix_pct, 2) if np.isfinite(fix_pct) else np.nan,
        "et_ivt_saccade_pct": round(sac_pct, 2) if np.isfinite(sac_pct) else np.nan,
        "et_ivt_eyesnotfound_pct": round(enf_pct, 2) if np.isfinite(enf_pct) else np.nan,
    }


def process_subject(sub: str, force: bool = False) -> tuple[pd.DataFrame, np.ndarray, list[str], dict]:
    csv_cache = CACHE_DIR / f"{sub}_windows.csv"
    npz_cache = CACHE_DIR / f"{sub}_arrays.npz"
    if not force and csv_cache.exists() and npz_cache.exists():
        df_sub = pd.read_csv(csv_cache)
        arr = np.load(npz_cache, allow_pickle=False)
        return df_sub, arr["eeg_64x5"], list(arr["ch_names"]), {"SM": arr["hist_sm"], "PV": arr["hist_pv"]}

    t0 = time.time()
    np.random.seed(SEED)

    raw, ppg_all, gsr_all, sfreq, ev_df = load_bids_eeg_and_aux(sub)
    raw, n_bads, n_eog = clean_eeg_fast(raw)
    ch_names = list(raw.ch_names)
    eeg_data = raw.get_data()

    # Deduplicated TTL trigger samples for S 12, S 13, S 22, S 23
    def get_uniq_samples(code: str) -> np.ndarray:
        pat = re.compile(rf"S\s*{code}$")
        m = ev_df["trial_type"].astype(str).str.strip().apply(lambda s: bool(pat.search(s)))
        return np.sort(ev_df.loc[m, "sample"].drop_duplicates().to_numpy(dtype=int))

    s12_samp = get_uniq_samples("12")
    s13_samp = get_uniq_samples("13")
    s22_samp = get_uniq_samples("22")
    s23_samp = get_uniq_samples("23")

    # Session-level PPG/GSR preprocessing
    phys_sm = prepare_session_ppg_gsr(ppg_all[s12_samp[0]:s13_samp[0] + 1], gsr_all[s12_samp[0]:s13_samp[0] + 1], sfreq)
    phys_pv = prepare_session_ppg_gsr(ppg_all[s22_samp[0]:s23_samp[0] + 1], gsr_all[s22_samp[0]:s23_samp[0] + 1], sfreq)

    # Load ET + IMU + et_annotation
    et_pack = load_et_and_annotation(sub)

    win_samp = int(round(EPOCH_SEC * sfreq))
    rows = []
    tensors = []

    for sess, trig_samps, phys_sess in [("SM", s12_samp, phys_sm), ("PV", s22_samp, phys_pv)]:
        t_start_samp = int(trig_samps[0])
        for w_idx, samp0 in enumerate(trig_samps):
            samp1 = min(int(samp0) + win_samp, eeg_data.shape[1])
            rel_start_s = (int(samp0) - t_start_samp) / sfreq
            rel_end_s = rel_start_s + EPOCH_SEC

            eeg_feats, t64x5 = compute_eeg_window_features(eeg_data[:, int(samp0):samp1], sfreq, ch_names)
            phys_feats = slice_ppg_gsr_window(phys_sess, rel_start_s, rel_end_s)
            et_feats = slice_et_window(et_pack, sess, rel_start_s, rel_end_s)

            row = {
                "subject": sub,
                "session": sess,
                "window_idx": w_idx,
                "rel_start_s": round(rel_start_s, 3),
                "eeg_fast_bads": n_bads,
                "eeg_fast_eog": n_eog,
                **eeg_feats,
                **et_feats,
                **phys_feats,
            }
            rows.append(row)
            tensors.append(t64x5)

    df_sub = pd.DataFrame(rows)
    tensor_arr = np.stack(tensors, axis=0)  # (45, 64, 5)

    df_sub.to_csv(csv_cache, index=False)
    np.savez_compressed(
        npz_cache,
        eeg_64x5=tensor_arr,
        ch_names=np.array(ch_names),
        hist_sm=et_pack["gaze_hists"]["SM"],
        hist_pv=et_pack["gaze_hists"]["PV"],
    )
    print(f"  [{sub}] {time.time() - t0:5.1f}s | wins={len(df_sub)} | cleanEEG={df_sub['eeg_clean_flag'].sum()}/{len(df_sub)} "
          f"| SM_Alpha={df_sub.loc[df_sub.session=='SM','eeg_snr_Alpha'].mean():.2f} "
          f"PV_Alpha={df_sub.loc[df_sub.session=='PV','eeg_snr_Alpha'].mean():.2f}", flush=True)
    return df_sub, tensor_arr, ch_names, et_pack["gaze_hists"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    print(f"=== Step 2A: Building 20-s TTL-Aligned Multimodal Dataset (N=30, workers={args.workers}) ===", flush=True)
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_subject, s, args.force): s for s in SUBJECTS}
        for fut in concurrent.futures.as_completed(futs):
            sub = futs[fut]
            results[sub] = fut.result()

    # Merge with participant metadata, questionnaires & QC tier
    meta = pd.read_csv(AUDIT_OUT / "anomaly_registry.csv")[
        ["subject", "age", "sex", "app_type", "hand", "audio", "orientation", "sas_total", "mppus_total", "qc_tier"]
    ]

    dfs, tensors_all = [], []
    ref_chs = None
    hist_sm_list, hist_pv_list = [], []

    for sub in SUBJECTS:
        df_s, t_arr, chs, hists = results[sub]
        if ref_chs is None:
            ref_chs = chs
        idx_map = {c: i for i, c in enumerate(chs)}
        aligned = t_arr[:, [idx_map[c] for c in ref_chs], :]
        dfs.append(df_s)
        tensors_all.append(aligned)
        hist_sm_list.append(hists["SM"])
        hist_pv_list.append(hists["PV"])

    full_df = pd.concat(dfs, ignore_index=True).merge(meta, on="subject", how="left")
    full_df.to_csv(OUT_DIR / "windows_20s_multimodal.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "windows_20s_eeg_64ch_and_hists.npz",
        eeg_64x5=np.concatenate(tensors_all, axis=0),  # (1350, 64, 5)
        ch_names=np.array(ref_chs),
        subjects=np.array(SUBJECTS),
        gaze_hist_sm=np.stack(hist_sm_list, axis=0),  # (30, 50, 50)
        gaze_hist_pv=np.stack(hist_pv_list, axis=0),  # (30, 50, 50)
    )

    print(f"\nDone in {(time.time() - t_all)/60:.2f} min! Total windows: {len(full_df)} "
          f"(SM={int((full_df.session=='SM').sum())}, PV={int((full_df.session=='PV').sum())})")
    print(f"Saved: {OUT_DIR / 'windows_20s_multimodal.csv'}")
    print(f"Saved: {OUT_DIR / 'windows_20s_eeg_64ch_and_hists.npz'}")


if __name__ == "__main__":
    main()
