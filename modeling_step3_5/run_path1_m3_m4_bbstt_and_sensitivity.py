"""Path 1 — Milestones M3 & M4 (R009–R012): BB-STT Reconciliation (N=21, 5-Fold vs LOSO, 1-s vs 20-s)
& Robustness / Calibration Sensitivity Checks on ds007537 (RTX 5060 GPU).

Executes:
  - R009 (B2): Direct BB-STT protocol reconciliation:
      (a) BB-STT N=21 cohort (sub-01..23 \\ {03,04}, 14 SV vs 7 Game) under Window 5-Fold CV,
          Subject GroupKFold-5, and Strict LOSO (20-s windows)
      (b) Fast vectorized 1-second non-ICA causal windows (N=28, 25,200 1-s segments; matching BB-STT
          1-s segmentation) evaluated under Window 5-Fold CV, Subject GroupKFold-5, and Strict LOSO
          on Full, GeoFree, and Cortical-Core (masked EOG/EMG & Delta/Gamma)
  - R010 (C1): Hyperparameter & inner-subject early-stopping invariance sweep
  - R011 (C2 & C3): Strict N=20 CLEAN+WARN retrain + Confound-matched SV-vs-Game subset LOSO
  - R012 (C4): Constructive within-subject 5-min PV baseline calibration upper bound on SV vs. Game
"""
import json
import sys
import time
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS_ROOT = ROOT / "ds007537"
STEP2_OUT = ROOT / "analysis_step2" / "outputs"
STEP3_OUT = ROOT / "modeling_step3_5" / "outputs"
OUT_DIR = STEP3_OUT / "path1_ablations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "modeling_step3_5"))
from features_and_models import (
    AUTO_COLS,
    EEG_TAB_COLS,
    FastMMNet,
    FoldPreprocessor,
    MODALITY_COLS,
    prepare_dataframe,
    seed_everything,
)
from build_streaming_dataset_and_timing import (
    BANDS,
    SOS_BP_EEG,
    SOS_LP_GSR,
    SOS_NOTCH_EEG,
    read_bids_tsv_gz,
    split_consecutive,
)
from run_path1_m1_m2_ablations import (
    DEVICE,
    EOG_EMG_CHANNELS,
    SEEDS,
    compute_auc,
    eval_participant_majvote_binary,
    run_classical_loso,
    run_neural_loso,
    train_fold_neural,
)

BBSTT_N21_SUBJECTS = [f"sub-{i:02d}" for i in range(1, 24) if i not in (3, 4)]


def run_cv_comparison(
    df: pd.DataFrame,
    eeg_t: np.ndarray,
    y: np.ndarray,
    modalities: tuple[str, ...],
    fusion_mode: str,
    n_classes: int,
    split_mode: str,
    seed: int = 42,
) -> dict:
    """Evaluate under window_5fold (leaky), subject_group5fold, or subject_loso."""
    n = len(df)
    probs = np.zeros((n, n_classes), dtype=np.float32)

    if split_mode == "window_5fold":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(n), y)
    elif split_mode == "subject_group5fold":
        splitter = GroupKFold(n_splits=5).split(np.zeros(n), y, groups=df["subject"].values)
    elif split_mode == "subject_loso":
        subjects = sorted(df["subject"].unique())
        splitter = [
            (np.where((df["subject"] != s).values)[0], np.where((df["subject"] == s).values)[0])
            for s in subjects
        ]
    else:
        raise ValueError(split_mode)

    for tr_idx, te_idx in splitter:
        probs[te_idx] = train_fold_neural(
            df.iloc[tr_idx], eeg_t[tr_idx], y[tr_idx],
            df.iloc[te_idx], eeg_t[te_idx],
            modalities=modalities,
            fusion_mode=fusion_mode,
            n_classes=n_classes,
            seed=seed,
        )

    yp = probs.argmax(axis=1)
    acc = float(accuracy_score(y, yp))
    f1 = float(f1_score(y, yp, average="macro"))
    auc = compute_auc(y, probs, n_classes)

    # Participant majority vote for binary SV vs Game (if between-subject binary)
    subjects = sorted(df["subject"].unique())
    sub_y_const = all(len(np.unique(y[(df["subject"] == s).values])) == 1 for s in subjects)
    mv_k, mv_acc, mv_p = np.nan, np.nan, np.nan
    if n_classes == 2 and sub_y_const:
        mv = eval_participant_majvote_binary(df, y, probs)
        mv_k, mv_acc, mv_p = mv["majvote_k"], mv["majvote_acc"], mv["majvote_binom_p"]
    return {
        "win_acc": round(acc, 4),
        "win_f1": round(f1, 4),
        "win_auc": round(auc, 4),
        "majvote_k": mv_k,
        "majvote_acc": round(mv_acc, 4) if pd.notna(mv_acc) else np.nan,
        "majvote_binom_p": round(mv_p, 4) if pd.notna(mv_p) else np.nan,
    }


def extract_1s_nonica_dataset(subjects: list[str], app_map: dict[str, str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Fast vectorized 1-second causal non-ICA feature extraction matching BB-STT's 1-s segmentation.
    Extracts 600 SM + 300 PV = 900 1-s windows per subject (25,200 windows for N=28):
      - EEG: 64-ch x 5 bands log-PSD (causal 0.5-95 Hz BP + 50 Hz notch + CAR, 1-s Hann FFT)
      - ET+IMU: pupil_mean, pupil_diff, gaze_x, gaze_y, gaze3d_z, accel_clean, gyro_mean
      - GSR: causal 10 Hz tonic & phasic mean
    """
    cache_pq = OUT_DIR / "windows_1s_bbstt_reconcile.npz"
    if cache_pq.exists():
        z = np.load(cache_pq, allow_pickle=True)
        meta = pd.DataFrame({
            "subject": z["subject"],
            "app_type": z["app_type"],
            "session": z["session"],
            "sec_idx": z["sec_idx"],
        })
        return meta, z["X"].astype(np.float32)

    print("  Extracting 1-second causal non-ICA segments across N=28 (25,200 1-s windows)...")
    ONE_SEC_LO, ONE_SEC_HI = 0.95, 1.05
    all_X = []
    meta_rows = []
    freqs = np.fft.rfftfreq(1000, d=1.0 / 1000.0)
    band_masks = [(freqs >= lo) & (freqs <= hi) for lo, hi in BANDS.values()]
    hann = np.hanning(1000).astype(np.float32)
    hann_norm = float(np.sum(hann ** 2) * 1000.0)

    for si, sub in enumerate(subjects):
        sub_dir = BIDS_ROOT / sub
        raw = mne.io.read_raw_brainvision(sub_dir / "eeg" / f"{sub}_task-phoneuse_eeg.vhdr", preload=True, verbose=False)
        ch_names_all = list(raw.ch_names)
        eeg_idx = [i for i, c in enumerate(ch_names_all) if c not in ("PPG", "GSR")]
        ch_names = [ch_names_all[i] for i in eeg_idx]
        all_data = raw.get_data()
        eeg_data = all_data[eeg_idx].astype(np.float64) * 1e6  # uV
        gsr_raw = all_data[ch_names_all.index("GSR")].astype(np.float64) if "GSR" in ch_names_all else np.zeros(raw.n_times)

        ev_df = pd.read_csv(sub_dir / "eeg" / f"{sub}_task-phoneuse_events.tsv", sep="\t")
        s12 = ev_df[ev_df["trial_type"].astype(str).str.strip().str.contains(r"S\s*12$", regex=True, na=False)].drop_duplicates(subset=["sample"]).sort_values("sample")
        s22 = ev_df[ev_df["trial_type"].astype(str).str.strip().str.contains(r"S\s*22$", regex=True, na=False)].drop_duplicates(subset=["sample"]).sort_values("sample")
        sm_s0 = int(s12["sample"].iloc[0])
        pv_s0 = int(s22["sample"].iloc[0])

        beh = sub_dir / "beh"
        cyc = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
        imu = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
        pe = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")
        for c in ["timestamp", "x_coordinate", "y_coordinate", "gaze_status", "gaze3d_z", "pupil_size_left", "pupil_size_right"]:
            cyc[c] = pd.to_numeric(cyc[c], errors="coerce")
        for c in ["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]:
            imu[c] = pd.to_numeric(imu[c], errors="coerce")
        ttl_in = pe[(pe["direction"].astype(str) == "in") & (pd.to_numeric(pe["value"], errors="coerce") == 1.0)]
        ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
        t0_us = float(np.nanmin([cyc["timestamp"].min(), imu["timestamp"].min(), ts_us.min()]))
        ts_us = ts_us[(ts_us - t0_us) / 1e6 > 1.0]
        t_s = (ts_us - t0_us) / 1e6
        clusters = split_consecutive(np.where((np.diff(t_s) >= ONE_SEC_LO) & (np.diff(t_s) <= ONE_SEC_HI))[0])
        sm_t0_us = float(ts_us[clusters[0][-1] + 1])
        pv_mid = ts_us[(ts_us > ts_us[clusters[2][-1] + 1] + 0.5e6) & (ts_us < ts_us[clusters[3][0]] - 0.5e6)]
        pv_t0_us = float(pv_mid[0] - 20.0e6) if len(pv_mid) == 14 else float(ts_us[clusters[2][-1] + 1])

        # Precompute ET/IMU derived arrays for fast searchsorted 1-s binning
        # BIDS cyclopean_physio.json: gaze_status 0 = valid, 1 = invalid
        cyc_ts = cyc["timestamp"].to_numpy(dtype=np.float64)
        valid_g = (cyc["gaze_status"].to_numpy(dtype=np.float64) == 0.0)
        pl_raw = cyc["pupil_size_left"].to_numpy(dtype=np.float64)
        pr_raw = cyc["pupil_size_right"].to_numpy(dtype=np.float64)
        pup_l = np.where(valid_g & (pl_raw > 1.5) & (pl_raw < 9.0), pl_raw, np.nan)
        pup_r = np.where(valid_g & (pr_raw > 1.5) & (pr_raw < 9.0), pr_raw, np.nan)
        pup_m = np.nanmean(np.vstack([pup_l, pup_r]), axis=0)
        pup_d = np.abs(pup_l - pup_r)
        gx_raw = cyc["x_coordinate"].to_numpy(dtype=np.float64)
        gy_raw = cyc["y_coordinate"].to_numpy(dtype=np.float64)
        gz_raw = cyc["gaze3d_z"].to_numpy(dtype=np.float64)
        gx = np.where(valid_g & (gx_raw >= -0.5) & (gx_raw <= 1.5), gx_raw, np.nan)
        gy = np.where(valid_g & (gy_raw >= -0.5) & (gy_raw <= 1.5), gy_raw, np.nan)
        gz = np.where(valid_g & (gz_raw > 0.0) & (gz_raw < 5000.0), gz_raw, np.nan)

        imu_ts = imu["timestamp"].to_numpy(dtype=np.float64)
        ac_mag = np.sqrt(imu["accel_x"].to_numpy() ** 2 + imu["accel_y"].to_numpy() ** 2 + imu["accel_z"].to_numpy() ** 2)
        ac_clean = np.where((ac_mag >= 7.0) & (ac_mag <= 13.0), ac_mag, np.nan)
        gy_mag = np.sqrt(imu["gyro_x"].to_numpy() ** 2 + imu["gyro_y"].to_numpy() ** 2 + imu["gyro_z"].to_numpy() ** 2)

        for sess, s0_eeg, t0_et, n_sec in [("SM", sm_s0, sm_t0_us, 600), ("PV", pv_s0, pv_t0_us, 300)]:
            s1_eeg = min(s0_eeg + n_sec * 1000, eeg_data.shape[1])
            n_avail = (s1_eeg - s0_eeg) // 1000
            if n_avail < n_sec:
                # Pad last samples if short (e.g. sub-12 PV 1s short)
                seg_e = np.zeros((64, n_sec * 1000), dtype=np.float64)
                seg_e[:, :n_avail * 1000] = eeg_data[:, s0_eeg:s0_eeg + n_avail * 1000]
                seg_g = np.zeros(n_sec * 1000, dtype=np.float64)
                seg_g[:n_avail * 1000] = gsr_raw[s0_eeg:s0_eeg + n_avail * 1000]
            else:
                seg_e = eeg_data[:, s0_eeg:s0_eeg + n_sec * 1000]
                seg_g = gsr_raw[s0_eeg:s0_eeg + n_sec * 1000]

            # Causal forward-only filter on session (zero future lookahead)
            ef = signal.sosfilt(SOS_NOTCH_EEG, seg_e, axis=-1)
            ef = signal.sosfilt(SOS_BP_EEG, ef, axis=-1)
            ef = ef - ef.mean(axis=0, keepdims=True)  # CAR
            # Reshape into (n_sec, 64, 1000) & compute vectorized FFT PSD
            ef_win = ef.reshape(64, n_sec, 1000).transpose(1, 0, 2).astype(np.float32)
            spec = np.abs(np.fft.rfft(ef_win * hann[None, None, :], axis=-1)) ** 2 / hann_norm
            eeg_bp = np.stack([10.0 * np.log10(spec[:, :, bm].mean(axis=-1) + 1e-30) for bm in band_masks], axis=-1)  # (n_sec, 64, 5)
            eeg_flat = eeg_bp.reshape(n_sec, 320)

            # Causal GSR 10 Hz
            g10 = seg_g[::100]
            g0 = float(g10[0]) if len(g10) else 0.0
            tonic = g0 + signal.sosfilt(SOS_LP_GSR, g10 - g0)
            phasic = np.clip(g10 - tonic, 0.0, None)
            gsr_feat = np.column_stack([
                tonic.reshape(n_sec, 10).mean(axis=1),
                phasic.reshape(n_sec, 10).mean(axis=1),
            ])

            # 1-s ET + IMU aggregates via searchsorted
            edges = t0_et + np.arange(n_sec + 1, dtype=np.float64) * 1e6
            c_idx = np.searchsorted(cyc_ts, edges)
            i_idx = np.searchsorted(imu_ts, edges)
            et_feat = np.full((n_sec, 9), np.nan, dtype=np.float32)
            for k in range(n_sec):
                a, b = c_idx[k], c_idx[k + 1]
                if b > a:
                    et_feat[k, 0] = np.nanmean(pup_m[a:b])
                    et_feat[k, 1] = np.nanmean(pup_d[a:b])
                    et_feat[k, 2] = np.nanmean(gx[a:b])
                    et_feat[k, 3] = np.nanstd(gx[a:b])
                    et_feat[k, 4] = np.nanmean(gy[a:b])
                    et_feat[k, 5] = np.nanstd(gy[a:b])
                    et_feat[k, 6] = np.nanmedian(gz[a:b])
                ia, ib = i_idx[k], i_idx[k + 1]
                if ib > ia:
                    et_feat[k, 7] = np.nanmean(ac_clean[ia:ib])
                    et_feat[k, 8] = np.nanmean(gy_mag[ia:ib])

            # Total 331 features: [0:320] EEG 64x5, [320:329] ET+IMU (9), [329:331] GSR (2)
            X_blk = np.hstack([eeg_flat, et_feat, gsr_feat]).astype(np.float32)
            all_X.append(X_blk)
            for k in range(n_sec):
                meta_rows.append((sub, app_map[sub], sess, k))
        if (si + 1) % 7 == 0 or si == len(subjects) - 1:
            print(f"    Extracted 1-s features for {si + 1}/{len(subjects)} subjects...")

    X_all = np.vstack(all_X).astype(np.float32)
    meta = pd.DataFrame(meta_rows, columns=["subject", "app_type", "session", "sec_idx"])
    np.savez_compressed(
        cache_pq,
        X=X_all,
        subject=meta["subject"].values,
        app_type=meta["app_type"].values,
        session=meta["session"].values,
        sec_idx=meta["sec_idx"].values,
        ch_names=np.array(ch_names),
    )
    return meta, X_all


def eval_1s_logreg(meta: pd.DataFrame, X: np.ndarray, y: np.ndarray, col_idx: np.ndarray, n_classes: int, split_mode: str) -> dict:
    n = len(meta)
    X_sub = X[:, col_idx]
    probs = np.zeros((n, n_classes), dtype=np.float32)
    if split_mode == "window_5fold":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n), y)
    elif split_mode == "subject_group5fold":
        splitter = GroupKFold(n_splits=5).split(np.zeros(n), y, groups=meta["subject"].values)
    else:
        subs = sorted(meta["subject"].unique())
        splitter = [(np.where((meta["subject"] != s).values)[0], np.where((meta["subject"] == s).values)[0]) for s in subs]

    for tr, te in splitter:
        med = np.nanmedian(X_sub[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isfinite(X_sub[tr]), X_sub[tr], med[None, :])
        Xte = np.where(np.isfinite(X_sub[te]), X_sub[te], med[None, :])
        sc = StandardScaler().fit(Xtr)
        Xtr = np.clip(sc.transform(Xtr), -8.0, 8.0)
        Xte = np.clip(sc.transform(Xte), -8.0, 8.0)
        clf = LogisticRegression(C=0.2, max_iter=400, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y[tr])
        probs[te] = clf.predict_proba(Xte)

    yp = probs.argmax(axis=1)
    out = {
        "win_acc": round(float(accuracy_score(y, yp)), 4),
        "win_f1": round(float(f1_score(y, yp, average="macro")), 4),
        "win_auc": round(compute_auc(y, probs, n_classes), 4),
        "majvote_k": np.nan, "majvote_acc": np.nan, "majvote_binom_p": np.nan,
    }
    if n_classes == 2 and all(len(np.unique(y[(meta["subject"] == s).values])) == 1 for s in meta["subject"].unique()):
        mv = eval_participant_majvote_binary(meta, y, probs)
        out["majvote_k"] = mv["majvote_k"]
        out["majvote_acc"] = round(mv["majvote_acc"], 4)
        out["majvote_binom_p"] = round(mv["majvote_binom_p"], 4)
    return out


def main():
    t0 = time.time()
    print(f"=== Path 1 M3+M4 (R009–R012): BB-STT Reconciliation & Sensitivity | Device: {DEVICE} ===")

    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    df_str = prepare_dataframe(pd.read_csv(STEP3_OUT / "windows_20s_streaming.csv"))
    t_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=True)["eeg_64x5"].astype(np.float32)
    str_npz = np.load(STEP3_OUT / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=True)
    t_str = str_npz["eeg_64x5"].astype(np.float32)
    ch_names = [str(c) for c in str_npz["ch_names"]]

    part_df = pd.read_csv(BIDS_ROOT / "participants.tsv", sep="\t").set_index("participant_id")
    for col in ("hand", "orientation", "audio"):
        df_off[col] = df_off["subject"].map(part_df[col])
        df_str[col] = df_str["subject"].map(part_df[col])
    app_map = part_df["app_type"].to_dict()

    y_bin = (df_off["session"] == "SM").astype(int).to_numpy()
    m_tri = df_off["app_type"].isin(["S", "G"]).to_numpy()
    df_off_tri = df_off.iloc[m_tri].reset_index(drop=True)
    df_str_tri = df_str.iloc[m_tri].reset_index(drop=True)
    t_off_tri = t_off[m_tri]
    t_str_tri = t_str[m_tri]
    y_tri = np.where(df_off_tri["session"] == "PV", 0, np.where(df_off_tri["app_type"] == "S", 1, 2))

    # =========================================================================
    # R009 (B2): BB-STT Reconciliation (N=21 & 1-s vs 20-s; 5-Fold vs LOSO)
    # =========================================================================
    print("\n--- R009-A (B2): 20-s Cohort & Split Reconciliation (N=21 BB-STT vs N=28 Full) ---")
    b2_rows = []
    for cohort_name, sub_list in [
        ("BBSTT_N21 (14SV/7G)", BBSTT_N21_SUBJECTS),
        ("Full_N28 (15SV/13G)", sorted(df_off_tri["subject"].unique())),
    ]:
        m_c = df_off["subject"].isin(sub_list).to_numpy()
        d_o3 = df_off.iloc[m_c].reset_index(drop=True)
        d_s3 = df_str.iloc[m_c].reset_index(drop=True)
        to3, ts3 = t_off[m_c], t_str[m_c]
        y3 = np.where(d_o3["session"] == "PV", 0, np.where(d_o3["app_type"] == "S", 1, 2))

        m_sm = (d_o3["session"] == "SM").to_numpy()
        d_o2, d_s2 = d_o3.iloc[m_sm].reset_index(drop=True), d_s3.iloc[m_sm].reset_index(drop=True)
        to2, ts2 = to3[m_sm], ts3[m_sm]
        y2 = (d_o2["app_type"] == "G").astype(int).to_numpy()

        for task_lbl, d_o, d_s, to_, ts_, y_t, n_cls in [
            ("3Class_PV_SV_Game", d_o3, d_s3, to3, ts3, y3, 3),
            ("Binary_SV_vs_Game", d_o2, d_s2, to2, ts2, y2, 2),
        ]:
            for cfg_lbl, d_u, t_u, mods, fmode in [
                ("Offline Full Mid-Concat", d_o, to_, ("eeg", "et", "auto"), "mid_concat"),
                ("Streaming Full Mid-Concat", d_s, ts_, ("eeg", "et_stream", "auto"), "mid_concat"),
                ("Streaming Full BBSTT-CrossAttn", d_s, ts_, ("eeg", "et_stream", "auto"), "bbstt_cross_attn"),
                ("Offline GeoFree Mid-Concat", d_o, to_, ("eeg", "et_nogeom", "auto"), "mid_concat"),
            ]:
                for smode in ("window_5fold", "subject_group5fold", "subject_loso"):
                    r = run_cv_comparison(d_u, t_u, y_t, mods, fmode, n_cls, smode, seed=42)
                    b2_rows.append({
                        "win_len": "20s", "cohort": cohort_name, "task": task_lbl,
                        "config": cfg_lbl, "split_mode": smode, **r,
                    })
                    print(f"  [B2 20s | {cohort_name[:9]} | {task_lbl[:6]} | {smode:18s}] {cfg_lbl:30s} | F1={r['win_f1']:.4f} AUC={r['win_auc']:.4f} MV={r['majvote_k']}")

    print("\n--- R009-B (B2): 1-Second Causal Non-ICA Windows (25,200 1-s segments, N=28 & N=21) ---")
    subs_28 = sorted(df_off_tri["subject"].unique())
    meta_1s, X_1s = extract_1s_nonica_dataset(subs_28, app_map)

    # Column index masks in X_1s (331 dims: 0..319 EEG 64x5, 320..328 ET/IMU, 329..330 GSR)
    # ET/IMU: 320=pup_m, 321=pup_d, 322=gx, 323=gx_sd, 324=gy, 325=gy_sd, 326=gz, 327=accel, 328=gyro
    full_1s_idx = np.arange(331)
    # GeoFree drops gx(322), gy(324), gz(326), accel(327)
    geofree_1s_idx = np.array([i for i in range(331) if i not in (322, 324, 326, 327)])
    # Cortical-Core drops EOG/EMG chs and Delta(0)/Gamma(4) from 0..319 + geom cols
    keep_eeg_1s = []
    for ci, ch in enumerate(ch_names):
        if ch in EOG_EMG_CHANNELS:
            continue
        for bi in (1, 2, 3):  # Theta, Alpha, Beta
            keep_eeg_1s.append(ci * 5 + bi)
    core_1s_idx = np.array(keep_eeg_1s + [320, 321, 323, 325, 328, 329, 330])

    for cohort_name, sub_list in [("BBSTT_N21 (14SV/7G)", BBSTT_N21_SUBJECTS), ("Full_N28 (15SV/13G)", subs_28)]:
        mc1 = meta_1s["subject"].isin(sub_list).to_numpy()
        m1_3 = meta_1s.iloc[mc1].reset_index(drop=True)
        X1_3 = X_1s[mc1]
        y1_3 = np.where(m1_3["session"] == "PV", 0, np.where(m1_3["app_type"] == "S", 1, 2))

        msm1 = (m1_3["session"] == "SM").to_numpy()
        m1_2 = m1_3.iloc[msm1].reset_index(drop=True)
        X1_2 = X1_3[msm1]
        y1_2 = (m1_2["app_type"] == "G").astype(int).to_numpy()

        for task_lbl, m_u, X_u, y_u, n_cls in [
            ("3Class_PV_SV_Game", m1_3, X1_3, y1_3, 3),
            ("Binary_SV_vs_Game", m1_2, X1_2, y1_2, 2),
        ]:
            for cfg_lbl, cidx in [
                ("1s Non-ICA Full (LogReg)", full_1s_idx),
                ("1s Non-ICA GeoFree (LogReg)", geofree_1s_idx),
                ("1s Cortical-Core GeoFree (LogReg)", core_1s_idx),
            ]:
                for smode in ("window_5fold", "subject_group5fold", "subject_loso"):
                    r = eval_1s_logreg(m_u, X_u, y_u, cidx, n_cls, smode)
                    b2_rows.append({
                        "win_len": "1s", "cohort": cohort_name, "task": task_lbl,
                        "config": cfg_lbl, "split_mode": smode, **r,
                    })
                    print(f"  [B2  1s | {cohort_name[:9]} | {task_lbl[:6]} | {smode:18s}] {cfg_lbl:34s} | F1={r['win_f1']:.4f} AUC={r['win_auc']:.4f} MV={r['majvote_k']}")

    pd.DataFrame(b2_rows).to_csv(OUT_DIR / "path1_b2_bbstt_reconciliation.csv", index=False)

    # =========================================================================
    # R010 (C1): Hyperparameter & Capacity Invariance Sweep
    # =========================================================================
    print("\n--- R010 (C1): Hyperparameter & Capacity Invariance Sweep (3-Class N=28, seed=42) ---")
    c1_rows = []
    hp_grid = [
        ("epochs=30, d=48, drop=0.3", 30, 48, 0.30),
        ("epochs=55, d=48, drop=0.3 (Default)", 55, 48, 0.30),
        ("epochs=100, d=48, drop=0.3", 100, 48, 0.30),
        ("epochs=55, d=24, drop=0.3", 55, 24, 0.30),
        ("epochs=55, d=96, drop=0.3", 55, 96, 0.30),
        ("epochs=55, d=48, drop=0.1", 55, 48, 0.10),
        ("epochs=55, d=48, drop=0.5", 55, 48, 0.50),
    ]
    for hp_lbl, ep, dm, dr in hp_grid:
        for cfg_lbl, d_u, t_u, mods, fmode in [
            ("Offline Full Mid-Concat", df_off_tri, t_off_tri, ("eeg", "et", "auto"), "mid_concat"),
            ("Offline Full Cross-Attn", df_off_tri, t_off_tri, ("eeg", "et", "auto"), "cross_attn"),
            ("Offline GeoFree Mid-Concat", df_off_tri, t_off_tri, ("eeg", "et_nogeom", "auto"), "mid_concat"),
            ("Streaming Full Mid-Concat", df_str_tri, t_str_tri, ("eeg", "et_stream", "auto"), "mid_concat"),
        ]:
            subjects = sorted(d_u["subject"].unique())
            probs = np.zeros((len(d_u), 3), dtype=np.float32)
            for sub in subjects:
                te_m = (d_u["subject"] == sub).to_numpy()
                tr_m = ~te_m
                probs[te_m] = train_fold_neural(
                    d_u.iloc[tr_m], t_u[tr_m], y_tri[tr_m],
                    d_u.iloc[te_m], t_u[te_m],
                    modalities=mods, fusion_mode=fmode, n_classes=3, seed=42,
                    epochs=ep, d_model=dm, dropout=dr,
                )
            f1 = float(f1_score(y_tri, probs.argmax(axis=1), average="macro"))
            auc = compute_auc(y_tri, probs, 3)
            c1_rows.append({"hp_setting": hp_lbl, "config": cfg_lbl, "oof_f1": round(f1, 4), "oof_auc": round(auc, 4)})
        print(f"  [C1] {hp_lbl:36s} | " + " | ".join(f"{r['config'].split()[0][:3]}-{r['config'].split()[-1][:4]}={r['oof_f1']:.3f}" for r in c1_rows[-4:]))
    pd.DataFrame(c1_rows).to_csv(OUT_DIR / "path1_c1_hyperparam_invariance.csv", index=False)

    # =========================================================================
    # R011 (C2 & C3): Strict N=20 Non-SEVERE Retrain & Confound-Matched Subsets
    # =========================================================================
    print("\n--- R011 (C2 & C3): Clean-Cohort Retrain & Confound-Matched SV-vs-Game Subsets ---")
    c23_rows = []
    # C2: Drop SEVERE QC from both train & test
    m_cln_b = (df_off["qc_tier"] != "SEVERE").to_numpy()
    m_cln_t = ((df_off["qc_tier"] != "SEVERE") & (df_off["app_type"].isin(["S", "G"]))).to_numpy()
    for tname, mask_c, n_cls in [("C2_Binary_NonSEVERE_N20", m_cln_b, 2), ("C2_3Class_NonSEVERE_N19", m_cln_t, 3)]:
        do_c, ds_c = df_off.iloc[mask_c].reset_index(drop=True), df_str.iloc[mask_c].reset_index(drop=True)
        to_c, ts_c = t_off[mask_c], t_str[mask_c]
        y_c = (do_c["session"] == "SM").astype(int).to_numpy() if n_cls == 2 else np.where(do_c["session"] == "PV", 0, np.where(do_c["app_type"] == "S", 1, 2))
        for cname, du, tu, mods in [
            ("Offline Full Mid-Concat", do_c, to_c, ("eeg", "et", "auto")),
            ("Offline GeoFree Mid-Concat", do_c, to_c, ("eeg", "et_nogeom", "auto")),
            ("Streaming Full Mid-Concat", ds_c, ts_c, ("eeg", "et_stream", "auto")),
            ("Streaming GeoFree Mid-Concat", ds_c, ts_c, ("eeg", "et_stream_nogeom", "auto")),
        ]:
            res = run_neural_loso(du, tu, y_c, mods, "mid_concat", n_cls)
            c23_rows.append({
                "experiment": tname, "config": cname, "n_subjects": du["subject"].nunique(), "n_win": len(du),
                "oof_f1": round(res["oof_f1"], 4), "oof_auc": round(res["oof_auc"], 4),
                "majvote_k": np.nan, "majvote_acc": np.nan, "majvote_binom_p": np.nan,
            })
            print(f"  [{tname}] {cname:28s} | F1={res['oof_f1']:.4f} AUC={res['oof_auc']:.4f}")

    # C3: Strictly Confound-Matched SV vs. Game subsets
    for sub_lbl, m_sub in [
        ("C3_Matched_HandR_Portrait (15SV/7G)", (df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"])) & (df_off["hand"] == "R") & (df_off["orientation"] == "P")),
        ("C3_Matched_AudioY (15SV/6G)", (df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"])) & (df_off["audio"] == "Y")),
    ]:
        ms = m_sub.to_numpy()
        do_s, ds_s = df_off.iloc[ms].reset_index(drop=True), df_str.iloc[ms].reset_index(drop=True)
        to_s, ts_s = t_off[ms], t_str[ms]
        y_s = (do_s["app_type"] == "G").astype(int).to_numpy()
        for cname, du, tu, mods in [
            ("Offline Full Mid-Concat", do_s, to_s, ("eeg", "et", "auto")),
            ("Offline GeoFree Mid-Concat", do_s, to_s, ("eeg", "et_nogeom", "auto")),
            ("Streaming Full Mid-Concat", ds_s, ts_s, ("eeg", "et_stream", "auto")),
        ]:
            res = run_neural_loso(du, tu, y_s, mods, "mid_concat", 2)
            mv = eval_participant_majvote_binary(du, y_s, res["ens_probs"])
            c23_rows.append({
                "experiment": sub_lbl, "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(du),
                "oof_f1": round(res["oof_f1"], 4), "oof_auc": round(res["oof_auc"], 4),
                "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4), "majvote_binom_p": round(mv["majvote_binom_p"], 4),
            })
            print(f"  [{sub_lbl}] {cname:28s} | WinAUC={res['oof_auc']:.4f} | MajVote={mv['majvote_k']}/{mv['n_subjects']} (p={mv['majvote_binom_p']:.4f})")
    pd.DataFrame(c23_rows).to_csv(OUT_DIR / "path1_c2_c3_clean_and_matched.csv", index=False)

    # =========================================================================
    # R012 (C4): Constructive Within-Subject PV-Baseline Calibration on SV vs Game
    # =========================================================================
    print("\n--- R012 (C4): Within-Subject 5-min PV Baseline Calibration Bound on SV vs. Game (N=28) ---")
    def pv_calibrate(df_in: pd.DataFrame, t_in: np.ndarray, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        df_c = df_in.copy()
        for c in cols:
            df_c[c] = df_c[c].astype(np.float64)
        t_c = t_in.copy().astype(np.float32)
        for sub in df_c["subject"].unique():
            m_sub = (df_c["subject"] == sub).to_numpy()
            m_pv = ((df_c["subject"] == sub) & (df_c["session"] == "PV")).to_numpy()
            pv_means = df_c.loc[m_pv, cols].mean(axis=0)
            df_c.loc[m_sub, cols] = df_c.loc[m_sub, cols] - pv_means
            t_c[m_sub] = t_c[m_sub] - np.nanmean(t_c[m_pv], axis=0, keepdims=True)
        return df_c, t_c

    all_off_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et"] + AUTO_COLS))
    all_str_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et_stream"] + AUTO_COLS))
    df_off_cal, t_off_cal = pv_calibrate(df_off, t_off, all_off_feat)
    df_str_cal, t_str_cal = pv_calibrate(df_str, t_str, all_str_feat)

    m_sm28 = ((df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"]))).to_numpy()
    y_sm28 = (df_off.iloc[m_sm28]["app_type"] == "G").astype(int).to_numpy()
    c4_rows = []
    for cname, du_raw, tu_raw, du_cal, tu_cal, mods in [
        ("Offline Full Mid-Concat", df_off.iloc[m_sm28].reset_index(drop=True), t_off[m_sm28],
         df_off_cal.iloc[m_sm28].reset_index(drop=True), t_off_cal[m_sm28], ("eeg", "et", "auto")),
        ("Offline GeoFree Mid-Concat", df_off.iloc[m_sm28].reset_index(drop=True), t_off[m_sm28],
         df_off_cal.iloc[m_sm28].reset_index(drop=True), t_off_cal[m_sm28], ("eeg", "et_nogeom", "auto")),
        ("Streaming Full Mid-Concat", df_str.iloc[m_sm28].reset_index(drop=True), t_str[m_sm28],
         df_str_cal.iloc[m_sm28].reset_index(drop=True), t_str_cal[m_sm28], ("eeg", "et_stream", "auto")),
        ("Streaming GeoFree Mid-Concat", df_str.iloc[m_sm28].reset_index(drop=True), t_str[m_sm28],
         df_str_cal.iloc[m_sm28].reset_index(drop=True), t_str_cal[m_sm28], ("eeg", "et_stream_nogeom", "auto")),
    ]:
        r_raw = run_neural_loso(du_raw, tu_raw, y_sm28, mods, "mid_concat", 2)
        r_cal = run_neural_loso(du_cal, tu_cal, y_sm28, mods, "mid_concat", 2)
        mv_raw = eval_participant_majvote_binary(du_raw, y_sm28, r_raw["ens_probs"])
        mv_cal = eval_participant_majvote_binary(du_cal, y_sm28, r_cal["ens_probs"])
        c4_rows.append({
            "config": cname,
            "raw_win_f1": round(r_raw["oof_f1"], 4), "raw_win_auc": round(r_raw["oof_auc"], 4),
            "raw_majvote_k": mv_raw["majvote_k"], "raw_binom_p": round(mv_raw["majvote_binom_p"], 4),
            "pvcal_win_f1": round(r_cal["oof_f1"], 4), "pvcal_win_auc": round(r_cal["oof_auc"], 4),
            "pvcal_majvote_k": mv_cal["majvote_k"], "pvcal_binom_p": round(mv_cal["majvote_binom_p"], 4),
        })
        print(f"  [C4 PV-Cal] {cname:28s} | Raw AUC={r_raw['oof_auc']:.3f} ({mv_raw['majvote_k']}/28) -> PV-Cal AUC={r_cal['oof_auc']:.3f} ({mv_cal['majvote_k']}/28, p={mv_cal['majvote_binom_p']:.4f})")
    pd.DataFrame(c4_rows).to_csv(OUT_DIR / "path1_c4_pv_calibration_bound.csv", index=False)

    print(f"\n=== ALL M3+M4 EXPERIMENTS (R009–R012) COMPLETED IN {(time.time() - t0)/60.0:.2f} MIN ===")


def run_only_c4():
    t0 = time.time()
    print(f"=== Running R012 (C4) Only | Device: {DEVICE} ===")
    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    df_str = prepare_dataframe(pd.read_csv(STEP3_OUT / "windows_20s_streaming.csv"))
    t_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=True)["eeg_64x5"].astype(np.float32)
    t_str = np.load(STEP3_OUT / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=True)["eeg_64x5"].astype(np.float32)

    def pv_calibrate(df_in: pd.DataFrame, t_in: np.ndarray, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        df_c = df_in.copy()
        for c in cols:
            df_c[c] = df_c[c].astype(np.float64)
        t_c = t_in.copy().astype(np.float32)
        for sub in df_c["subject"].unique():
            m_sub = (df_c["subject"] == sub).to_numpy()
            m_pv = ((df_c["subject"] == sub) & (df_c["session"] == "PV")).to_numpy()
            pv_means = df_c.loc[m_pv, cols].mean(axis=0)
            df_c.loc[m_sub, cols] = df_c.loc[m_sub, cols] - pv_means
            t_c[m_sub] = t_c[m_sub] - np.nanmean(t_c[m_pv], axis=0, keepdims=True)
        return df_c, t_c

    all_off_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et"] + AUTO_COLS))
    all_str_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et_stream"] + AUTO_COLS))
    df_off_cal, t_off_cal = pv_calibrate(df_off, t_off, all_off_feat)
    df_str_cal, t_str_cal = pv_calibrate(df_str, t_str, all_str_feat)

    m_sm28 = ((df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"]))).to_numpy()
    y_sm28 = (df_off.iloc[m_sm28]["app_type"] == "G").astype(int).to_numpy()
    c4_rows = []
    for cname, du_raw, tu_raw, du_cal, tu_cal, mods in [
        ("Offline Full Mid-Concat", df_off.iloc[m_sm28].reset_index(drop=True), t_off[m_sm28],
         df_off_cal.iloc[m_sm28].reset_index(drop=True), t_off_cal[m_sm28], ("eeg", "et", "auto")),
        ("Offline GeoFree Mid-Concat", df_off.iloc[m_sm28].reset_index(drop=True), t_off[m_sm28],
         df_off_cal.iloc[m_sm28].reset_index(drop=True), t_off_cal[m_sm28], ("eeg", "et_nogeom", "auto")),
        ("Streaming Full Mid-Concat", df_str.iloc[m_sm28].reset_index(drop=True), t_str[m_sm28],
         df_str_cal.iloc[m_sm28].reset_index(drop=True), t_str_cal[m_sm28], ("eeg", "et_stream", "auto")),
        ("Streaming GeoFree Mid-Concat", df_str.iloc[m_sm28].reset_index(drop=True), t_str[m_sm28],
         df_str_cal.iloc[m_sm28].reset_index(drop=True), t_str_cal[m_sm28], ("eeg", "et_stream_nogeom", "auto")),
    ]:
        r_raw = run_neural_loso(du_raw, tu_raw, y_sm28, mods, "mid_concat", 2)
        r_cal = run_neural_loso(du_cal, tu_cal, y_sm28, mods, "mid_concat", 2)
        mv_raw = eval_participant_majvote_binary(du_raw, y_sm28, r_raw["ens_probs"])
        mv_cal = eval_participant_majvote_binary(du_cal, y_sm28, r_cal["ens_probs"])
        c4_rows.append({
            "config": cname,
            "raw_win_f1": round(r_raw["oof_f1"], 4), "raw_win_auc": round(r_raw["oof_auc"], 4),
            "raw_majvote_k": mv_raw["majvote_k"], "raw_binom_p": round(mv_raw["majvote_binom_p"], 4),
            "pvcal_win_f1": round(r_cal["oof_f1"], 4), "pvcal_win_auc": round(r_cal["oof_auc"], 4),
            "pvcal_majvote_k": mv_cal["majvote_k"], "pvcal_binom_p": round(mv_cal["majvote_binom_p"], 4),
        })
        print(f"  [C4 PV-Cal] {cname:28s} | Raw AUC={r_raw['oof_auc']:.3f} ({mv_raw['majvote_k']}/28) -> PV-Cal AUC={r_cal['oof_auc']:.3f} ({mv_cal['majvote_k']}/28, p={mv_cal['majvote_binom_p']:.4f})")
    pd.DataFrame(c4_rows).to_csv(OUT_DIR / "path1_c4_pv_calibration_bound.csv", index=False)
    print(f"=== R012 (C4) COMPLETED IN {(time.time() - t0)/60.0:.2f} MIN ===")


if __name__ == "__main__":
    if "--only-c4" in sys.argv:
        run_only_c4()
    else:
        main()
