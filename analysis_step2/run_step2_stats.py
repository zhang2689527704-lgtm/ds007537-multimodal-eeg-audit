"""Step 2B: Statistical analysis of modality distributions, SM vs PV contrasts, cross-modal coupling,
app_type (Gaming vs Short-Video) differences, and SAS/MPPUS + sex/age stratification (N=30).

Statistical discipline:
  - Never pool repeated 20-s windows as independent participants.
  - SM vs PV: participant-level paired tests (Wilcoxon + paired t, Cohen's dz, rank-biserial r, BH-FDR)
    + sensitivity check excluding SEVERE QC subjects.
  - Cross-modal coupling:
      (1) Within-subject dynamic coupling across 20-s windows via Fisher-z aggregation across participants.
      (2) Between-subject participant-level correlations (N=30).
  - app_type (Game n=13 vs Short-Video n=15): Mann-Whitney U + Cliff's delta + Welch t + Hedges' g + BH-FDR,
    both on SM absolute level and SM-PV reactivity (baseline-adjusted), plus confound audit (hand/audio/orientation/sex).
  - SAS/MPPUS & sex/age stratification: Spearman rho + Pearson r + 95% bootstrap CI + BH-FDR (flagged exploratory at N=30).
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(r"f:\A multimodal dataset of EEG\analysis_step2\outputs")
AUDIT_OUT = Path(r"f:\A multimodal dataset of EEG\audit_repro\outputs")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m)
    res[order] = q
    out[valid] = res
    return out


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return 0.0
    d = (np.mean(x) - np.mean(y)) / sp
    j = 1.0 - 3.0 / (4.0 * (nx + ny - 2) - 1.0)
    return float(d * j)


def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            rhos.append(r)
    if len(rhos) < 100:
        return np.nan, np.nan
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


KEY_METRICS = [
    # EEG (from clean windows)
    ("EEG", "eeg_snr_Delta", "EEG Delta SNR (dB)"),
    ("EEG", "eeg_snr_Theta", "EEG Theta SNR (dB)"),
    ("EEG", "eeg_snr_Alpha", "EEG Alpha SNR (dB)"),
    ("EEG", "eeg_snr_Beta", "EEG Beta SNR (dB)"),
    ("EEG", "eeg_snr_Gamma", "EEG Gamma SNR (dB)"),
    ("EEG", "eeg_global_alpha_minus_theta_snr", "EEG Alpha - Theta SNR (dB)"),
    ("EEG", "eeg_frontal_mid_logp_Theta", "EEG Frontal-Midline Theta (dB)"),
    ("EEG", "eeg_occipital_logp_Alpha", "EEG Occipital Alpha (dB)"),
    ("EEG", "eeg_central_logp_Beta", "EEG Central Beta (dB)"),
    ("EEG", "eeg_occipital_logp_Gamma", "EEG Occipital Gamma (dB)"),
    ("EEG", "eeg_theta_alpha_diff_db", "EEG FM-Theta minus Occ-Alpha (dB)"),
    ("EEG", "eeg_engagement_beta_at", "EEG Engagement Beta/(Alpha+Theta)"),
    ("EEG", "eeg_faa_f4_f3", "EEG Frontal Alpha Asymmetry (F4-F3)"),
    # Eye-Tracking & IMU
    ("ET", "et_pupil_mean_mm", "Pupil Diameter Mean (mm)"),
    ("ET", "et_pupil_sd_mm", "Pupil Diameter SD (mm)"),
    ("ET", "et_pupil_diff_mm", "Pupil Bilateral Diff (mm)"),
    ("ET", "et_gaze_x_mean", "Horizontal Gaze X (norm)"),
    ("ET", "et_gaze_y_mean", "Vertical Gaze Y (norm)"),
    ("ET", "et_gaze_dispersion", "Gaze Dispersion (norm)"),
    ("ET", "et_gaze_stability", "Gaze Stability [0-1]"),
    ("ET", "et_gaze_vel_med", "Gaze Velocity Median (norm/s)"),
    ("ET", "et_gaze3d_z_med_mm", "3D Gaze Depth Z Median (mm)"),
    ("ET", "et_ivt_fixation_pct", "Tobii I-VT Fixation (%)"),
    ("ET", "et_ivt_saccade_pct", "Tobii I-VT Saccade (%)"),
    ("IMU", "imu_accel_clean_mean", "IMU Accel Clean Mean (m/s^2)"),
    ("IMU", "imu_gyro_mean", "IMU Gyroscope Mean (deg/s)"),
    # PPG & GSR
    ("PPG", "ppg_hr_bpm", "PPG Heart Rate (bpm)"),
    ("PPG", "ppg_rmssd_ms", "PPG RMSSD (ms)"),
    ("PPG", "ppg_sdnn_ms", "PPG SDNN (ms)"),
    ("GSR", "gsr_scl_mean_uS", "GSR Tonic SCL (uS)"),
    ("GSR", "gsr_phasic_mean_uS", "GSR Phasic Mean (uS)"),
    ("GSR", "gsr_scr_rate_per_min", "GSR SCR Rate (/min)"),
    ("GSR", "gsr_scr_amp_uS", "GSR SCR Amplitude (uS)"),
    # Behavior
    ("BEH", "beh_n_gestures", "Touch Gestures / 20s Window"),
]

CROSSMODAL_VARS = [
    ("EEG", "eeg_frontal_mid_logp_Theta", "FM-Theta"),
    ("EEG", "eeg_occipital_logp_Alpha", "Occ-Alpha"),
    ("EEG", "eeg_theta_alpha_diff_db", "Theta-Alpha"),
    ("EEG", "eeg_engagement_beta_at", "EEG-Engage"),
    ("ET", "et_pupil_mean_mm", "Pupil"),
    ("ET", "et_gaze_stability", "Gaze-Stab"),
    ("ET", "et_gaze3d_z_med_mm", "Gaze-Depth"),
    ("ET", "et_ivt_fixation_pct", "Fixation%"),
    ("GSR", "gsr_scl_mean_uS", "GSR-SCL"),
    ("GSR", "gsr_scr_rate_per_min", "SCR-Rate"),
    ("PPG", "ppg_hr_bpm", "HR"),
    ("PPG", "ppg_rmssd_ms", "RMSSD"),
    ("IMU", "imu_gyro_mean", "Gyro"),
    ("BEH", "beh_n_gestures", "Gestures"),
]


def aggregate_subject_session(win_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 20-s windows to participant x session means (using clean EEG windows for EEG cols)."""
    eeg_cols = [c for c in win_df.columns if c.startswith("eeg_") and c not in ("eeg_fast_bads", "eeg_fast_eog", "eeg_clean_flag")]
    other_cols = [c for _, c, _ in KEY_METRICS if c not in eeg_cols] + ["et_valid_pct", "beh_n_tap", "beh_n_swipe", "beh_n_drag"]
    other_cols = list(dict.fromkeys(other_cols))

    rows = []
    meta_cols = ["age", "sex", "app_type", "hand", "audio", "orientation", "sas_total", "mppus_total", "qc_tier"]
    for (sub, sess), g in win_df.groupby(["subject", "session"], sort=True):
        rec = {"subject": sub, "session": sess, "n_windows": len(g), "n_eeg_clean": int(g["eeg_clean_flag"].sum())}
        for mc in meta_cols:
            rec[mc] = g[mc].iloc[0]
        g_eeg = g[g["eeg_clean_flag"] == 1]
        if len(g_eeg) == 0:
            g_eeg = g
        for c in eeg_cols:
            rec[c] = float(g_eeg[c].mean())
        for c in other_cols:
            rec[c] = float(g[c].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def run_sm_vs_pv_paired(subj_sess: pd.DataFrame) -> pd.DataFrame:
    sm = subj_sess[subj_sess["session"] == "SM"].set_index("subject")
    pv = subj_sess[subj_sess["session"] == "PV"].set_index("subject")
    common = sm.index.intersection(pv.index)

    rows = []
    for mod, col, label in KEY_METRICS:
        if col == "beh_n_gestures":
            continue
        a = sm.loc[common, col].to_numpy(dtype=float)
        b = pv.loc[common, col].to_numpy(dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        a_v, b_v = a[mask], b[mask]
        diff = a_v - b_v
        n = len(diff)
        t_stat, p_t = stats.ttest_rel(a_v, b_v) if n >= 3 else (np.nan, np.nan)
        dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)) if n >= 3 else np.nan
        try:
            w_stat, p_w = stats.wilcoxon(a_v, b_v, zero_method="wilcox")
            # Matched-pairs rank-biserial correlation
            nz = diff[diff != 0]
            ranks = stats.rankdata(np.abs(nz))
            r_rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()) if len(nz) else 0.0
        except ValueError:
            w_stat, p_w, r_rb = np.nan, np.nan, np.nan

        # Sensitivity check: exclude SEVERE subjects
        sens_mask = mask & (sm.loc[common, "qc_tier"].to_numpy() != "SEVERE")
        a_s, b_s = a[sens_mask], b[sens_mask]
        diff_s = a_s - b_s
        dz_s = float(np.mean(diff_s) / (np.std(diff_s, ddof=1) + 1e-12)) if len(diff_s) >= 3 else np.nan
        try:
            _, p_w_s = stats.wilcoxon(a_s, b_s)
        except ValueError:
            p_w_s = np.nan

        rows.append({
            "modality": mod,
            "metric": col,
            "label": label,
            "n_pairs": n,
            "sm_mean": round(float(np.mean(a_v)), 4),
            "sm_sd": round(float(np.std(a_v, ddof=1)), 4),
            "pv_mean": round(float(np.mean(b_v)), 4),
            "pv_sd": round(float(np.std(b_v, ddof=1)), 4),
            "diff_sm_minus_pv": round(float(np.mean(diff)), 4),
            "diff_sd": round(float(np.std(diff, ddof=1)), 4),
            "pct_sm_gt_pv": round(float(np.mean(diff > 0) * 100.0), 1),
            "t_stat": round(float(t_stat), 3),
            "p_ttest": float(p_t),
            "cohens_dz": round(dz, 3),
            "wilcoxon_p": float(p_w),
            "rank_biserial_r": round(r_rb, 3),
            "sens_n_nonsevere": int(len(diff_s)),
            "sens_dz": round(dz_s, 3),
            "sens_wilcoxon_p": float(p_w_s),
        })

    out = pd.DataFrame(rows)
    out["fdr_q_wilcoxon"] = bh_fdr(out["wilcoxon_p"].to_numpy())
    out["fdr_q_ttest"] = bh_fdr(out["p_ttest"].to_numpy())
    out["sens_fdr_q"] = bh_fdr(out["sens_wilcoxon_p"].to_numpy())
    return out


def run_within_subject_crossmodal(win_df: pd.DataFrame, session_filter: str | None) -> pd.DataFrame:
    """Strictly INTER-MODALITY within-subject Spearman coupling across 20-s windows (Fisher-z across N=30).

    Same-modality pairs and derived-composite identities are excluded from the test family & BH-FDR.
    """
    df = win_df if session_filter is None else win_df[win_df["session"] == session_filter]
    vars_use = CROSSMODAL_VARS if session_filter == "SM" else [v for v in CROSSMODAL_VARS if v[1] != "beh_n_gestures"]

    rows = []
    for (m1, c1, l1), (m2, c2, l2) in combinations(vars_use, 2):
        if m1 == m2:
            continue  # Exclude intra-modality & algebraic-identity pairs!
        rhos = []
        zs = []
        for sub, g in df.groupby("subject"):
            g_use = g.copy()
            if c1.startswith("eeg_") or c2.startswith("eeg_"):
                g_clean = g_use[g_use["eeg_clean_flag"] == 1]
                if len(g_clean) >= 10:
                    g_use = g_clean
            x = g_use[c1].to_numpy(dtype=float)
            y = g_use[c2].to_numpy(dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() >= 10 and np.std(x[m]) > 1e-12 and np.std(y[m]) > 1e-12:
                r, _ = stats.spearmanr(x[m], y[m])
                if np.isfinite(r):
                    rhos.append(float(r))
                    zs.append(float(np.arctanh(np.clip(r, -0.999, 0.999))))

        zs_arr = np.asarray(zs, dtype=float)
        n_sub = len(zs_arr)
        if n_sub >= 5:
            z_mean = float(np.mean(zs_arr))
            z_se = float(np.std(zs_arr, ddof=1) / np.sqrt(n_sub))
            t_val, p_t = stats.ttest_1samp(zs_arr, 0.0)
            try:
                _, p_w = stats.wilcoxon(zs_arr)
            except ValueError:
                p_w = np.nan
            r_mean = float(np.tanh(z_mean))
            ci_lo = float(np.tanh(z_mean - stats.t.ppf(0.975, n_sub - 1) * z_se))
            ci_hi = float(np.tanh(z_mean + stats.t.ppf(0.975, n_sub - 1) * z_se))
            pct_pos = float(np.mean(np.asarray(rhos) > 0) * 100.0)
        else:
            r_mean = ci_lo = ci_hi = t_val = p_t = p_w = pct_pos = np.nan

        rows.append({
            "mod1": m1, "var1": c1, "label1": l1,
            "mod2": m2, "var2": c2, "label2": l2,
            "n_subjects": n_sub,
            "mean_rho_fisher": round(r_mean, 4) if np.isfinite(r_mean) else np.nan,
            "ci95_lo": round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
            "ci95_hi": round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
            "pct_subj_positive": round(pct_pos, 1) if np.isfinite(pct_pos) else np.nan,
            "t_stat": round(float(t_val), 3) if np.isfinite(t_val) else np.nan,
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w),
        })

    out = pd.DataFrame(rows)
    out["fdr_q_ttest"] = bh_fdr(out["p_ttest"].to_numpy())
    out["fdr_q_wilcoxon"] = bh_fdr(out["p_wilcoxon"].to_numpy())
    return out.sort_values("p_ttest")


def run_temporal_drift_and_boundary(win_df: pd.DataFrame) -> pd.DataFrame:
    """Audit fixed SM->PV order confounding: within-session temporal trend (window_idx) + Late-SM (last 5 min) vs PV boundary test."""
    rows = []
    drift_metrics = [
        ("EEG", "eeg_global_alpha_minus_theta_snr", "EEG Alpha - Theta SNR (dB)"),
        ("EEG", "eeg_frontal_mid_logp_Theta", "EEG Frontal-Midline Theta (dB)"),
        ("EEG", "eeg_occipital_logp_Alpha", "EEG Occipital Alpha (dB)"),
        ("EEG", "eeg_occipital_logp_Gamma", "EEG Occipital Gamma (dB)"),
        ("ET", "et_pupil_mean_mm", "Pupil Diameter Mean (mm)"),
        ("ET", "et_gaze_y_mean", "Vertical Gaze Y (norm)"),
        ("ET", "et_gaze3d_z_med_mm", "3D Gaze Depth Z Median (mm)"),
        ("ET", "et_gaze_stability", "Gaze Stability [0-1]"),
        ("IMU", "imu_gyro_mean", "IMU Gyroscope Mean (deg/s)"),
        ("PPG", "ppg_hr_bpm", "PPG Heart Rate (bpm)"),
        ("PPG", "ppg_rmssd_ms", "PPG RMSSD (ms)"),
        ("GSR", "gsr_scl_mean_uS", "GSR Tonic SCL (uS)"),
        ("GSR", "gsr_scr_rate_per_min", "GSR SCR Rate (/min)"),
    ]
    for mod, col, label in drift_metrics:
        sm_zs, pv_zs = [], []
        late_sm_means, pv_means = [], []
        for sub, g in win_df.groupby("subject"):
            for sess, zlist in [("SM", sm_zs), ("PV", pv_zs)]:
                gs = g[g["session"] == sess]
                if col.startswith("eeg_"):
                    gc = gs[gs["eeg_clean_flag"] == 1]
                    if len(gc) >= 8:
                        gs = gc
                t = gs["window_idx"].to_numpy(dtype=float)
                v = gs[col].to_numpy(dtype=float)
                m = np.isfinite(t) & np.isfinite(v)
                if m.sum() >= 8 and np.std(v[m]) > 1e-12:
                    r, _ = stats.spearmanr(t[m], v[m])
                    if np.isfinite(r):
                        zlist.append(float(np.arctanh(np.clip(r, -0.999, 0.999))))

            # Late SM (windows 15..29 = last 5 min) vs PV (windows 0..14 = 5 min)
            g_lsm = g[(g["session"] == "SM") & (g["window_idx"] >= 15)]
            g_pv = g[g["session"] == "PV"]
            if col.startswith("eeg_"):
                if (g_lsm["eeg_clean_flag"] == 1).sum() >= 3:
                    g_lsm = g_lsm[g_lsm["eeg_clean_flag"] == 1]
                if (g_pv["eeg_clean_flag"] == 1).sum() >= 3:
                    g_pv = g_pv[g_pv["eeg_clean_flag"] == 1]
            v1, v2 = float(g_lsm[col].mean()), float(g_pv[col].mean())
            if np.isfinite(v1) and np.isfinite(v2):
                late_sm_means.append(v1)
                pv_means.append(v2)

        def z_summary(zs):
            arr = np.asarray(zs, dtype=float)
            _, pt = stats.ttest_1samp(arr, 0.0)
            return float(np.tanh(arr.mean())), float(pt)

        sm_rho, sm_p = z_summary(sm_zs)
        pv_rho, pv_p = z_summary(pv_zs)
        a, b = np.asarray(late_sm_means), np.asarray(pv_means)
        diff = a - b
        dz_late = float(diff.mean() / (diff.std(ddof=1) + 1e-12))
        _, p_late = stats.wilcoxon(a, b)
        rows.append({
            "modality": mod, "metric": col, "label": label,
            "sm_drift_rho": round(sm_rho, 3), "sm_drift_p": float(sm_p),
            "pv_drift_rho": round(pv_rho, 3), "pv_drift_p": float(pv_p),
            "late_sm_mean": round(float(a.mean()), 4), "pv_mean": round(float(b.mean()), 4),
            "late_sm_vs_pv_dz": round(dz_late, 3), "late_sm_vs_pv_p": float(p_late),
        })
    out = pd.DataFrame(rows)
    out["sm_drift_fdr_q"] = bh_fdr(out["sm_drift_p"].to_numpy())
    out["pv_drift_fdr_q"] = bh_fdr(out["pv_drift_p"].to_numpy())
    out["late_sm_vs_pv_fdr_q"] = bh_fdr(out["late_sm_vs_pv_p"].to_numpy())
    return out


def run_between_subject_crossmodal(sm_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m1, c1, l1), (m2, c2, l2) in combinations(CROSSMODAL_VARS, 2):
        if m1 == m2:
            continue
        x = sm_df[c1].to_numpy(dtype=float)
        y = sm_df[c2].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() >= 10:
            rho, p_s = stats.spearmanr(x[m], y[m])
            r_p, p_p = stats.pearsonr(x[m], y[m])
        else:
            rho = p_s = r_p = p_p = np.nan
        rows.append({
            "mod1": m1, "var1": c1, "label1": l1,
            "mod2": m2, "var2": c2, "label2": l2,
            "n": int(m.sum()),
            "spearman_rho": round(float(rho), 4),
            "p_spearman": float(p_s),
            "pearson_r": round(float(r_p), 4),
            "p_pearson": float(p_p),
        })
    out = pd.DataFrame(rows)
    out["fdr_q_spearman"] = bh_fdr(out["p_spearman"].to_numpy())
    return out.sort_values("p_spearman")


def run_apptype_comparison(subj_sess: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sm = subj_sess[subj_sess["session"] == "SM"].set_index("subject")
    pv = subj_sess[subj_sess["session"] == "PV"].set_index("subject")

    # Confound audit: hand, orientation, audio, sex across Game (G) vs Short-Video (S)
    gs_meta = sm[sm["app_type"].isin(["G", "S"])]
    confounds = {}
    for col in ["sex", "hand", "audio", "orientation"]:
        ct = pd.crosstab(gs_meta["app_type"], gs_meta[col])
        if ct.shape == (2, 2):
            _, p_f = stats.fisher_exact(ct.to_numpy())
        else:
            _, p_f, _, _ = stats.chi2_contingency(ct.to_numpy())
        confounds[col] = {"crosstab": ct.to_dict(), "p_exact": round(float(p_f), 5)}
    confounds["age"] = {
        "G_mean_sd": [round(float(gs_meta.loc[gs_meta.app_type == "G", "age"].mean()), 2),
                      round(float(gs_meta.loc[gs_meta.app_type == "G", "age"].std(ddof=1)), 2)],
        "S_mean_sd": [round(float(gs_meta.loc[gs_meta.app_type == "S", "age"].mean()), 2),
                      round(float(gs_meta.loc[gs_meta.app_type == "S", "age"].std(ddof=1)), 2)],
        "p_mwu": round(float(stats.mannwhitneyu(
            gs_meta.loc[gs_meta.app_type == "G", "age"],
            gs_meta.loc[gs_meta.app_type == "S", "age"],
        ).pvalue), 4),
    }

    rows = []
    extra_cols = [("QUEST", "sas_total", "SAS Total Score"), ("QUEST", "mppus_total", "MPPUS Total Score")]
    for mode in ["SM_level", "Delta_SM_minus_PV"]:
        metric_list = (KEY_METRICS + extra_cols) if mode == "SM_level" else [m for m in KEY_METRICS if m[1] != "beh_n_gestures"]
        for mod, col, label in metric_list:
            if mode == "SM_level":
                vals = sm[col]
            else:
                vals = sm[col] - pv[col]

            g_vals = vals[sm["app_type"] == "G"].dropna().to_numpy(dtype=float)
            s_vals = vals[sm["app_type"] == "S"].dropna().to_numpy(dtype=float)
            r_vals = vals[sm["app_type"] == "R"].dropna().to_numpy(dtype=float)

            _, p_mwu = stats.mannwhitneyu(g_vals, s_vals, alternative="two-sided")
            t_w, p_t = stats.ttest_ind(g_vals, s_vals, equal_var=False)
            cd = cliffs_delta(g_vals, s_vals)
            hg = hedges_g(g_vals, s_vals)

            # Sensitivity excluding SEVERE
            nonsev = sm["qc_tier"] != "SEVERE"
            g_ns = vals[(sm["app_type"] == "G") & nonsev].dropna().to_numpy(dtype=float)
            s_ns = vals[(sm["app_type"] == "S") & nonsev].dropna().to_numpy(dtype=float)
            _, p_ns = stats.mannwhitneyu(g_ns, s_ns, alternative="two-sided") if len(g_ns) >= 3 and len(s_ns) >= 3 else (np.nan, np.nan)
            cd_ns = cliffs_delta(g_ns, s_ns) if len(g_ns) >= 3 and len(s_ns) >= 3 else np.nan

            rows.append({
                "analysis_mode": mode,
                "modality": mod,
                "metric": col,
                "label": label,
                "G_n": len(g_vals),
                "G_mean": round(float(g_vals.mean()), 4),
                "G_sd": round(float(g_vals.std(ddof=1)), 4),
                "S_n": len(s_vals),
                "S_mean": round(float(s_vals.mean()), 4),
                "S_sd": round(float(s_vals.std(ddof=1)), 4),
                "R_n": len(r_vals),
                "R_mean": round(float(r_vals.mean()), 4) if len(r_vals) else np.nan,
                "diff_G_minus_S": round(float(g_vals.mean() - s_vals.mean()), 4),
                "cliffs_delta": round(cd, 3),
                "hedges_g": round(hg, 3),
                "p_mwu": float(p_mwu),
                "p_welch_t": float(p_t),
                "sens_G_n": len(g_ns),
                "sens_S_n": len(s_ns),
                "sens_cliffs_delta": round(cd_ns, 3) if np.isfinite(cd_ns) else np.nan,
                "sens_p_mwu": float(p_ns),
            })

    out = pd.DataFrame(rows)
    for mode in ["SM_level", "Delta_SM_minus_PV"]:
        idx = out["analysis_mode"] == mode
        out.loc[idx, "fdr_q_mwu"] = bh_fdr(out.loc[idx, "p_mwu"].to_numpy())
        out.loc[idx, "fdr_q_welch"] = bh_fdr(out.loc[idx, "p_welch_t"].to_numpy())
    return out, confounds


def run_questionnaire_and_demographics(subj_sess: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sm = subj_sess[subj_sess["session"] == "SM"].set_index("subject")
    pv = subj_sess[subj_sess["session"] == "PV"].set_index("subject")

    # 1) SAS & MPPUS correlations with SM features & Delta(SM-PV)
    q_rows = []
    for q_col in ["sas_total", "mppus_total"]:
        yv = sm[q_col].to_numpy(dtype=float)
        for mode in ["SM_level", "Delta_SM_minus_PV"]:
            mlist = KEY_METRICS if mode == "SM_level" else [m for m in KEY_METRICS if m[1] != "beh_n_gestures"]
            for mod, col, label in mlist:
                xv = (sm[col] if mode == "SM_level" else (sm[col] - pv[col])).to_numpy(dtype=float)
                m = np.isfinite(xv) & np.isfinite(yv)
                rho, p_s = stats.spearmanr(xv[m], yv[m])
                r_p, p_p = stats.pearsonr(xv[m], yv[m])
                ci_lo, ci_hi = bootstrap_spearman_ci(xv[m], yv[m], n_boot=1000, seed=42)
                q_rows.append({
                    "questionnaire": q_col,
                    "analysis_mode": mode,
                    "modality": mod,
                    "metric": col,
                    "label": label,
                    "n": int(m.sum()),
                    "spearman_rho": round(float(rho), 4),
                    "rho_ci95_lo": round(ci_lo, 3),
                    "rho_ci95_hi": round(ci_hi, 3),
                    "p_spearman": float(p_s),
                    "pearson_r": round(float(r_p), 4),
                    "p_pearson": float(p_p),
                })
    q_df = pd.DataFrame(q_rows)
    for (q_col, mode), idx in q_df.groupby(["questionnaire", "analysis_mode"]).groups.items():
        q_df.loc[idx, "fdr_q_spearman"] = bh_fdr(q_df.loc[idx, "p_spearman"].to_numpy())

    # 2) Sex stratification (M n=20 vs F n=10) on questionnaires + SM features
    sex_rows = []
    extra = [("QUEST", "sas_total", "SAS Total Score"), ("QUEST", "mppus_total", "MPPUS Total Score")]
    for mod, col, label in extra + KEY_METRICS:
        mv = sm.loc[sm["sex"] == "M", col].dropna().to_numpy(dtype=float)
        fv = sm.loc[sm["sex"] == "F", col].dropna().to_numpy(dtype=float)
        _, p_mwu = stats.mannwhitneyu(mv, fv, alternative="two-sided")
        sex_rows.append({
            "modality": mod, "metric": col, "label": label,
            "M_n": len(mv), "M_mean": round(float(mv.mean()), 4), "M_sd": round(float(mv.std(ddof=1)), 4),
            "F_n": len(fv), "F_mean": round(float(fv.mean()), 4), "F_sd": round(float(fv.std(ddof=1)), 4),
            "cliffs_delta_M_vs_F": round(cliffs_delta(mv, fv), 3),
            "p_mwu": float(p_mwu),
        })
    sex_df = pd.DataFrame(sex_rows)
    sex_df["fdr_q_mwu"] = bh_fdr(sex_df["p_mwu"].to_numpy())

    # 3) Age stratification (continuous Spearman + median split <=25 vs >25)
    age_med = float(sm["age"].median())
    age_rows = []
    age_arr = sm["age"].to_numpy(dtype=float)
    for mod, col, label in extra + KEY_METRICS:
        xv = sm[col].to_numpy(dtype=float)
        m = np.isfinite(xv) & np.isfinite(age_arr)
        rho, p_s = stats.spearmanr(age_arr[m], xv[m])
        yng = sm.loc[sm["age"] <= age_med, col].dropna().to_numpy(dtype=float)
        old = sm.loc[sm["age"] > age_med, col].dropna().to_numpy(dtype=float)
        _, p_split = stats.mannwhitneyu(old, yng, alternative="two-sided")
        age_rows.append({
            "modality": mod, "metric": col, "label": label,
            "age_median": age_med,
            "spearman_rho_age": round(float(rho), 4),
            "p_spearman_age": float(p_s),
            "young_n": len(yng), "young_mean": round(float(yng.mean()), 4),
            "older_n": len(old), "older_mean": round(float(old.mean()), 4),
            "cliffs_delta_old_vs_yng": round(cliffs_delta(old, yng), 3),
            "p_mwu_split": float(p_split),
        })
    age_df = pd.DataFrame(age_rows)
    age_df["fdr_q_spearman"] = bh_fdr(age_df["p_spearman_age"].to_numpy())
    return q_df, sex_df, age_df


def main():
    print("=== Step 2B: Statistical Analysis of Multimodal 20-s Dataset (N=30) ===")
    win_df = pd.read_csv(OUT_DIR / "windows_20s_multimodal.csv")
    subj_sess = aggregate_subject_session(win_df)
    subj_sess.to_csv(OUT_DIR / "subject_session_summary.csv", index=False)

    # Part A: SM vs PV
    paired_df = run_sm_vs_pv_paired(subj_sess)
    paired_df.to_csv(OUT_DIR / "step2_sm_vs_pv_paired.csv", index=False)
    sig_p = paired_df[paired_df["fdr_q_wilcoxon"] < 0.05]
    print(f"\n[A] SM vs PV Paired (N=30): {len(sig_p)}/{len(paired_df)} metrics FDR q < 0.05:")
    print(sig_p[["modality", "label", "sm_mean", "pv_mean", "cohens_dz", "rank_biserial_r", "fdr_q_wilcoxon", "sens_fdr_q"]].to_string(index=False))

    # Part A2: Temporal drift & Late-SM vs PV boundary sensitivity (fixed SM->PV order audit)
    drift_df = run_temporal_drift_and_boundary(win_df)
    drift_df.to_csv(OUT_DIR / "step2_temporal_drift_and_boundary.csv", index=False)
    print("\n[A2] Fixed SM->PV Order Temporal Drift & Late-SM (last 5m) vs PV Boundary Check:")
    print(drift_df[["label", "sm_drift_rho", "sm_drift_fdr_q", "pv_drift_rho", "pv_drift_fdr_q", "late_sm_vs_pv_dz", "late_sm_vs_pv_fdr_q"]].to_string(index=False))

    # Part B: Strictly Inter-Modality Cross-Modal Coupling
    cm_sm = run_within_subject_crossmodal(win_df, "SM")
    cm_all = run_within_subject_crossmodal(win_df, None)
    cm_bet = run_between_subject_crossmodal(subj_sess[subj_sess["session"] == "SM"])
    cm_sm.to_csv(OUT_DIR / "step2_crossmodal_within_sm.csv", index=False)
    cm_all.to_csv(OUT_DIR / "step2_crossmodal_within_all.csv", index=False)
    cm_bet.to_csv(OUT_DIR / "step2_crossmodal_between_sm.csv", index=False)
    print(f"\n[B1] Inter-Modal within-subject 20-s coupling in SM (FDR q < 0.05): {(cm_sm['fdr_q_ttest'] < 0.05).sum()}/{len(cm_sm)} pairs")
    print(cm_sm.head(10)[["mod1", "label1", "mod2", "label2", "mean_rho_fisher", "ci95_lo", "ci95_hi", "pct_subj_positive", "fdr_q_ttest"]].to_string(index=False))
    print(f"\n[B2] Inter-Modal within-subject 20-s coupling in SM+PV (FDR q < 0.05): {(cm_all['fdr_q_ttest'] < 0.05).sum()}/{len(cm_all)} pairs")
    print(cm_all.head(8)[["mod1", "label1", "mod2", "label2", "mean_rho_fisher", "pct_subj_positive", "fdr_q_ttest"]].to_string(index=False))

    # Part C: app_type Game vs Short-Video
    app_df, confounds = run_apptype_comparison(subj_sess)
    app_df.to_csv(OUT_DIR / "step2_apptype_game_vs_sv.csv", index=False)
    with open(OUT_DIR / "step2_apptype_confounds.json", "w", encoding="utf-8") as f:
        json.dump(confounds, f, indent=2)
    print("\n[C] app_type Game (n=13) vs Short-Video (n=15) — top differences (p < 0.05):")
    app_top = app_df[app_df["p_mwu"] < 0.05].sort_values(["analysis_mode", "p_mwu"])
    print(app_top[["analysis_mode", "label", "G_mean", "S_mean", "cliffs_delta", "p_mwu", "fdr_q_mwu", "sens_p_mwu"]].to_string(index=False))
    print("  Confound exact p-values (G vs S):", {k: v.get("p_exact", v.get("p_mwu")) for k, v in confounds.items()})

    # Part D: Questionnaires & Sex/Age
    q_df, sex_df, age_df = run_questionnaire_and_demographics(subj_sess)
    q_df.to_csv(OUT_DIR / "step2_questionnaire_correlations.csv", index=False)
    sex_df.to_csv(OUT_DIR / "step2_sex_stratification.csv", index=False)
    age_df.to_csv(OUT_DIR / "step2_age_stratification.csv", index=False)
    print("\n[D1] SAS/MPPUS top associations (uncorrected p < 0.05; exploratory N=30):")
    q_top = q_df[q_df["p_spearman"] < 0.05].sort_values("p_spearman")
    print(q_top[["questionnaire", "analysis_mode", "label", "spearman_rho", "rho_ci95_lo", "rho_ci95_hi", "p_spearman", "fdr_q_spearman"]].head(15).to_string(index=False))
    print("\n[D2] Sex stratification (M=20 vs F=10, p < 0.05):")
    print(sex_df[sex_df["p_mwu"] < 0.05][["label", "M_mean", "F_mean", "cliffs_delta_M_vs_F", "p_mwu", "fdr_q_mwu"]].to_string(index=False))
    print("\n[D3] Age stratification (p < 0.05):")
    print(age_df[age_df["p_spearman_age"] < 0.05][["label", "spearman_rho_age", "p_spearman_age", "fdr_q_spearman"]].to_string(index=False))


if __name__ == "__main__":
    main()
