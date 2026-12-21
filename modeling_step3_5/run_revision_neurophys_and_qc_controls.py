"""Major Revision Step 3: Neurophysiology, Artifact Decoupling, Modal-QC, & Detrended Coupling Controls.

Directly resolves:
  - R1-M1: Biophysical dissociation of offline posterior-rim neck EMG (Occipital Gamma) vs central cortex
           and contralateral sensorimotor Rolandic Mu-ERD (C3/CP3 vs C4/CP4, hand=R vs hand=B, gesture corr),
           plus truly non-motor non-EMG Core37_NoMotor (37 cortical channels x 3 bands Theta/Alpha/Beta).
  - R1-M3: PPG beat-to-beat IBI-QC verification on ultra-short 20-s RMSSD & RMSSD-gesture coupling.
  - R1-M5: Modal-specific strict EEG-clean QC cohort (removing worst bad-ch/50Hz/low-ICA-rank EEG subjects
           while retaining clean-EEG IMU-only subjects) + 50 Hz residual audit + Table 2 rank-biserial r_rb.
  - R2-M7: Time-on-task detrended & first-differenced within-SM cross-modal coupling across all 77 pairs.
"""
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS = ROOT / "ds007537"
AUDIT_OUT = ROOT / "audit_repro" / "outputs"
STEP2_OUT = ROOT / "analysis_step2" / "outputs"
STEP3_OUT = ROOT / "modeling_step3_5" / "outputs"
REV_DIR = STEP3_OUT / "revision_v2"
REV_DIR.mkdir(parents=True, exist_ok=True)

EOG_EMG_CHANNELS = {
    "Fp1", "Fp2", "AF7", "AF8", "AF3", "AF4", "AFz",
    "F7", "F8", "FT9", "FT10", "T7", "T8", "TP9", "TP10", "FT7", "FT8", "TP7", "TP8",
}
SENSORIMOTOR_MU_CHANNELS = {"C3", "C4", "CP3", "CP4", "C1", "C2", "CP1", "CP2"}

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


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    v = np.isfinite(p)
    if v.sum() > 0:
        out[v] = multipletests(p[v], method="fdr_bh")[1]
    return out


def paired_summary(a: np.ndarray, b: np.ndarray) -> dict:
    m = np.isfinite(a) & np.isfinite(b)
    av, bv = a[m], b[m]
    d = av - bv
    n = len(d)
    t_s, p_t = stats.ttest_rel(av, bv) if n >= 3 else (np.nan, np.nan)
    dz = float(d.mean() / (d.std(ddof=1) + 1e-12)) if n >= 3 else np.nan
    try:
        _, p_w = stats.wilcoxon(av, bv)
        nz = d[d != 0]
        rk = stats.rankdata(np.abs(nz))
        r_rb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()) if len(nz) else 0.0
    except ValueError:
        p_w, r_rb = np.nan, np.nan
    return {
        "n": int(n),
        "mean_a": round(float(av.mean()), 4),
        "mean_b": round(float(bv.mean()), 4),
        "diff": round(float(d.mean()), 4),
        "sd_diff": round(float(d.std(ddof=1)), 4),
        "dz": round(dz, 3),
        "r_rb": round(r_rb, 3),
        "t_stat": round(float(t_s), 3),
        "p_t": float(p_t),
        "p_w": float(p_w),
    }


def main():
    print("=== Major Revision Step 3: Neurophysiology, EMG/Mu-ERD, Modal-QC & Detrended Coupling ===")
    df_off = pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv")
    df_str = pd.read_csv(STEP3_OUT / "windows_20s_streaming.csv")
    npz_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=True)
    t_off = npz_off["eeg_64x5"].astype(np.float64)  # (1350, 64, 5): Delta, Theta, Alpha, Beta, Gamma
    ch_names = [str(c) for c in npz_off["ch_names"]]
    ch_idx = {c: i for i, c in enumerate(ch_names)}

    part_df = pd.read_csv(BIDS / "participants.tsv", sep="\t").set_index("participant_id")
    qc_reg = pd.read_csv(AUDIT_OUT / "anomaly_registry.csv").set_index("subject")
    eeg_qc = pd.read_csv(AUDIT_OUT / "step3_eeg_qc_repro.csv").set_index("subject")
    for col in ("hand", "orientation", "audio"):
        df_off[col] = df_off["subject"].map(part_df[col])

    # ------------------------------------------------------------------
    # 1. R1-M1: Neck-EMG & Sensorimotor Mu-ERD Biophysical Audit + Core37_NoMotor
    # ------------------------------------------------------------------
    print("\n--- 1. R1-M1: Biophysical Dissociation (Neck EMG & Sensorimotor Mu-ERD) ---")
    core45_idx = [i for i, c in enumerate(ch_names) if c not in EOG_EMG_CHANNELS]
    core37_idx = [i for i, c in enumerate(ch_names) if (c not in EOG_EMG_CHANNELS) and (c not in SENSORIMOTOR_MU_CHANNELS)]
    core45_chs = [ch_names[i] for i in core45_idx]
    core37_chs = [ch_names[i] for i in core37_idx]
    assert len(core45_idx) == 45 and len(core37_idx) == 37, (len(core45_idx), len(core37_idx))

    # Build window-level Core37_NoMotor tabular features (offline)
    c37_db = t_off[:, core37_idx, 1:4]  # Theta, Alpha, Beta
    c37_pow = np.power(10.0, c37_db / 10.0)
    c37_rel = c37_pow / (c37_pow.sum(axis=2, keepdims=True) + 1e-30)
    reg_fr = [k for k, c in enumerate(core37_chs) if c.startswith(("F", "FC"))]
    reg_pa = [k for k, c in enumerate(core37_chs) if c.startswith(("P", "CP"))]
    reg_oc = [k for k, c in enumerate(core37_chs) if c.startswith(("PO", "O"))]
    c37_feats = {}
    for bi, bn in enumerate(["Theta", "Alpha", "Beta"]):
        c37_feats[f"core37_logp_mean_{bn}"] = c37_db[:, :, bi].mean(axis=1)
        c37_feats[f"core37_logp_sd_{bn}"] = c37_db[:, :, bi].std(axis=1)
        c37_feats[f"core37_relp_{bn}"] = c37_rel[:, :, bi].mean(axis=1)
        c37_feats[f"core37_frontal_{bn}"] = c37_db[:, reg_fr, bi].mean(axis=1)
        c37_feats[f"core37_parietal_{bn}"] = c37_db[:, reg_pa, bi].mean(axis=1)
        c37_feats[f"core37_occipital_{bn}"] = c37_db[:, reg_oc, bi].mean(axis=1)
    c37_feats["core37_alpha_minus_theta_db"] = c37_feats["core37_logp_mean_Alpha"] - c37_feats["core37_logp_mean_Theta"]
    c37_feats["core37_beta_over_ta"] = c37_feats["core37_relp_Beta"] / np.maximum(c37_feats["core37_relp_Theta"] + c37_feats["core37_relp_Alpha"], 1e-6)
    df_c37 = pd.concat([df_off[["subject", "session", "window_idx"]], pd.DataFrame(c37_feats)], axis=1)
    df_c37.to_csv(REV_DIR / "windows_20s_offline_core37_nomotor.csv", index=False)

    # Participant-level clean-EEG SM vs PV regional & electrode tests
    subs = sorted(df_off["subject"].unique())
    subj_elec = {}
    for sub in subs:
        for sess in ("SM", "PV"):
            m = (df_off["subject"] == sub) & (df_off["session"] == sess) & (df_off["eeg_clean_flag"] == 1)
            if m.sum() == 0:
                m = (df_off["subject"] == sub) & (df_off["session"] == sess)
            subj_elec[(sub, sess)] = t_off[m.to_numpy()].mean(axis=0)  # (64, 5)

    def get_pair_ch(chs_list, band_i):
        idxs = [ch_idx[c] for c in chs_list]
        sm_v = np.array([subj_elec[(s, "SM")][idxs, band_i].mean() for s in subs])
        pv_v = np.array([subj_elec[(s, "PV")][idxs, band_i].mean() for s in subs])
        return sm_v, pv_v

    # Gamma (band_i=4): posterior rim vs central vs frontal vs Gamma-Beta slope
    rim_sm, rim_pv = get_pair_ch(["O1", "Oz", "O2", "PO7", "PO8"], 4)
    cen_sm, cen_pv = get_pair_ch(["C3", "Cz", "C4"], 4)
    fr_sm, fr_pv = get_pair_ch(["F3", "Fz", "F4"], 4)
    rim_b_sm, rim_b_pv = get_pair_ch(["O1", "Oz", "O2", "PO7", "PO8"], 3)

    # Alpha (band_i=2): C3 vs C4, CP3 vs CP4, Oz, Core45, Core37_NoMotor
    c3_sm, c3_pv = get_pair_ch(["C3"], 2)
    c4_sm, c4_pv = get_pair_ch(["C4"], 2)
    cp3_sm, cp3_pv = get_pair_ch(["CP3"], 2)
    cp4_sm, cp4_pv = get_pair_ch(["CP4"], 2)
    oz_sm, oz_pv = get_pair_ch(["Oz"], 2)
    c45_a_sm, c45_a_pv = get_pair_ch(core45_chs, 2)
    c37_a_sm, c37_a_pv = get_pair_ch(core37_chs, 2)
    c37_t_sm, c37_t_pv = get_pair_ch(core37_chs, 1)

    hands = np.array([part_df.loc[s, "hand"] for s in subs])
    m_R = hands == "R"
    m_B = hands == "B"
    gest_rate = np.array([df_off.loc[(df_off["subject"] == s) & (df_off["session"] == "SM"), "beh_n_gestures"].mean() * 3.0 for s in subs])
    rho_c3_gest, p_c3_gest = stats.spearmanr(c3_sm - c3_pv, gest_rate)
    rho_c37_gest, p_c37_gest = stats.spearmanr(c37_a_sm - c37_a_pv, gest_rate)

    r1_m1_audit = {
        "core45_channels": core45_chs,
        "excluded_19_peripheral_channels": sorted(EOG_EMG_CHANNELS),
        "excluded_8_sensorimotor_channels": sorted(SENSORIMOTOR_MU_CHANNELS),
        "core37_nomotor_channels": core37_chs,
        "gamma_posterior_rim_SM_vs_PV": paired_summary(rim_sm, rim_pv),
        "gamma_central_C3CzC4_SM_vs_PV": paired_summary(cen_sm, cen_pv),
        "gamma_frontal_F3FzF4_SM_vs_PV": paired_summary(fr_sm, fr_pv),
        "gamma_minus_beta_rim_SM_vs_PV": paired_summary(rim_sm - rim_b_sm, rim_pv - rim_b_pv),
        "alpha_Oz_SM_vs_PV": paired_summary(oz_sm, oz_pv),
        "alpha_C3_SM_vs_PV_all30": paired_summary(c3_sm, c3_pv),
        "alpha_C4_SM_vs_PV_all30": paired_summary(c4_sm, c4_pv),
        "alpha_lateralization_C3_minus_C4_drop_all30": paired_summary(c3_sm - c3_pv, c4_sm - c4_pv),
        "alpha_C3_drop_handR_n24": round(float((c3_sm[m_R] - c3_pv[m_R]).mean()), 3),
        "alpha_C4_drop_handR_n24": round(float((c4_sm[m_R] - c4_pv[m_R]).mean()), 3),
        "alpha_C3_drop_handB_n6": round(float((c3_sm[m_B] - c3_pv[m_B]).mean()), 3),
        "alpha_C4_drop_handB_n6": round(float((c4_sm[m_B] - c4_pv[m_B]).mean()), 3),
        "alpha_C3_drop_vs_gesture_rate": {"rho": round(float(rho_c3_gest), 4), "p": float(p_c3_gest)},
        "alpha_Core45_SM_vs_PV": paired_summary(c45_a_sm, c45_a_pv),
        "alpha_Core37_NoMotor_SM_vs_PV": paired_summary(c37_a_sm, c37_a_pv),
        "theta_Core37_NoMotor_SM_vs_PV": paired_summary(c37_t_sm, c37_t_pv),
        "alpha_minus_theta_Core37_NoMotor_SM_vs_PV": paired_summary(c37_a_sm - c37_t_sm, c37_a_pv - c37_t_pv),
        "alpha_Core37_drop_vs_gesture_rate": {"rho": round(float(rho_c37_gest), 4), "p": float(p_c37_gest)},
    }
    print("  Gamma rim (+dB):", r1_m1_audit["gamma_posterior_rim_SM_vs_PV"]["diff"],
          "| central:", r1_m1_audit["gamma_central_C3CzC4_SM_vs_PV"]["diff"],
          "| frontal:", r1_m1_audit["gamma_frontal_F3FzF4_SM_vs_PV"]["diff"])
    print("  Alpha C3 vs C4 lateralization p:", f"{r1_m1_audit['alpha_lateralization_C3_minus_C4_drop_all30']['p_t']:.2e}",
          "| C3 vs gestures rho:", r1_m1_audit["alpha_C3_drop_vs_gesture_rate"])
    print("  Core37_NoMotor Alpha-Theta SM vs PV:", r1_m1_audit["alpha_minus_theta_Core37_NoMotor_SM_vs_PV"])

    # ------------------------------------------------------------------
    # 2. R1-M5: Modal-Specific Strict EEG-Clean Cohort & 50 Hz Residual Audit
    # ------------------------------------------------------------------
    print("\n--- 2. R1-M5: Modal-Specific Strict EEG-Clean Cohort ---")
    # Identify subjects with severe EEG pathology (bad_ch >= 15 OR ica_rank < 55 OR reject_pct >= 20% OR line50 > 100)
    eeg_qc_cols = list(eeg_qc.columns)
    eeg_bad_subs = []
    for s in subs:
        r_a = qc_reg.loc[s]
        r_e = eeg_qc.loc[s]
        bad_ch = int(r_e["n_bad_channels"])
        l50_max = float(r_e["pre_notch_50hz_ratio"])
        ica_rk = float(r_e["n_ica_total"])
        w_sub = df_off[df_off["subject"] == s]
        clean_pct = float(w_sub["eeg_clean_flag"].mean() * 100.0)
        reasons = []
        if bad_ch >= 15:
            reasons.append(f"bad_ch={bad_ch}")
        if ica_rk < 55:
            reasons.append(f"ica_rank={ica_rk:.0f}")
        if clean_pct < 80.0:
            reasons.append(f"clean_win={clean_pct:.1f}%")
        if l50_max > 100.0:
            reasons.append(f"pre50Hz={l50_max:.1f}")
        if reasons:
            eeg_bad_subs.append({"subject": s, "app_type": part_df.loc[s, "app_type"], "old_qc_tier": r_a["qc_tier"], "reasons": "; ".join(reasons)})

    eeg_bad_set = {x["subject"] for x in eeg_bad_subs}
    eeg_clean_subs = [s for s in subs if s not in eeg_bad_set]
    imu_only_severe = [s for s in subs if (qc_reg.loc[s, "qc_tier"] == "SEVERE") and (s not in eeg_bad_set)]
    print(f"  Strict EEG-Clean Cohort: N={len(eeg_clean_subs)}/30 (excluded {len(eeg_bad_subs)}: {[x['subject'] for x in eeg_bad_subs]})")
    print(f"  Old SEVERE subjects retained in EEG-Clean (IMU/ET-only flags): {imu_only_severe}")

    # Re-evaluate Table 2 key EEG metrics on Strict EEG-Clean Cohort + save full r_rb table
    ss = pd.read_csv(STEP2_OUT / "subject_session_summary.csv")
    sm_ss = ss[ss["session"] == "SM"].set_index("subject")
    pv_ss = ss[ss["session"] == "PV"].set_index("subject")
    modal_qc_rows = []
    for metric in [
        "eeg_global_alpha_minus_theta_snr", "eeg_frontal_mid_logp_Theta", "eeg_occipital_logp_Alpha",
        "eeg_occipital_logp_Gamma", "eeg_theta_alpha_diff_db", "et_pupil_mean_mm", "gsr_scr_rate_per_min", "ppg_hr_bpm",
    ]:
        res_all = paired_summary(sm_ss.loc[subs, metric].to_numpy(float), pv_ss.loc[subs, metric].to_numpy(float))
        res_ec = paired_summary(sm_ss.loc[eeg_clean_subs, metric].to_numpy(float), pv_ss.loc[eeg_clean_subs, metric].to_numpy(float))
        modal_qc_rows.append({
            "metric": metric,
            "all30_dz": res_all["dz"], "all30_r_rb": res_all["r_rb"], "all30_p_w": res_all["p_w"],
            "eeg_clean_n": res_ec["n"], "eeg_clean_dz": res_ec["dz"], "eeg_clean_r_rb": res_ec["r_rb"], "eeg_clean_p_w": res_ec["p_w"],
        })
    df_mqc = pd.DataFrame(modal_qc_rows)
    df_mqc["eeg_clean_fdr_q"] = bh_fdr(df_mqc["eeg_clean_p_w"].to_numpy())
    df_mqc.to_csv(REV_DIR / "modal_eeg_clean_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # 3. R2-M7 + R1-M3: Detrended & First-Differenced Within-SM Cross-Modal Coupling + PPG IBI-QC Check
    # ------------------------------------------------------------------
    print("\n--- 3. R2-M7 & R1-M3: Detrended / First-Differenced Cross-Modal Coupling & PPG IBI-QC ---")
    sm_win = df_off[df_off["session"] == "SM"].copy()
    # Attach repaired PPG IBI-QC columns from df_str for sensitivity check
    sm_str = df_str[df_str["session"] == "SM"][["subject", "window_idx", "ppg_sqi", "ppg_rmssd_ms", "ppg_hr_bpm"]].rename(
        columns={"ppg_rmssd_ms": "ppg_rmssd_qc_ms", "ppg_hr_bpm": "ppg_hr_qc_bpm"}
    )
    sm_win = sm_win.merge(sm_str, on=["subject", "window_idx"], how="left")

    def eval_within_sm_coupling(mode: str, df_use: pd.DataFrame, rmssd_col: str = "ppg_rmssd_ms") -> pd.DataFrame:
        vars_cur = [(m, rmssd_col if c == "ppg_rmssd_ms" else c, l) for m, c, l in CROSSMODAL_VARS]
        rows_c = []
        for (m1, c1, l1), (m2, c2, l2) in combinations(vars_cur, 2):
            if m1 == m2:
                continue
            zs, rhos = [], []
            for sub, g in df_use.groupby("subject"):
                g = g.sort_values("window_idx")
                if c1.startswith("eeg_") or c2.startswith("eeg_"):
                    gc = g[g["eeg_clean_flag"] == 1]
                    if len(gc) >= 10:
                        g = gc
                if "ppg_rmssd_qc" in (c1, c2):
                    g = g[g["ppg_sqi"] >= 0.70]
                x = g[c1].to_numpy(dtype=float)
                y = g[c2].to_numpy(dtype=float)
                t = g["window_idx"].to_numpy(dtype=float)
                m = np.isfinite(x) & np.isfinite(y)
                if m.sum() < 10:
                    continue
                xm, ym, tm = x[m], y[m], t[m]
                if mode == "raw":
                    rx, ry = xm, ym
                elif mode == "detrended":
                    # Partial Spearman controlling for linear time-on-task rank
                    rkx = stats.rankdata(xm)
                    rky = stats.rankdata(ym)
                    rkt = stats.rankdata(tm)
                    # Regress out rkt
                    bx = np.polyfit(rkt, rkx, 1)
                    by = np.polyfit(rkt, rky, 1)
                    rx = rkx - np.polyval(bx, rkt)
                    ry = rky - np.polyval(by, rkt)
                elif mode == "first_diff":
                    # Strictly adjacent window differences (dt == 1)
                    adj = np.diff(tm) == 1
                    if adj.sum() < 8:
                        continue
                    rx = np.diff(xm)[adj]
                    ry = np.diff(ym)[adj]
                else:
                    raise ValueError(mode)
                if np.std(rx) > 1e-12 and np.std(ry) > 1e-12:
                    r_val, _ = stats.pearsonr(rx, ry) if mode == "detrended" else stats.spearmanr(rx, ry)
                    if np.isfinite(r_val):
                        rhos.append(float(r_val))
                        zs.append(float(np.arctanh(np.clip(r_val, -0.999, 0.999))))
            za = np.asarray(zs, dtype=float)
            if len(za) >= 5:
                zm = float(za.mean())
                t_v, p_t = stats.ttest_1samp(za, 0.0)
                try:
                    _, p_w = stats.wilcoxon(za)
                except ValueError:
                    p_w = np.nan
                r_m = float(np.tanh(zm))
            else:
                r_m = t_v = p_t = p_w = np.nan
            rows_c.append({
                "mode": mode, "var1": c1, "label1": l1, "var2": c2, "label2": l2,
                "n_sub": len(za), "mean_rho": round(r_m, 4) if np.isfinite(r_m) else np.nan,
                "p_t": float(p_t), "p_w": float(p_w),
            })
        out = pd.DataFrame(rows_c)
        out["fdr_q_t"] = bh_fdr(out["p_t"].to_numpy())
        out["fdr_q_w"] = bh_fdr(out["p_w"].to_numpy())
        return out

    cm_raw = eval_within_sm_coupling("raw", sm_win)
    cm_det = eval_within_sm_coupling("detrended", sm_win)
    cm_dif = eval_within_sm_coupling("first_diff", sm_win)
    cm_ppg_qc = eval_within_sm_coupling("detrended", sm_win, rmssd_col="ppg_rmssd_qc_ms")

    cm_merged = cm_raw[["label1", "label2", "mean_rho", "fdr_q_t"]].rename(
        columns={"mean_rho": "rho_raw", "fdr_q_t": "q_raw"}
    ).merge(
        cm_det[["label1", "label2", "mean_rho", "fdr_q_t"]].rename(columns={"mean_rho": "rho_detrend", "fdr_q_t": "q_detrend"}),
        on=["label1", "label2"],
    ).merge(
        cm_dif[["label1", "label2", "mean_rho", "fdr_q_t"]].rename(columns={"mean_rho": "rho_diff1", "fdr_q_t": "q_diff1"}),
        on=["label1", "label2"],
    )
    cm_merged.to_csv(REV_DIR / "within_sm_crossmodal_detrended_audit.csv", index=False)

    rmssd_gest_raw = cm_raw[(cm_raw["label1"] == "RMSSD") & (cm_raw["label2"] == "Gestures")].iloc[0].to_dict()
    rmssd_gest_det = cm_det[(cm_det["label1"] == "RMSSD") & (cm_det["label2"] == "Gestures")].iloc[0].to_dict()
    rmssd_gest_qc = cm_ppg_qc[(cm_ppg_qc["label1"] == "RMSSD") & (cm_ppg_qc["label2"] == "Gestures")].iloc[0].to_dict()

    # Check mppus.json full items for reverse-coding flags
    with open(BIDS / "phenotype" / "mppus.json", "r", encoding="utf-8") as f:
        mppus_meta = json.load(f)
    mppus_has_reverse_flag = any("reverse" in str(v).lower() for v in mppus_meta.values())

    summary = {
        "r1_m1_emg_mu_erd": r1_m1_audit,
        "r1_m5_modal_eeg_clean": {
            "n_eeg_clean": len(eeg_clean_subs),
            "eeg_clean_subjects": eeg_clean_subs,
            "excluded_eeg_subjects": eeg_bad_subs,
            "old_severe_retained_in_eeg_clean": imu_only_severe,
        },
        "r2_m7_detrended_coupling": {
            "n_pairs_tested": int(len(cm_raw)),
            "n_sig_raw_q005": int((cm_raw["fdr_q_t"] < 0.05).sum()),
            "n_sig_detrended_q005": int((cm_det["fdr_q_t"] < 0.05).sum()),
            "n_sig_first_diff_q005": int((cm_dif["fdr_q_t"] < 0.05).sum()),
            "top_detrended": cm_merged.sort_values("q_detrend").head(10).to_dict(orient="records"),
            "rmssd_gestures_raw": rmssd_gest_raw,
            "rmssd_gestures_detrended": rmssd_gest_det,
            "rmssd_gestures_ppg_ibi_qc_detrended": rmssd_gest_qc,
        },
        "r3_m5_mppus_json_audit": {
            "n_keys": len(mppus_meta),
            "has_reverse_coding_flag": mppus_has_reverse_flag,
        },
    }
    with open(REV_DIR / "revision_step3_neurophys_qc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"  Within-SM coupling sig (q<0.05): Raw={summary['r2_m7_detrended_coupling']['n_sig_raw_q005']}/77"
          f" | Detrended={summary['r2_m7_detrended_coupling']['n_sig_detrended_q005']}/77"
          f" | First-Diff={summary['r2_m7_detrended_coupling']['n_sig_first_diff_q005']}/77")
    print(f"  RMSSD x Gestures: raw rho={rmssd_gest_raw['mean_rho']} (q={rmssd_gest_raw['fdr_q_t']:.4f})"
          f" | detrend rho={rmssd_gest_det['mean_rho']} (q={rmssd_gest_det['fdr_q_t']:.4f})"
          f" | PPG-IBI-QC detrend rho={rmssd_gest_qc['mean_rho']} (q={rmssd_gest_qc['fdr_q_t']:.4f})")
    print(f"  Saved {REV_DIR / 'revision_step3_neurophys_qc_summary.json'}")


if __name__ == "__main__":
    main()
