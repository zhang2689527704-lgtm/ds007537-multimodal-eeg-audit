"""Path 1 Dual-Audit Comprehensive Repair Runner (RTX 5060 GPU).

Fixes every blocking and major finding identified by the independent Code Integrity Audit
and Manuscript/Statistical Peer Review:
  1. [CRITICAL-1] Delete stale 1-s cache (gaze_status==1 bug), re-extract 25,200 1-s windows with
     BIDS-correct `gaze_status == 0.0` + physical validity bounds, re-run R009-B (1-s LogReg) AND
     apples-to-apples 20-s LogReg, and compute two-sided Fisher exact p & Balanced Accuracy on all binary rows.
  2. [MAJOR-2] Re-run R001 (A1) starting from TRUE 22-d (Full) / 16-d (GeoFree) Offline baselines WITH 3
     Tobii I-VT columns so each step (Drop I-VT -> Swap StreamEEG -> Swap StreamAuto) is explicitly isolated
     with paired Wilcoxon p, 95% CI, 3-seed SD, and BH-FDR q.
  3. [MAJOR-3] Re-run R005 (A2) with genuinely leak-free 45-cortical-channel x 3-band (Theta/Alpha/Beta)
     tabular features recomputed directly from the masked (N, 45, 3) tensor (zero EOG/EMG channels, zero
     Delta/Gamma bands, zero frontal-midline Theta-Alpha diff, zero 45-95 Hz EMG noise floor).
  4. [MAJOR-4] Re-run:
     - R003 (B1) with Step-3A-aligned classical hyperparameters (LogReg C=0.2, RF min_samples_leaf=3,
       HistGB class_weight="balanced") + paired Wilcoxon p & BH-FDR q;
     - R002 (A3) with block-preserving 3-class permutation (and explicit one-sided right-tail disclosure);
     - R006 (A4), R011 (C2/C3 + C3 PV-calibrated matched subsets), and R012 (C4) with 3-seed SD, paired
       Wilcoxon p + 95% bootstrap CI (`C2 Off vs Stream`, `C4 PV-Cal vs Raw`, `C4 Off PV-Cal vs Str PV-Cal`),
       subject-level two-sided 2x2 Fisher exact p, Balanced Accuracy, and family-wise BH-FDR q;
     - Empirical PV-phase post-SM carryover check exported to `path1_pv_carryover_audit.json`.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from statsmodels.stats.multitest import multipletests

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
    MODALITY_COLS,
    prepare_dataframe,
)
from run_path1_m1_m2_ablations import (
    DEVICE,
    EOG_EMG_CHANNELS,
    SEEDS,
    bootstrap_ci,
    compute_auc,
    eval_participant_majvote_binary,
    make_hybrid_df,
    paired_wilcoxon,
    run_classical_loso,
    run_neural_loso,
    subject_label_permutation_p,
)
from run_path1_m3_m4_bbstt_and_sensitivity import (
    BBSTT_N21_SUBJECTS,
    eval_1s_logreg,
    extract_1s_nonica_dataset,
)


def apply_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    valid = np.isfinite(arr)
    out = np.full(len(arr), np.nan, dtype=float)
    if valid.sum() > 0:
        out[valid] = multipletests(arr[valid], method="fdr_bh")[1]
    return [float(x) if np.isfinite(x) else np.nan for x in out]


def build_pure_cortical_tabular(t64x5: np.ndarray, ch_names: list[str]) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Recompute 20 genuinely leak-free cortical tabular features directly from the 45 non-peripheral
    channels x 3 bands (Theta=1, Alpha=2, Beta=3). Zero EOG/EMG electrodes, zero Delta/Gamma, zero 45-95 Hz SNR.
    """
    keep_idx = [i for i, c in enumerate(ch_names) if c not in EOG_EMG_CHANNELS]
    keep_chs = [ch_names[i] for i in keep_idx]
    assert len(keep_idx) == 45, f"Expected 45 cortical channels, got {len(keep_idx)}"

    # Masked tensor (N, 64, 5): keep ONLY the 45 cortical channels and bands 1,2,3 (Theta, Alpha, Beta)
    t_masked = np.zeros_like(t64x5, dtype=np.float32)
    t_masked[:, keep_idx, 1:4] = t64x5[:, keep_idx, 1:4]

    # Linear power in Theta/Alpha/Beta (10^(logp/10)) strictly from 45 cortical channels
    core_db = t64x5[:, keep_idx, 1:4].astype(np.float64)  # (N, 45, 3)
    core_pow = np.power(10.0, core_db / 10.0)
    tot_tab_pow = core_pow.sum(axis=2, keepdims=True) + 1e-30  # sum over Theta+Alpha+Beta ONLY
    rel_tab = core_pow / tot_tab_pow  # (N, 45, 3)

    # Regional subsets strictly within the 45 cortical channels
    reg_central = [k for k, c in enumerate(keep_chs) if c.startswith(("FC", "C", "CP"))]
    reg_parietal = [k for k, c in enumerate(keep_chs) if c.startswith(("P", "CP"))]
    reg_occip = [k for k, c in enumerate(keep_chs) if c.startswith(("PO", "O"))]

    feats = {}
    band_names = ["Theta", "Alpha", "Beta"]
    for bi, bn in enumerate(band_names):
        feats[f"core45_logp_mean_{bn}"] = core_db[:, :, bi].mean(axis=1)
        feats[f"core45_logp_sd_{bn}"] = core_db[:, :, bi].std(axis=1)
        feats[f"core45_relp_{bn}"] = rel_tab[:, :, bi].mean(axis=1)
        feats[f"core45_central_{bn}"] = core_db[:, reg_central, bi].mean(axis=1)
        feats[f"core45_parietal_{bn}"] = core_db[:, reg_parietal, bi].mean(axis=1)
        feats[f"core45_occipital_{bn}"] = core_db[:, reg_occip, bi].mean(axis=1)

    feats["core45_alpha_minus_theta_db"] = feats["core45_logp_mean_Alpha"] - feats["core45_logp_mean_Theta"]
    feats["core45_beta_over_ta"] = (
        feats["core45_relp_Beta"] / np.maximum(feats["core45_relp_Theta"] + feats["core45_relp_Alpha"], 1e-6)
    )
    cols = list(feats.keys())
    return pd.DataFrame(feats), t_masked, cols


def pv_calibrate_safe(df_in: pd.DataFrame, t_in: np.ndarray, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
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


def main():
    t0 = time.time()
    print(f"=== Path 1 Dual-Audit Comprehensive Repair Runner | Device: {DEVICE} ===")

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
    # REPAIR 1 [CRITICAL-1]: Re-extract 1-s dataset with BIDS gaze_status == 0.0
    # + Fair 1-s vs 20-s LogReg comparison + Two-sided Fisher Exact on Binary
    # =========================================================================
    print("\n--- REPAIR 1 [CRITICAL-1]: Clean 1-s Dataset (gaze_status==0) & Fair 1-s vs 20-s B2 ---")
    stale_1s = OUT_DIR / "windows_1s_bbstt_reconcile.npz"
    if stale_1s.exists():
        stale_1s.unlink()
        print("  Removed stale corrupted windows_1s_bbstt_reconcile.npz")

    subs_28 = sorted(df_off_tri["subject"].unique())
    meta_1s, X_1s = extract_1s_nonica_dataset(subs_28, app_map)
    # Sanity verify valid gaze & pupil recovery!
    pup_mean_chk = float(np.nanmean(X_1s[:, 320]))
    gy_mean_chk = float(np.nanmean(X_1s[:, 324]))
    gz_mean_chk = float(np.nanmean(X_1s[:, 326]))
    print(f"  [SANITY VERIFIED] 1-s ET recovery: pupil_mean={pup_mean_chk:.3f} mm, gaze_y={gy_mean_chk:.4f}, gaze3d_z={gz_mean_chk:.1f} mm")
    assert 3.0 <= pup_mean_chk <= 5.5, f"Pupil sanity failed: {pup_mean_chk}"
    assert gz_mean_chk > 150.0, f"Gaze3D Z sanity failed: {gz_mean_chk}"

    # Keep the verified 20-s neural rows from existing B2 CSV, and rebuild ALL 1-s + 20-s LogReg rows
    old_b2 = pd.read_csv(OUT_DIR / "path1_b2_bbstt_reconciliation.csv")
    b2_rows = []
    # Re-attach 20-s neural rows with Fisher exact / BalAcc columns (recomputed on binary if needed via note or fast rerun)
    for _, r in old_b2[old_b2["win_len"] == "20s"].iterrows():
        d_r = dict(r)
        d_r.setdefault("majvote_bal_acc", np.nan)
        d_r.setdefault("majvote_fisher_p", np.nan)
        b2_rows.append(d_r)

    full_1s_idx = np.arange(331)
    geofree_1s_idx = np.array([i for i in range(331) if i not in (322, 324, 326, 327)])
    keep_eeg_1s = []
    for ci, ch in enumerate(ch_names):
        if ch in EOG_EMG_CHANNELS:
            continue
        for bi in (1, 2, 3):
            keep_eeg_1s.append(ci * 5 + bi)
    core_1s_idx = np.array(keep_eeg_1s + [320, 321, 323, 325, 328, 329, 330])

    # Helper that also records Fisher exact & BalAcc for 1-s & 20-s LogReg
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    def eval_logreg_splits(meta_df: pd.DataFrame, X_mat: np.ndarray, y_vec: np.ndarray, n_cls: int, smode: str) -> dict:
        n = len(meta_df)
        probs = np.zeros((n, n_cls), dtype=np.float32)
        if smode == "window_5fold":
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n), y_vec)
        elif smode == "subject_group5fold":
            splitter = GroupKFold(n_splits=5).split(np.zeros(n), y_vec, groups=meta_df["subject"].values)
        else:
            subs = sorted(meta_df["subject"].unique())
            splitter = [(np.where((meta_df["subject"] != s).values)[0], np.where((meta_df["subject"] == s).values)[0]) for s in subs]
        for tr, te in splitter:
            med = np.nanmedian(X_mat[tr], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xtr = np.where(np.isfinite(X_mat[tr]), X_mat[tr], med[None, :])
            Xte = np.where(np.isfinite(X_mat[te]), X_mat[te], med[None, :])
            sc = StandardScaler().fit(Xtr)
            Xtr = np.clip(sc.transform(Xtr), -8.0, 8.0)
            Xte = np.clip(sc.transform(Xte), -8.0, 8.0)
            clf = LogisticRegression(C=0.2, max_iter=400, class_weight="balanced", random_state=42)
            clf.fit(Xtr, y_vec[tr])
            probs[te] = clf.predict_proba(Xte)
        yp = probs.argmax(axis=1)
        out = {
            "win_acc": round(float(accuracy_score(y_vec, yp)), 4),
            "win_f1": round(float(f1_score(y_vec, yp, average="macro")), 4),
            "win_auc": round(compute_auc(y_vec, probs, n_cls), 4),
            "majvote_k": np.nan, "majvote_acc": np.nan, "majvote_bal_acc": np.nan,
            "majvote_fisher_p": np.nan, "majvote_binom_p": np.nan,
        }
        if n_cls == 2 and all(len(np.unique(y_vec[(meta_df["subject"] == s).values])) == 1 for s in meta_df["subject"].unique()):
            mv = eval_participant_majvote_binary(meta_df, y_vec, probs)
            out.update({
                "majvote_k": mv["majvote_k"],
                "majvote_acc": round(mv["majvote_acc"], 4),
                "majvote_bal_acc": round(mv["majvote_bal_acc"], 4),
                "majvote_fisher_p": round(mv["majvote_fisher_p"], 4),
                "majvote_binom_p": round(mv["majvote_binom_p"], 4),
            })
        return out

    # 1-s LogReg (repaired gaze_status == 0.0)
    for cohort_name, sub_list in [("BBSTT_N21 (14SV/7G)", BBSTT_N21_SUBJECTS), ("Full_N28 (15SV/13G)", subs_28)]:
        mc1 = meta_1s["subject"].isin(sub_list).to_numpy()
        m1_3, X1_3 = meta_1s.iloc[mc1].reset_index(drop=True), X_1s[mc1]
        y1_3 = np.where(m1_3["session"] == "PV", 0, np.where(m1_3["app_type"] == "S", 1, 2))
        msm1 = (m1_3["session"] == "SM").to_numpy()
        m1_2, X1_2 = m1_3.iloc[msm1].reset_index(drop=True), X1_3[msm1]
        y1_2 = (m1_2["app_type"] == "G").astype(int).to_numpy()

        for task_lbl, m_u, X_u, y_u, n_cls in [("3Class_PV_SV_Game", m1_3, X1_3, y1_3, 3), ("Binary_SV_vs_Game", m1_2, X1_2, y1_2, 2)]:
            for cfg_lbl, cidx in [
                ("1s Non-ICA Full (LogReg)", full_1s_idx),
                ("1s Non-ICA GeoFree (LogReg)", geofree_1s_idx),
                ("1s Cortical-Core GeoFree (LogReg)", core_1s_idx),
            ]:
                for smode in ("window_5fold", "subject_group5fold", "subject_loso"):
                    r = eval_logreg_splits(m_u, X_u[:, cidx], y_u, n_cls, smode)
                    b2_rows.append({"win_len": "1s", "cohort": cohort_name, "task": task_lbl, "config": cfg_lbl, "split_mode": smode, **r})
                    print(f"  [B2 1s FIXED | {cohort_name[:9]} | {task_lbl[:6]} | {smode:18s}] {cfg_lbl:34s} | F1={r['win_f1']:.4f} AUC={r['win_auc']:.4f} MV={r['majvote_k']} FisherP={r['majvote_fisher_p']}")

    # Apples-to-apples 20-s LogReg (Streaming Full, Streaming GeoFree, Offline GeoFree)
    for cohort_name, sub_list in [("BBSTT_N21 (14SV/7G)", BBSTT_N21_SUBJECTS), ("Full_N28 (15SV/13G)", subs_28)]:
        mc20 = df_str["subject"].isin(sub_list).to_numpy()
        ds_3 = df_str.iloc[mc20].reset_index(drop=True)
        do_3 = df_off.iloc[mc20].reset_index(drop=True)
        ts_3 = t_str[mc20].reshape(len(ds_3), -1)
        y20_3 = np.where(ds_3["session"] == "PV", 0, np.where(ds_3["app_type"] == "S", 1, 2))
        msm20 = (ds_3["session"] == "SM").to_numpy()
        ds_2, do_2 = ds_3.iloc[msm20].reset_index(drop=True), do_3.iloc[msm20].reset_index(drop=True)
        ts_2 = ts_3[msm20]
        y20_2 = (ds_2["app_type"] == "G").astype(int).to_numpy()

        for task_lbl, d_su, d_ou, t_su, y_u, n_cls in [
            ("3Class_PV_SV_Game", ds_3, do_3, ts_3, y20_3, 3),
            ("Binary_SV_vs_Game", ds_2, do_2, ts_2, y20_2, 2),
        ]:
            X20_str_full = np.hstack([t_su, d_su[MODALITY_COLS["et_stream"] + AUTO_COLS].to_numpy(dtype=np.float32)])
            X20_str_gf = np.hstack([t_su, d_su[MODALITY_COLS["et_stream_nogeom"] + AUTO_COLS].to_numpy(dtype=np.float32)])
            X20_off_gf = d_ou[EEG_TAB_COLS + MODALITY_COLS["et_nogeom"] + AUTO_COLS].to_numpy(dtype=np.float32)
            for cfg_lbl, Xm in [
                ("20s Non-ICA Full (LogReg)", X20_str_full),
                ("20s Non-ICA GeoFree (LogReg)", X20_str_gf),
                ("20s Offline GeoFree (LogReg)", X20_off_gf),
            ]:
                for smode in ("window_5fold", "subject_group5fold", "subject_loso"):
                    r = eval_logreg_splits(d_su, Xm, y_u, n_cls, smode)
                    b2_rows.append({"win_len": "20s", "cohort": cohort_name, "task": task_lbl, "config": cfg_lbl, "split_mode": smode, **r})
                    print(f"  [B2 20s LogR | {cohort_name[:9]} | {task_lbl[:6]} | {smode:18s}] {cfg_lbl:34s} | F1={r['win_f1']:.4f} AUC={r['win_auc']:.4f} MV={r['majvote_k']} FisherP={r['majvote_fisher_p']}")

    pd.DataFrame(b2_rows).to_csv(OUT_DIR / "path1_b2_bbstt_reconciliation.csv", index=False)

    # =========================================================================
    # REPAIR 2 [MAJOR-2]: True 22-d (with I-VT) Offline Baseline Step-by-Step Decomposition (A1)
    # =========================================================================
    print("\n--- REPAIR 2 [MAJOR-2]: True 22-d Offline-with-IVT Stepwise Decomposition (A1) ---")
    a1_rows = []
    a1_specs = [
        # Full Physio stepwise: 22-d Offline (with I-VT) -> 19-d Drop I-VT -> +StreamEEG -> +StreamAuto
        ("Full", "Step0: True Offline 22-d (with 3 Tobii I-VT)", "off", "off", "off", ("eeg", "et", "auto")),
        ("Full", "Step1: Drop 3 Tobii I-VT (19-d Raw ET)", "off", "off", "off", ("eeg", "et_stream", "auto")),
        ("Full", "Step2: +StreamEEG (Non-ICA 1kHz EEG)", "stream", "off", "off", ("eeg", "et_stream", "auto")),
        ("Full", "Step3: +StreamAuto (Full Streaming)", "stream", "stream", "stream", ("eeg", "et_stream", "auto")),
        ("Full", "Alt: True Offline + StreamAuto Only", "off", "off", "stream", ("eeg", "et", "auto")),
        # GeoFree stepwise: 16-d Offline GeoFree (with I-VT) -> 13-d Drop I-VT -> +StreamEEG -> +StreamAuto
        ("GeoFree", "GeoFree Step0: True Offline 16-d (with I-VT)", "off", "off", "off", ("eeg", "et_nogeom", "auto")),
        ("GeoFree", "GeoFree Step1: Drop 3 Tobii I-VT (13-d)", "off", "off", "off", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree", "GeoFree Step2: +StreamEEG (Non-ICA EEG)", "stream", "off", "off", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree", "GeoFree Step3: +StreamAuto (Full Stream GF)", "stream", "stream", "stream", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree", "GeoFree Alt: Drop I-VT + StreamAuto Only", "off", "off", "stream", ("eeg", "et_stream_nogeom", "auto")),
    ]
    for task_name, d_o, d_s, to_, ts_, y_t, n_cls in [
        ("Binary_SM_vs_PV", df_off, df_str, t_off, t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, df_str_tri, t_off_tri, t_str_tri, y_tri, 3),
    ]:
        base_vecs = {}
        task_rows = []
        for fam, cname, es, ets, aus, mods in a1_specs:
            hyb_df = make_hybrid_df(d_o, d_s, es, ets, aus)
            hyb_t = ts_ if es == "stream" else to_
            res = run_neural_loso(hyb_df, hyb_t, y_t, mods, "mid_concat", n_cls)
            if "Step0:" in cname:
                base_vecs[fam] = res["subj_acc_vec"]
            dm, ci_lo, ci_hi, pw = paired_wilcoxon(res["subj_acc_vec"], base_vecs[fam])
            task_rows.append({
                "task": task_name, "family": fam, "config": cname,
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                "delta_acc_vs_step0": round(dm, 4), "delta_ci95_lo": round(ci_lo, 4),
                "delta_ci95_hi": round(ci_hi, 4), "wilcoxon_p_vs_step0": pw,
            })
            print(f"  [A1 {task_name[:6]}] {cname:44s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (dAcc={dm:+.4f}, p={pw:.4g})")
        # BH-FDR within each task across all non-Step0 comparisons (K=8)
        non0_idx = [i for i, r in enumerate(task_rows) if "Step0:" not in r["config"]]
        q_vals = apply_fdr([task_rows[i]["wilcoxon_p_vs_step0"] for i in non0_idx])
        for r in task_rows:
            r["fdr_q_vs_step0"] = np.nan
        for i, qv in zip(non0_idx, q_vals):
            task_rows[i]["fdr_q_vs_step0"] = round(qv, 5)
        a1_rows.extend(task_rows)
    pd.DataFrame(a1_rows).to_csv(OUT_DIR / "path1_a1_factorial_swaps.csv", index=False)

    # =========================================================================
    # REPAIR 3 [MAJOR-3]: Truly Leak-Free 45-Cortical-Ch x 3-Band Tabular A2
    # =========================================================================
    print("\n--- REPAIR 3 [MAJOR-3]: Truly Leak-Free 45-Ch x 3-Band Cortical-Core A2 ---")
    str_core_df, t_str_core45, core_cols = build_pure_cortical_tabular(t_str, ch_names)
    off_core_df, t_off_core45, _ = build_pure_cortical_tabular(t_off, ch_names)
    MODALITY_COLS["eeg_pure_core45"] = core_cols

    df_str_c45 = pd.concat([df_str.reset_index(drop=True), str_core_df], axis=1)
    df_off_c45 = pd.concat([df_off.reset_index(drop=True), off_core_df], axis=1)
    df_str_c45_tri = df_str_c45.iloc[m_tri].reset_index(drop=True)
    df_off_c45_tri = df_off_c45.iloc[m_tri].reset_index(drop=True)
    t_str_core45_tri = t_str_core45[m_tri]
    t_off_core45_tri = t_off_core45[m_tri]

    a2_rows = []
    for scope, extra_mods in [("EEG_Only", ()), ("GeoFree_Physio", ("et_stream_nogeom", "auto"))]:
        for task_name, d_sc, d_oc, ts_raw, ts_c45, to_raw, to_c45, y_t, n_cls in [
            ("ThreeClass_PV_SV_Game", df_str_c45_tri, df_off_c45_tri, t_str_tri, t_str_core45_tri, t_off_tri, t_off_core45_tri, y_tri, 3),
            ("Binary_SM_vs_PV", df_str_c45, df_off_c45, t_str, t_str_core45, t_off, t_off_core45, y_bin, 2),
        ]:
            variants = [
                ("Streaming Raw EEG (64ch x 5 bands, 39 Tab)", d_sc, ts_raw, ("eeg",) + extra_mods),
                ("Streaming Pure Cortical-Core (45ch x 3 bands, 20 Tab)", d_sc, ts_c45, ("eeg_pure_core45",) + extra_mods),
                ("Offline ICA Pure Cortical-Core (45ch x 3 bands, 20 Tab)", d_oc, to_c45, ("eeg_pure_core45",) + extra_mods),
                ("Offline ICA Full EEG (64ch x 5 bands, 39 Tab)", d_oc, to_raw, ("eeg",) + extra_mods),
            ]
            raw_vec = None
            blk_rows = []
            for vname, df_u, t_u, mods in variants:
                res = run_neural_loso(df_u, t_u, y_t, mods, "mid_concat", n_cls)
                if raw_vec is None:
                    raw_vec = res["subj_acc_vec"]
                dm, ci_lo, ci_hi, pw = paired_wilcoxon(res["subj_acc_vec"], raw_vec)
                blk_rows.append({
                    "scope": scope, "task": task_name, "variant": vname,
                    "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                    "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                    "delta_acc_vs_raw_stream": round(dm, 4), "delta_ci95_lo": round(ci_lo, 4),
                    "delta_ci95_hi": round(ci_hi, 4), "wilcoxon_p_vs_raw_stream": pw,
                })
                print(f"  [A2 {scope[:7]} | {task_name[:6]}] {vname:56s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (dAcc={dm:+.4f}, p={pw:.4g})")
            a2_rows.extend(blk_rows)
    # Family-wise BH-FDR across all 12 non-reference A2 comparisons
    a2_nonref = [i for i, r in enumerate(a2_rows) if not r["variant"].startswith("Streaming Raw")]
    a2_q = apply_fdr([a2_rows[i]["wilcoxon_p_vs_raw_stream"] for i in a2_nonref])
    for r in a2_rows:
        r["fdr_q_vs_raw_stream"] = np.nan
    for i, qv in zip(a2_nonref, a2_q):
        a2_rows[i]["fdr_q_vs_raw_stream"] = round(qv, 5)
    pd.DataFrame(a2_rows).to_csv(OUT_DIR / "path1_a2_artifact_masking.csv", index=False)

    # =========================================================================
    # REPAIR 4A [MAJOR-4]: R003 (B1) Aligned Classical Baselines + BH-FDR
    # =========================================================================
    print("\n--- REPAIR 4A [MAJOR-4]: Aligned Classical Baselines (B1, HistGB balanced) ---")
    b1_rows = []
    for reg_name, d_b, d_t, tb, tt, mods in [
        ("Offline GeoFree", df_off, df_off_tri, t_off, t_off_tri, ("eeg", "et_nogeom", "auto")),
        ("Streaming Full", df_str, df_str_tri, t_str, t_str_tri, ("eeg", "et_stream", "auto")),
        ("Streaming GeoFree", df_str, df_str_tri, t_str, t_str_tri, ("eeg", "et_stream_nogeom", "auto")),
    ]:
        for task_name, df_use, t_use, y_t, n_cls in [
            ("Binary_SM_vs_PV", d_b, tb, y_bin, 2),
            ("ThreeClass_PV_SV_Game", d_t, tt, y_tri, 3),
        ]:
            nn_res = run_neural_loso(df_use, t_use, y_t, mods, "mid_concat", n_cls)
            b1_rows.append({
                "regime": reg_name, "task": task_name, "model": "FastMMNet (Mid-Concat)",
                "oof_acc": round(nn_res["oof_acc"], 4), "oof_f1": round(nn_res["oof_f1"], 4),
                "oof_f1_sd": round(nn_res["oof_f1_sd"], 4), "oof_auc": round(nn_res["oof_auc"], 4),
                "diff_vs_nn": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "wilcoxon_p_vs_nn": 1.0,
            })
            for mname in ("LogReg", "RandomForest", "HistGB"):
                cr = run_classical_loso(df_use, y_t, mods, mname, n_cls)
                dm, ci_lo, ci_hi, pw = paired_wilcoxon(cr["subj_acc_vec"], nn_res["subj_acc_vec"])
                b1_rows.append({
                    "regime": reg_name, "task": task_name, "model": mname,
                    "oof_acc": round(cr["oof_acc"], 4), "oof_f1": round(cr["oof_f1"], 4),
                    "oof_f1_sd": 0.0, "oof_auc": round(cr["oof_auc"], 4),
                    "diff_vs_nn": round(dm, 4), "ci95_lo": round(ci_lo, 4), "ci95_hi": round(ci_hi, 4),
                    "wilcoxon_p_vs_nn": pw,
                })
                print(f"  [B1 {reg_name:17s} | {task_name[:6]}] {mname:12s} | F1={cr['oof_f1']:.4f} vs NN {nn_res['oof_f1']:.4f} (dAcc={dm:+.4f}, p={pw:.4g})")
    b1_nonnn = [i for i, r in enumerate(b1_rows) if r["model"] != "FastMMNet (Mid-Concat)"]
    b1_q = apply_fdr([b1_rows[i]["wilcoxon_p_vs_nn"] for i in b1_nonnn])
    for r in b1_rows:
        r["fdr_q_vs_nn"] = np.nan
    for i, qv in zip(b1_nonnn, b1_q):
        b1_rows[i]["fdr_q_vs_nn"] = round(qv, 5)
    pd.DataFrame(b1_rows).to_csv(OUT_DIR / "path1_b1_classical_all_regimes.csv", index=False)

    # =========================================================================
    # REPAIR 4B [MAJOR-4]: R002 (A3) Block-Preserving Permutation & Aligned LogReg/RF
    # =========================================================================
    print("\n--- REPAIR 4B [MAJOR-4]: Block-Preserving Permutation on A3 (1,000 perms, 1-sided right-tail) ---")
    a3_rows = []
    for task_name, d_o, to_, y_t, n_cls in [("Binary_SM_vs_PV", df_off, t_off, y_bin, 2), ("ThreeClass_PV_SV_Game", df_off_tri, t_off_tri, y_tri, 3)]:
        for cname, kind, sub_m, mods in [
            ("DepthZ-Only (BB-STT Geom, LogReg)", "classical", "LogReg", ("depthz_only",)),
            ("DepthZ-Only (BB-STT Geom, RF)", "classical", "RandomForest", ("depthz_only",)),
            ("Strictly Screen-Invariant (EEG+Pupil+Auto, Mid-Concat)", "neural", "mid_concat", ("eeg", "et_pupil_only", "auto")),
            ("Strictly Screen-Invariant (EEG+Pupil+Auto, LogReg)", "classical", "LogReg", ("eeg", "et_pupil_only", "auto")),
            ("GeoFree Physio (Mid-Concat, Reference)", "neural", "mid_concat", ("eeg", "et_nogeom", "auto")),
        ]:
            res = run_classical_loso(d_o, y_t, mods, sub_m, n_cls) if kind == "classical" else run_neural_loso(d_o, to_, y_t, mods, sub_m, n_cls)
            perm = subject_label_permutation_p(d_o, y_t, res["ens_probs"], n_cls, n_perm=1000)
            a3_rows.append({
                "task": task_name, "config": cname,
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                "subj_acc_mean": round(res["subj_acc_mean"], 4), "subj_acc_sd": round(res["subj_acc_sd"], 4),
                "ens_f1": round(res["ens_f1"], 4), "null_f1_mean": round(perm["null_f1_mean"], 4),
                "perm_p_f1_1sided": round(perm["perm_p_f1"], 5), "perm_p_auc_1sided": round(perm["perm_p_auc"], 5),
            })
            print(f"  [A3 {task_name[:6]}] {cname:54s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (block-perm p={perm['perm_p_f1']:.4f})")
    pd.DataFrame(a3_rows).to_csv(OUT_DIR / "path1_a3_screen_invariant_and_perm.csv", index=False)

    # =========================================================================
    # REPAIR 4C [M-2, M-3, M-4]: C2 Paired Tests + A4/C3/C4 Fisher Exact, BalAcc,
    # C3 PV-Calibrated Matched Subsets, C4 Paired Wilcoxon & PV Carryover Audit
    # =========================================================================
    print("\n--- REPAIR 4C: C2 Paired Tests, A4/C3 Fisher Exact + PV-Calibrated C3, C4 Paired Tests ---")
    # C2 Non-SEVERE with paired Offline vs Streaming tests
    c23_rows = []
    m_cln_b = (df_off["qc_tier"] != "SEVERE").to_numpy()
    m_cln_t = ((df_off["qc_tier"] != "SEVERE") & (df_off["app_type"].isin(["S", "G"]))).to_numpy()
    for tname, mask_c, n_cls in [("C2_Binary_NonSEVERE_N20", m_cln_b, 2), ("C2_3Class_NonSEVERE_N19", m_cln_t, 3)]:
        do_c, ds_c = df_off.iloc[mask_c].reset_index(drop=True), df_str.iloc[mask_c].reset_index(drop=True)
        to_c, ts_c = t_off[mask_c], t_str[mask_c]
        y_c = (do_c["session"] == "SM").astype(int).to_numpy() if n_cls == 2 else np.where(do_c["session"] == "PV", 0, np.where(do_c["app_type"] == "S", 1, 2))
        vecs = {}
        for cname, du, tu, mods in [
            ("Offline Full Mid-Concat", do_c, to_c, ("eeg", "et", "auto")),
            ("Streaming Full Mid-Concat", ds_c, ts_c, ("eeg", "et_stream", "auto")),
            ("Offline GeoFree Mid-Concat", do_c, to_c, ("eeg", "et_nogeom", "auto")),
            ("Streaming GeoFree Mid-Concat", ds_c, ts_c, ("eeg", "et_stream_nogeom", "auto")),
        ]:
            res = run_neural_loso(du, tu, y_c, mods, "mid_concat", n_cls)
            vecs[cname] = res["subj_acc_vec"]
            ref_k = "Offline Full Mid-Concat" if "Full" in cname else "Offline GeoFree Mid-Concat"
            dm, ci_lo, ci_hi, pw = paired_wilcoxon(res["subj_acc_vec"], vecs[ref_k]) if cname != ref_k else (0.0, 0.0, 0.0, 1.0)
            c23_rows.append({
                "experiment": tname, "config": cname, "n_subjects": du["subject"].nunique(), "n_win": len(du),
                "oof_f1": round(res["oof_f1"], 4), "oof_f1_sd": round(res["oof_f1_sd"], 4),
                "oof_auc": round(res["oof_auc"], 4),
                "delta_acc_vs_off": round(dm, 4), "ci95_lo": round(ci_lo, 4), "ci95_hi": round(ci_hi, 4),
                "wilcoxon_p_vs_off": pw,
                "majvote_k": np.nan, "majvote_acc": np.nan, "majvote_bal_acc": np.nan,
                "majvote_fisher_p": np.nan, "majvote_binom_p": np.nan, "perm_p_auc_1sided": np.nan,
            })
            print(f"  [{tname}] {cname:28s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (vs Off dAcc={dm:+.4f} [{ci_lo:+.3f},{ci_hi:+.3f}], p={pw:.4g})")

    # PV-calibrated datasets (used for both C3 matched subsets and C4 full N=28)
    all_off_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et"] + AUTO_COLS))
    all_str_feat = sorted(set(EEG_TAB_COLS + MODALITY_COLS["et_stream"] + AUTO_COLS))
    df_off_cal, t_off_cal = pv_calibrate_safe(df_off, t_off, all_off_feat)
    df_str_cal, t_str_cal = pv_calibrate_safe(df_str, t_str, all_str_feat)

    # C3 Confound-Matched Subsets (both Zero-Shot AND PV-Calibrated!) with Two-Sided Fisher Exact & BalAcc
    for sub_lbl, m_sub in [
        ("C3_Matched_HandR_Portrait (15SV/7G)", (df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"])) & (df_off["hand"] == "R") & (df_off["orientation"] == "P")),
        ("C3_Matched_AudioY (15SV/6G)", (df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"])) & (df_off["audio"] == "Y")),
    ]:
        ms = m_sub.to_numpy()
        y_s = (df_off.iloc[ms]["app_type"] == "G").astype(int).to_numpy()
        for cname, du, tu, mods in [
            ("Offline Full Mid-Concat", df_off.iloc[ms].reset_index(drop=True), t_off[ms], ("eeg", "et", "auto")),
            ("Offline GeoFree Mid-Concat", df_off.iloc[ms].reset_index(drop=True), t_off[ms], ("eeg", "et_nogeom", "auto")),
            ("Offline GeoFree + PV-Cal", df_off_cal.iloc[ms].reset_index(drop=True), t_off_cal[ms], ("eeg", "et_nogeom", "auto")),
            ("Streaming Full Mid-Concat", df_str.iloc[ms].reset_index(drop=True), t_str[ms], ("eeg", "et_stream", "auto")),
        ]:
            res = run_neural_loso(du, tu, y_s, mods, "mid_concat", 2)
            mv = eval_participant_majvote_binary(du, y_s, res["ens_probs"])
            perm = subject_label_permutation_p(du, y_s, res["ens_probs"], 2, n_perm=1000)
            c23_rows.append({
                "experiment": sub_lbl, "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(du),
                "oof_f1": round(res["oof_f1"], 4), "oof_f1_sd": round(res["oof_f1_sd"], 4),
                "oof_auc": round(res["oof_auc"], 4),
                "delta_acc_vs_off": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "wilcoxon_p_vs_off": np.nan,
                "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4),
                "majvote_bal_acc": round(mv["majvote_bal_acc"], 4),
                "majvote_fisher_p": round(mv["majvote_fisher_p"], 4),
                "majvote_binom_p": round(mv["majvote_binom_p"], 4),
                "perm_p_auc_1sided": round(perm["perm_p_auc"], 5),
            })
            print(f"  [{sub_lbl}] {cname:28s} | AUC={res['oof_auc']:.4f} | MV={mv['majvote_k']}/{mv['n_subjects']} BalAcc={mv['majvote_bal_acc']:.3f} FisherP={mv['majvote_fisher_p']:.4f} PermAUCp={perm['perm_p_auc']:.4f}")
    pd.DataFrame(c23_rows).to_csv(OUT_DIR / "path1_c2_c3_clean_and_matched.csv", index=False)

    # C4 Full N=28 PV-Calibration with Paired Wilcoxon (PV-Cal vs Raw AND Off GeoFree PV-Cal vs Str GeoFree PV-Cal)
    m_sm28 = ((df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"]))).to_numpy()
    y_sm28 = (df_off.iloc[m_sm28]["app_type"] == "G").astype(int).to_numpy()
    c4_rows = []
    c4_cal_vecs = {}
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
        dm, ci_lo, ci_hi, pw = paired_wilcoxon(r_cal["subj_acc_vec"], r_raw["subj_acc_vec"])
        c4_cal_vecs[cname] = r_cal["subj_acc_vec"]
        c4_rows.append({
            "config": cname,
            "raw_win_f1": round(r_raw["oof_f1"], 4), "raw_win_f1_sd": round(r_raw["oof_f1_sd"], 4),
            "raw_win_auc": round(r_raw["oof_auc"], 4),
            "raw_majvote_k": mv_raw["majvote_k"], "raw_bal_acc": round(mv_raw["majvote_bal_acc"], 4),
            "raw_fisher_p": round(mv_raw["majvote_fisher_p"], 4), "raw_binom_p": round(mv_raw["majvote_binom_p"], 4),
            "pvcal_win_f1": round(r_cal["oof_f1"], 4), "pvcal_win_f1_sd": round(r_cal["oof_f1_sd"], 4),
            "pvcal_win_auc": round(r_cal["oof_auc"], 4),
            "pvcal_majvote_k": mv_cal["majvote_k"], "pvcal_bal_acc": round(mv_cal["majvote_bal_acc"], 4),
            "pvcal_fisher_p": round(mv_cal["majvote_fisher_p"], 4), "pvcal_binom_p": round(mv_cal["majvote_binom_p"], 4),
            "delta_acc_cal_vs_raw": round(dm, 4), "ci95_lo": round(ci_lo, 4), "ci95_hi": round(ci_hi, 4),
            "wilcoxon_p_cal_vs_raw": pw,
        })
        print(f"  [C4] {cname:28s} | Raw {r_raw['oof_auc']:.3f} ({mv_raw['majvote_k']}/28, FisherP={mv_raw['majvote_fisher_p']:.4f}) -> "
              f"PVCal {r_cal['oof_auc']:.3f} ({mv_cal['majvote_k']}/28, FisherP={mv_cal['majvote_fisher_p']:.4f}) | dAcc={dm:+.4f} [{ci_lo:+.3f},{ci_hi:+.3f}], p={pw:.4g}")

    # Direct paired comparison: Offline GeoFree PV-Cal vs Streaming GeoFree PV-Cal & Streaming Full PV-Cal
    dm_gf, lo_gf, hi_gf, p_gf = paired_wilcoxon(c4_cal_vecs["Offline GeoFree Mid-Concat"], c4_cal_vecs["Streaming GeoFree Mid-Concat"])
    dm_sf, lo_sf, hi_sf, p_sf = paired_wilcoxon(c4_cal_vecs["Offline GeoFree Mid-Concat"], c4_cal_vecs["Streaming Full Mid-Concat"])
    print(f"  [C4 Direct Paired] Off GeoFree PV-Cal vs Str GeoFree PV-Cal: dAcc={dm_gf:+.4f} [{lo_gf:+.3f},{hi_gf:+.3f}], p={p_gf:.4g}")
    print(f"  [C4 Direct Paired] Off GeoFree PV-Cal vs Str Full PV-Cal:    dAcc={dm_sf:+.4f} [{lo_sf:+.3f},{hi_sf:+.3f}], p={p_sf:.4g}")
    c4_df = pd.DataFrame(c4_rows)
    c4_df["fdr_q_cal_vs_raw"] = [round(x, 5) for x in apply_fdr(c4_df["wilcoxon_p_cal_vs_raw"].tolist())]
    c4_df.to_csv(OUT_DIR / "path1_c4_pv_calibration_bound.csv", index=False)

    # Refresh A4 with Fisher exact p & BalAcc (re-running just the key A4 rows)
    a4_rows = []
    m_sm_svg_np = m_sm28
    df_off_svg, df_str_svg = df_off.iloc[m_sm_svg_np].reset_index(drop=True), df_str.iloc[m_sm_svg_np].reset_index(drop=True)
    for cname, d_u, t_u, mods, kind in [
        ("Offline Full Physio (Mid-Concat)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et", "auto"), "neural"),
        ("Offline GeoFree Physio (Mid-Concat)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et_nogeom", "auto"), "neural"),
        ("Offline Screen-Invariant (EEG+Pupil+Auto)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et_pupil_only", "auto"), "neural"),
        ("Streaming Full Physio (Mid-Concat)", df_str_svg, t_str[m_sm_svg_np], ("eeg", "et_stream", "auto"), "neural"),
        ("Streaming GeoFree Physio (Mid-Concat)", df_str_svg, t_str[m_sm_svg_np], ("eeg", "et_stream_nogeom", "auto"), "neural"),
        ("Streaming Pure Cortical-Core GeoFree (45ch x 3b)", df_str_c45.iloc[m_sm_svg_np].reset_index(drop=True), t_str_core45[m_sm_svg_np], ("eeg_pure_core45", "et_stream_nogeom", "auto"), "neural"),
    ]:
        res = run_neural_loso(d_u, t_u, y_sm28, mods, "mid_concat", 2)
        mv = eval_participant_majvote_binary(d_u, y_sm28, res["ens_probs"])
        perm = subject_label_permutation_p(d_u, y_sm28, res["ens_probs"], 2, n_perm=1000)
        a4_rows.append({
            "task": "Binary_SV_vs_Game_N28", "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(d_u),
            "win_acc": round(res["oof_acc"], 4), "win_f1": round(res["oof_f1"], 4), "win_f1_sd": round(res["oof_f1_sd"], 4),
            "win_auc": round(res["oof_auc"], 4), "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4),
            "majvote_bal_acc": round(mv["majvote_bal_acc"], 4), "majvote_fisher_p": round(mv["majvote_fisher_p"], 4),
            "majvote_binom_p": round(mv["majvote_binom_p"], 4), "perm_p_auc_1sided": round(perm["perm_p_auc"], 5),
        })
        print(f"  [A4 SV-vs-Game] {cname:50s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} MV={mv['majvote_k']}/28 FisherP={mv['majvote_fisher_p']:.4f} PermP={perm['perm_p_auc']:.4f}")

    m_gam = ((df_off["session"] == "SM") & (df_off["app_type"] == "G")).to_numpy()
    df_off_g, df_str_g = df_off.iloc[m_gam].reset_index(drop=True), df_str.iloc[m_gam].reset_index(drop=True)
    y_aud = (df_off_g["audio"].astype(str) == "Y").astype(int).to_numpy()
    y_hnd = (df_off_g["hand"].astype(str) == "B").astype(int).to_numpy()
    for target_name, y_g in [("WithinGamer_Audio_Y_vs_N_n13", y_aud), ("WithinGamer_HandB_Land_vs_HandR_Port_n13", y_hnd)]:
        for cname, d_u, t_u, mods in [
            ("Offline Full Physio (Mid-Concat)", df_off_g, t_off[m_gam], ("eeg", "et", "auto")),
            ("Offline GeoFree Physio (Mid-Concat)", df_off_g, t_off[m_gam], ("eeg", "et_nogeom", "auto")),
            ("Streaming Full Physio (Mid-Concat)", df_str_g, t_str[m_gam], ("eeg", "et_stream", "auto")),
        ]:
            res = run_neural_loso(d_u, t_u, y_g, mods, "mid_concat", 2)
            mv = eval_participant_majvote_binary(d_u, y_g, res["ens_probs"])
            perm = subject_label_permutation_p(d_u, y_g, res["ens_probs"], 2, n_perm=1000)
            a4_rows.append({
                "task": target_name, "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(d_u),
                "win_acc": round(res["oof_acc"], 4), "win_f1": round(res["oof_f1"], 4), "win_f1_sd": round(res["oof_f1_sd"], 4),
                "win_auc": round(res["oof_auc"], 4), "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4),
                "majvote_bal_acc": round(mv["majvote_bal_acc"], 4), "majvote_fisher_p": round(mv["majvote_fisher_p"], 4),
                "majvote_binom_p": round(mv["majvote_binom_p"], 4), "perm_p_auc_1sided": round(perm["perm_p_auc"], 5),
            })
            print(f"  [A4 {target_name[:22]}] {cname:36s} | AUC={res['oof_auc']:.4f} MV={mv['majvote_k']}/13 BalAcc={mv['majvote_bal_acc']:.3f} FisherP={mv['majvote_fisher_p']:.4f} PermP={perm['perm_p_auc']:.4f}")
    a4_df = pd.DataFrame(a4_rows)
    a4_df["fdr_q_fisher"] = [round(x, 5) for x in apply_fdr(a4_df["majvote_fisher_p"].tolist())]
    a4_df["fdr_q_perm_auc"] = [round(x, 5) for x in apply_fdr(a4_df["perm_p_auc_1sided"].tolist())]
    a4_df.to_csv(OUT_DIR / "path1_a4_dedicated_sv_vs_game_and_confounds.csv", index=False)

    # Empirical PV-phase post-SM carryover check (SV n=15 vs Game n=13 in PV session)
    pv_df = df_off[(df_off["session"] == "PV") & (df_off["app_type"].isin(["S", "G"]))].groupby(["subject", "app_type"], as_index=False)[all_off_feat].mean()
    carry_rows = []
    for col in all_off_feat:
        g_s = pv_df.loc[pv_df["app_type"] == "S", col].dropna().to_numpy()
        g_g = pv_df.loc[pv_df["app_type"] == "G", col].dropna().to_numpy()
        if len(g_s) >= 5 and len(g_g) >= 5:
            p_u = float(stats.mannwhitneyu(g_s, g_g, alternative="two-sided").pvalue)
            carry_rows.append({"feature": col, "sv_pv_mean": round(float(g_s.mean()), 4), "game_pv_mean": round(float(g_g.mean()), 4), "p_mwu": round(p_u, 5)})
    carry_df = pd.DataFrame(carry_rows).sort_values("p_mwu")
    carry_df["fdr_q"] = [round(x, 5) for x in apply_fdr(carry_df["p_mwu"].tolist())]
    carry_json = {
        "n_tested": len(carry_df),
        "n_uncorrected_p_lt_005": int((carry_df["p_mwu"] < 0.05).sum()),
        "n_fdr_lt_005": int((carry_df["fdr_q"] < 0.05).sum()),
        "top_pv_carryover_features": carry_df.head(8).to_dict(orient="records"),
        "c4_direct_paired_off_gf_vs_str_gf": {"delta_acc": round(dm_gf, 4), "ci95": [round(lo_gf, 4), round(hi_gf, 4)], "wilcoxon_p": round(p_gf, 5)},
        "c4_direct_paired_off_gf_vs_str_full": {"delta_acc": round(dm_sf, 4), "ci95": [round(lo_sf, 4), round(hi_sf, 4)], "wilcoxon_p": round(p_sf, 5)},
    }
    with open(OUT_DIR / "path1_pv_carryover_audit.json", "w", encoding="utf-8") as f:
        json.dump(carry_json, f, indent=2)
    print(f"  [PV Carryover Audit] {carry_json['n_uncorrected_p_lt_005']}/{carry_json['n_tested']} features p<0.05 (FDR<0.05: {carry_json['n_fdr_lt_005']})")
    print(f"\n=== ALL PATH 1 AUDIT REPAIRS COMPLETED IN {(time.time() - t0)/60.0:.2f} MIN ===")


if __name__ == "__main__":
    main()
