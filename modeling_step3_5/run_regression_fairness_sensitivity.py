"""Step 3B (Audit-Repaired): SAS/MPPUS Regression (LOO + Repeated 5-Fold CV) + Fairness & Quality Sensitivity Audit.

Audit fixes applied:
  - [P1-3] Adds Repeated 5-Fold CV alongside LOO to avoid the LOO fold-mean anti-correlation artifact (rho = -1.0),
           and explicitly reports MeanBaseline LOO rho = -1.000 so readers see why heavily regularized LOO gives negative rho.
  - [P1-9] Fixes 3-Class Fairness_AppType metric (computes present-class Macro-F1 instead of dividing by 3 with a
           guaranteed 0.0 for the absent true class!), adds 95% bootstrap CIs on subgroup gaps + BH-FDR, and evaluates
           on the Primary model (Full Physio Mid-Concat).
  - [D] Removes all unused imports and unused OOF columns.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

WORKSPACE_ROOT = Path(r"f:\A multimodal dataset of EEG")
AUDIT_OUT = WORKSPACE_ROOT / "audit_repro" / "outputs"
STEP2_OUT = WORKSPACE_ROOT / "analysis_step2" / "outputs"
OUT_DIR = WORKSPACE_ROOT / "modeling_step3_5" / "outputs"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    v = np.isfinite(p)
    pv = p[v]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    q = pv[order] * m / np.arange(1, m + 1)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    res = np.empty(m)
    res[order] = q
    out[v] = res
    return out


def predictive_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - sse / sst) if sst > 0 else np.nan


def bootstrap_gap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    gaps = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def build_subject_feature_matrix() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Participant-level SM + Delta(SM-PV) feature table (N=30), strictly zero questionnaire columns."""
    ss = pd.read_csv(STEP2_OUT / "subject_session_summary.csv")
    sm = ss[ss["session"] == "SM"].set_index("subject").sort_index()
    pv = ss[ss["session"] == "PV"].set_index("subject").sort_index()

    feat_groups = {}
    frames = []

    def add_group(name: str, cols: list[str], include_delta: bool = True):
        use = [c for c in cols if c in sm.columns]
        parts = [sm[use].add_prefix("sm_")]
        if include_delta:
            parts.append((sm[use] - pv[use]).add_prefix("delta_"))
        g_df = pd.concat(parts, axis=1)
        feat_groups[name] = list(g_df.columns)
        frames.append(g_df)

    eeg_core = [
        "eeg_snr_Delta", "eeg_snr_Theta", "eeg_snr_Alpha", "eeg_snr_Beta", "eeg_snr_Gamma",
        "eeg_frontal_mid_logp_Theta", "eeg_occipital_logp_Alpha", "eeg_central_logp_Beta",
        "eeg_occipital_logp_Gamma", "eeg_theta_alpha_diff_db", "eeg_global_alpha_minus_theta_snr",
        "eeg_engagement_beta_at", "eeg_faa_f4_f3",
    ]
    et_core = [
        "et_pupil_mean_mm", "et_pupil_sd_mm", "et_pupil_diff_mm",
        "et_gaze_x_mean", "et_gaze_y_mean", "et_gaze_dispersion", "et_gaze_stability",
        "et_gaze_vel_med", "et_gaze3d_z_med_mm", "et_ivt_fixation_pct", "et_ivt_saccade_pct",
        "imu_gyro_mean",
    ]
    auto_core = [
        "ppg_hr_bpm", "ppg_rmssd_ms", "ppg_sdnn_ms",
        "gsr_scl_mean_uS", "gsr_phasic_mean_uS", "gsr_scr_rate_per_min", "gsr_scr_amp_uS",
    ]
    gest_core = ["beh_n_tap", "beh_n_swipe", "beh_n_drag", "beh_n_gestures"]

    add_group("eeg", eeg_core, include_delta=True)
    add_group("et", et_core, include_delta=True)
    add_group("auto", auto_core, include_delta=True)
    add_group("gesture", gest_core, include_delta=False)

    X_df = pd.concat(frames, axis=1)
    X_df["sas_total"] = sm["sas_total"]
    X_df["mppus_total"] = sm["mppus_total"]
    X_df["age"] = sm["age"]
    X_df["sex_male"] = (sm["sex"] == "M").astype(float)
    X_df["app_type"] = sm["app_type"]
    X_df["qc_tier"] = sm["qc_tier"]
    return X_df, feat_groups


def eval_repeated_5fold(X: np.ndarray, y: np.ndarray, mfactory) -> tuple[float, float, float, float]:
    """Repeated 5-fold CV (5 repeats x 5 folds) avoids LOO fold-mean anti-correlation artifact."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    maes, r2s, rhos = [], [], []
    for rep in range(5):
        preds = np.zeros(len(y), dtype=float)
        splits = list(rkf.split(X))[rep * 5:(rep + 1) * 5]
        for tr, te in splits:
            if mfactory is None:
                preds[te] = y[tr].mean()
            else:
                pipe = mfactory()
                pipe.fit(X[tr], y[tr])
                preds[te] = pipe.predict(X[te])
        maes.append(mean_absolute_error(y, preds))
        r2s.append(predictive_r2(y, preds))
        r, _ = stats.spearmanr(y, preds)
        if np.isfinite(r):
            rhos.append(float(r))
    return (
        round(float(np.mean(maes)), 2),
        round(float(np.mean(r2s)), 4),
        round(float(np.mean(rhos)), 4) if rhos else np.nan,
        round(float(np.std(r2s, ddof=1)), 4),
    )


def run_questionnaire_regression() -> None:
    print("=== Step 3B-1 (Repaired): SAS & MPPUS Regression (LOO + Repeated 5-Fold CV, N=30) ===")
    X_df, fgroups = build_subject_feature_matrix()
    n = len(X_df)

    feature_sets = [
        ("EEG only", fgroups["eeg"]),
        ("ET+IMU only", fgroups["et"]),
        ("PPG+GSR only", fgroups["auto"]),
        ("All Physio (EEG+ET+Auto)", fgroups["eeg"] + fgroups["et"] + fgroups["auto"]),
        ("All Physio + Gestures", fgroups["eeg"] + fgroups["et"] + fgroups["auto"] + fgroups["gesture"]),
    ]

    reg_rows = []
    oof_out = X_df[["app_type", "qc_tier", "sas_total", "mppus_total"]].copy()

    for target in ["sas_total", "mppus_total"]:
        y = X_df[target].to_numpy(dtype=float)

        # Trivial MeanBaseline: explicitly show LOO rho = -1.000 artifact!
        y_base_loo = np.array([np.delete(y, i).mean() for i in range(n)])
        rho_b_loo, _ = stats.spearmanr(y, y_base_loo)
        mae_5f, r2_5f, rho_5f, _ = eval_repeated_5fold(np.zeros((n, 1)), y, None)
        reg_rows.append({
            "target": target, "feature_set": "Baseline (Fold Mean)", "model": "MeanBaseline", "n": n,
            "loo_mae": round(float(mean_absolute_error(y, y_base_loo)), 2),
            "loo_rmse": round(float(np.sqrt(mean_squared_error(y, y_base_loo))), 2),
            "loo_pred_r2": round(predictive_r2(y, y_base_loo), 4),
            "loo_spearman_rho": round(float(rho_b_loo), 4),
            "cv5x5_mae": mae_5f, "cv5x5_pred_r2": r2_5f, "cv5x5_spearman_rho": rho_5f,
            "note": "LOO fold mean is mathematically anti-correlated (rho=-1.0) with y_i",
        })

        for fset_name, cols in feature_sets:
            X = X_df[cols].to_numpy(dtype=float)
            models = {
                "RidgeCV": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                 RidgeCV(alphas=np.logspace(-1, 4, 25))),
                "ElasticNetCV": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                      ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, random_state=42, max_iter=3000)),
                "SVR_RBF": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                 SVR(kernel="rbf", C=10.0, epsilon=2.0)),
                "RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                                      RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=42)),
            }
            for mname, mfactory in models.items():
                preds = np.zeros(n, dtype=float)
                for i in range(n):
                    tr = np.arange(n) != i
                    pipe = mfactory()
                    pipe.fit(X[tr], y[tr])
                    preds[i] = float(pipe.predict(X[i:i + 1])[0])

                mae = float(mean_absolute_error(y, preds))
                rmse = float(np.sqrt(mean_squared_error(y, preds)))
                r2 = predictive_r2(y, preds)
                rho, _ = stats.spearmanr(y, preds)
                mae_5f, r2_5f, rho_5f, _ = eval_repeated_5fold(X, y, mfactory)

                shrink_flag = "LOO mean-shrinkage artifact" if (np.isfinite(rho) and rho < -0.7 and r2 <= 0) else ""
                reg_rows.append({
                    "target": target, "feature_set": fset_name, "model": mname, "n": n,
                    "loo_mae": round(mae, 2), "loo_rmse": round(rmse, 2),
                    "loo_pred_r2": round(r2, 4),
                    "loo_spearman_rho": round(float(rho), 4) if np.isfinite(rho) else np.nan,
                    "cv5x5_mae": mae_5f, "cv5x5_pred_r2": r2_5f, "cv5x5_spearman_rho": rho_5f,
                    "note": shrink_flag,
                })
                if fset_name == "All Physio (EEG+ET+Auto)" and mname == "RandomForest":
                    oof_out[f"{target}_pred_rf_physio"] = np.round(preds, 2)

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT_DIR / "loso_questionnaire_regression.csv", index=False)
    oof_out.reset_index().to_csv(OUT_DIR / "loso_questionnaire_oof.csv", index=False)

    for target in ["sas_total", "mppus_total"]:
        sub_r = reg_df[reg_df["target"] == target].sort_values("loo_mae")
        print(f"\n  Top models for {target} (N=30):")
        print(sub_r.head(6)[["feature_set", "model", "loo_mae", "loo_pred_r2", "cv5x5_mae", "cv5x5_pred_r2", "cv5x5_spearman_rho"]].to_string(index=False))


def compute_subgroup_metrics(oof_df: pd.DataFrame, reg_qc: pd.DataFrame, task: str, n_classes: int) -> list[dict]:
    df = oof_df.merge(
        reg_qc[["subject", "n_bad_channels", "n_ica_eog_excluded", "et_sm_valid_pct", "et_pv_valid_pct", "flag_imu_accel_drop"]],
        on="subject", how="left",
    )

    sub_rows = []
    for sub, g in df.groupby("subject"):
        yt = g["y_true"].to_numpy()
        yp = g["y_pred"].to_numpy()
        acc = float(accuracy_score(yt, yp))
        auc = float(roc_auc_score(yt, g["prob_c1"].to_numpy())) if n_classes == 2 else np.nan
        sub_rows.append({
            "subject": sub, "acc": acc, "auc": auc,
            "sex": g["sex"].iloc[0], "age": float(g["age"].iloc[0]),
            "app_type": g["app_type"].iloc[0], "qc_tier": g["qc_tier"].iloc[0],
            "n_bad_channels": int(g["n_bad_channels"].iloc[0]),
            "n_ica_eog_excluded": int(g["n_ica_eog_excluded"].iloc[0]),
            "et_min_valid_pct": float(min(g["et_sm_valid_pct"].iloc[0], g["et_pv_valid_pct"].iloc[0])),
            "flag_imu_accel_drop": bool(g["flag_imu_accel_drop"].iloc[0]),
        })
    sdf = pd.DataFrame(sub_rows)

    age_med = float(sdf["age"].median())
    groupings = [
        ("Fairness_Sex", "Male (M)", sdf["sex"] == "M", "Female (F)", sdf["sex"] == "F"),
        ("Fairness_Age", f"Younger (<={age_med:.0f})", sdf["age"] <= age_med, f"Older (>{age_med:.0f})", sdf["age"] > age_med),
        ("Fairness_AppType", "Short-Video (S)", sdf["app_type"] == "S", "Gaming (G)", sdf["app_type"] == "G"),
        ("Sensitivity_BadCh", "High Bads (>=15)", sdf["n_bad_channels"] >= 15, "Normal Bads (<15)", sdf["n_bad_channels"] < 15),
        ("Sensitivity_ICA", "Max EOG ICA (==5)", sdf["n_ica_eog_excluded"] == 5, "Lower EOG ICA (<5)", sdf["n_ica_eog_excluded"] < 5),
        ("Sensitivity_QCTier", "SEVERE QC", sdf["qc_tier"] == "SEVERE", "CLEAN+WARN QC", sdf["qc_tier"] != "SEVERE"),
        ("Sensitivity_ETValid", "Low ET (<70%)", sdf["et_min_valid_pct"] < 70.0, "Normal ET (>=70%)", sdf["et_min_valid_pct"] >= 70.0),
        ("Sensitivity_IMUDrop", "IMU Drop Flag", sdf["flag_imu_accel_drop"], "Normal IMU", ~sdf["flag_imu_accel_drop"]),
    ]

    out = []
    for axis, lbl_a, mask_a, lbl_b, mask_b in groupings:
        ga, gb = sdf[mask_a], sdf[mask_b]
        if len(ga) == 0 or len(gb) == 0:
            continue
        acc_a = ga["acc"].to_numpy()
        acc_b = gb["acc"].to_numpy()
        _, p_acc = stats.mannwhitneyu(acc_a, acc_b, alternative="two-sided") if len(acc_a) >= 2 and len(acc_b) >= 2 else (np.nan, np.nan)
        ci_lo, ci_hi = bootstrap_gap_ci(acc_a, acc_b, n_boot=2000, seed=42)

        # Compute present-class Macro-F1 (fixes the absent-class 0.0 F1 bug in 3-Class Fairness_AppType!)
        dfa = df[df["subject"].isin(set(ga["subject"]))]
        dfb = df[df["subject"].isin(set(gb["subject"]))]
        present_a = sorted(dfa["y_true"].unique().tolist())
        present_b = sorted(dfb["y_true"].unique().tolist())
        f1_a = float(f1_score(dfa["y_true"], dfa["y_pred"], labels=present_a, average="macro"))
        f1_b = float(f1_score(dfb["y_true"], dfb["y_pred"], labels=present_b, average="macro"))
        power_note = "Low power (n<8)" if min(len(ga), len(gb)) < 8 else ""

        out.append({
            "task": task, "axis": axis,
            "group_A": lbl_a, "n_A": len(ga),
            "acc_A_mean": round(float(acc_a.mean()), 4), "acc_A_median": round(float(np.median(acc_a)), 4),
            "present_cls_f1_A": round(f1_a, 4),
            "group_B": lbl_b, "n_B": len(gb),
            "acc_B_mean": round(float(acc_b.mean()), 4), "acc_B_median": round(float(np.median(acc_b)), 4),
            "present_cls_f1_B": round(f1_b, 4),
            "acc_gap_A_minus_B": round(float(acc_a.mean() - acc_b.mean()), 4),
            "gap_ci95_lo": round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
            "gap_ci95_hi": round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
            "p_mwu_acc": round(float(p_acc), 4) if np.isfinite(p_acc) else np.nan,
            "power_note": power_note,
        })
    return out


def run_fairness_and_sensitivity() -> None:
    print("\n=== Step 3B-2 (Repaired): Fairness & Quality Sensitivity on Primary Model (Mid-Concat) ===")
    reg_qc = pd.read_csv(AUDIT_OUT / "anomaly_registry.csv")
    bin_oof = pd.read_csv(OUT_DIR / "loso_binary_oof_predictions.csv")
    tri_oof = pd.read_csv(OUT_DIR / "loso_triclass_oof_predictions.csv")

    rows = []
    rows.extend(compute_subgroup_metrics(bin_oof, reg_qc, "Binary_SM_vs_PV", n_classes=2))
    rows.extend(compute_subgroup_metrics(tri_oof, reg_qc, "ThreeClass_PV_SV_Game", n_classes=3))
    out_df = pd.DataFrame(rows)
    for task in out_df["task"].unique():
        m = out_df["task"] == task
        out_df.loc[m, "fdr_q_acc"] = bh_fdr(out_df.loc[m, "p_mwu_acc"].to_numpy())
    out_df.to_csv(OUT_DIR / "fairness_and_sensitivity.csv", index=False)

    print(out_df[["task", "axis", "group_A", "n_A", "acc_A_mean", "group_B", "n_B", "acc_B_mean",
                  "acc_gap_A_minus_B", "p_mwu_acc", "fdr_q_acc", "power_note"]].to_string(index=False))


def main():
    run_questionnaire_regression()
    run_fairness_and_sensitivity()


if __name__ == "__main__":
    main()
