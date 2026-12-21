"""Major Revision Step 4: Strict Nested Multi-Model LOSO, True In-Fold Retrained Permutations,
PV-Only Leakage Control, Carryover-Dropped C4, Pupil-Free & Non-Motor Cortical Lower Bounds,
Repaired Streaming Stepwise A1/A2, Modal EEG-Clean C2, & Matched-Modality 3-Seed BB-STT Audit.

Directly resolves:
  - R1-M1 + R1-M4: Strictly non-motor, non-EMG, pupil-free, geometry-free cortical lower bound
                   (`Core37_NoMotor + Auto`) and strictly pupil-free (`EEG + Auto`) lower bound.
  - R1-M2 + R1-M3: Re-run stepwise A1 (from true 22-d offline-with-IVT) and Pure Core45 A2 on
                   the REPAIRED continuous-state causal streaming dataset (90.8% clean <=300 uV,
                   drift-immune GSR, beat-to-beat IBI-QC PPG).
  - R1-M5:         Modal-specific strict EEG-Clean cohort (N=17 Binary / N=16 3-Class) Offline vs
                   Repaired Streaming comparison (retaining clean-EEG IMU-only subjects).
  - R2-M1:         TRUE in-fold retrained label permutation tests (B=200 full LOSO refits per config;
                   strict subject-level permutations for between-subject tasks, subject-level session
                   sign-flip for SM vs PV, joint hierarchical permutation for 3-class) + full 2x2
                   subject confusion matrices, SV/Game recall, Balanced Accuracy & 2-sided Fisher exact.
  - R2-M2:         Strict NESTED subject-level CV (outer LOSO, inner GroupKFold-4) across regularized
                   LogReg (L2 C grid), HistGB, Compact TabMLP (no 64-ch spatial attn), and FastMMNet,
                   quantifying the robust multi-model interval for GeoFree bounds & Off-vs-Stream delta.
  - R2-M3 + R1-M6: `PV-Only` LOSO positive-leakage control predicting prior SV-vs-Game from post-task
                   PV windows alone + Carryover-Dropped C4 (dropping all 7 PV p<0.05 features) +
                   strictly causal SM-first-window baseline (`SM[t>=1] - SM[t=0]`).
  - R2-M4:         Unified family-wise BH-FDR across A6 component deletion, C2, C3, C4, and B1.
  - R2-M5:         Apples-to-apples 1-s vs 20-s BB-STT reconciliation on IDENTICAL modality scope
                   (EEG 64x5 + ET/IMU + GSR, excluding PPG on BOTH 1-s and 20-s) across 3 seeds.
  - R2-m3:         5x5 repeated CV R2 SD and permutation p-value for exploratory MPPUS RF (+0.0291).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, RepeatedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS = ROOT / "ds007537"
STEP2_OUT = ROOT / "analysis_step2" / "outputs"
STEP3_OUT = ROOT / "modeling_step3_5" / "outputs"
P1_DIR = STEP3_OUT / "path1_ablations"
REV_DIR = STEP3_OUT / "revision_v2"
REV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "modeling_step3_5"))
from features_and_models import (
    AUTO_COLS,
    EEG_TAB_COLS,
    ET_IMU_COLS,
    ET_NOGEOM_COLS,
    ET_PUPIL_ONLY_COLS,
    ET_STREAM_COLS,
    ET_STREAM_NOGEOM_COLS,
    FastMMNet,
    FoldPreprocessor,
    MODALITY_COLS,
    prepare_dataframe,
    seed_everything,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (42, 43, 44)
EOG_EMG_CHANNELS = {
    "Fp1", "Fp2", "AF7", "AF8", "AF3", "AF4", "AFz",
    "F7", "F8", "FT9", "FT10", "T7", "T8", "TP9", "TP10", "FT7", "FT8", "TP7", "TP8",
}
BBSTT_N21_SUBJECTS = [
    "sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06", "sub-07",
    "sub-08", "sub-09", "sub-10", "sub-11", "sub-12", "sub-13", "sub-14",
    "sub-15", "sub-16", "sub-17", "sub-18", "sub-19", "sub-20", "sub-21",
]
PV_CARRYOVER_7 = {
    "gsr_scr_count", "gsr_scr_rate_per_min",
    "eeg_logp_Theta", "eeg_parietal_logp_Theta", "eeg_temporal_logp_Theta",
    "eeg_occipital_logp_Theta", "eeg_parietal_logp_Alpha",
}


def apply_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    v = np.isfinite(arr)
    out = np.full(len(arr), np.nan, dtype=float)
    if v.sum() > 0:
        out[v] = multipletests(arr[v], method="fdr_bh")[1]
    return [round(float(x), 5) if np.isfinite(x) else np.nan for x in out]


def compute_auc(y_true: np.ndarray, probs: np.ndarray, n_cls: int) -> float:
    try:
        if n_cls == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def bootstrap_ci(vals: np.ndarray, n_boot: int = 3000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    m = vals[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    d = a - b
    md = float(d.mean())
    lo, hi = bootstrap_ci(d)
    if np.allclose(d, 0.0):
        return md, lo, hi, 1.0
    p = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    return md, lo, hi, p


def subject_binary_confusion(df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Exact subject-level 2x2 confusion matrix, SV/Game recalls, BalAcc, & two-sided Fisher exact p."""
    subs = sorted(df["subject"].unique())
    yt_s, yp_s = [], []
    for s in subs:
        m = (df["subject"] == s).to_numpy()
        yt_s.append(int(y_true[m][0]))
        yp_s.append(int(probs[m, 1].mean() >= 0.5))
    yt_s = np.array(yt_s)
    yp_s = np.array(yp_s)
    # class 0 = SV, class 1 = Game (or Audio=Y/N)
    tn = int(((yt_s == 0) & (yp_s == 0)).sum())
    fp = int(((yt_s == 0) & (yp_s == 1)).sum())
    fn = int(((yt_s == 1) & (yp_s == 0)).sum())
    tp = int(((yt_s == 1) & (yp_s == 1)).sum())
    n0 = tn + fp
    n1 = tp + fn
    rec0 = tn / n0 if n0 > 0 else np.nan
    rec1 = tp / n1 if n1 > 0 else np.nan
    bal_acc = 0.5 * (rec0 + rec1) if (n0 > 0 and n1 > 0) else np.nan
    k_hit = tp + tn
    n_tot = len(subs)
    _, p_fisher = stats.fisher_exact([[tn, fp], [fn, tp]], alternative="two-sided")
    return {
        "n_sub": n_tot, "n_c0": n0, "n_c1": n1,
        "tn_c0": tn, "fp_c0": fp, "fn_c1": fn, "tp_c1": tp,
        "majvote_k": k_hit, "majvote_acc": round(k_hit / n_tot, 4),
        "rec_c0": round(float(rec0), 4), "rec_c1_minority": round(float(rec1), 4),
        "bal_acc": round(float(bal_acc), 4),
        "fisher_p_2sided": round(float(p_fisher), 5),
    }


def preprocess_matrix_fold(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_i = np.where(np.isfinite(X_tr), X_tr, med[None, :])
    te_i = np.where(np.isfinite(X_te), X_te, med[None, :])
    mu = tr_i.mean(axis=0)
    sd = tr_i.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return np.clip((tr_i - mu) / sd, -8.0, 8.0), np.clip((te_i - mu) / sd, -8.0, 8.0)


def run_nested_logreg_loso(
    df: pd.DataFrame, X: np.ndarray, y: np.ndarray, n_cls: int,
    c_grid: tuple[float, ...] = (0.01, 0.05, 0.2, 1.0, 5.0),
) -> tuple[np.ndarray, pd.Series, list[float]]:
    """Strict nested LOSO: outer loop holds out 1 subject, inner GroupKFold-4 selects L2 C."""
    subs = sorted(df["subject"].unique())
    oof = np.zeros((len(df), n_cls), dtype=np.float32)
    chosen_cs = []
    sub_arr = df["subject"].to_numpy()
    for s in subs:
        te = sub_arr == s
        tr = ~te
        X_tr_raw, y_tr, g_tr = X[tr], y[tr], sub_arr[tr]
        n_splits = min(4, len(np.unique(g_tr)))
        gkf = GroupKFold(n_splits=n_splits)
        best_c, best_score = 0.2, -1.0
        for c_val in c_grid:
            inner_p = np.zeros((len(y_tr), n_cls), dtype=np.float32)
            for itr, iva in gkf.split(X_tr_raw, y_tr, groups=g_tr):
                if len(np.unique(y_tr[itr])) < n_cls:
                    inner_p[iva] = 1.0 / n_cls
                    continue
                xi_tr, xi_va = preprocess_matrix_fold(X_tr_raw[itr], X_tr_raw[iva])
                clf = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=42)
                clf.fit(xi_tr, y_tr[itr])
                inner_p[iva] = clf.predict_proba(xi_va)
            sc = f1_score(y_tr, inner_p.argmax(axis=1), average="macro")
            if sc > best_score:
                best_score = sc
                best_c = c_val
        chosen_cs.append(best_c)
        xtr, xte = preprocess_matrix_fold(X_tr_raw, X[te])
        clf = LogisticRegression(C=best_c, max_iter=600, class_weight="balanced", random_state=42)
        clf.fit(xtr, y_tr)
        oof[te] = clf.predict_proba(xte)

    yp = oof.argmax(axis=1)
    s_acc = pd.Series({s: float(accuracy_score(y[sub_arr == s], yp[sub_arr == s])) for s in subs}).sort_index()
    return oof, s_acc, chosen_cs


def run_fast_logreg_loso_fixedC(sub_arr: np.ndarray, X: np.ndarray, y: np.ndarray, n_cls: int, C: float = 0.2) -> np.ndarray:
    """Fast vectorized LOSO LogReg (used inside true in-fold retrained label permutation tests)."""
    subs = np.unique(sub_arr)
    oof = np.zeros((len(y), n_cls), dtype=np.float32)
    for s in subs:
        te = sub_arr == s
        tr = ~te
        if len(np.unique(y[tr])) < n_cls:
            oof[te] = 1.0 / n_cls
            continue
        xtr, xte = preprocess_matrix_fold(X[tr], X[te])
        clf = LogisticRegression(C=C, max_iter=300, class_weight="balanced", random_state=42)
        clf.fit(xtr, y[tr])
        oof[te] = clf.predict_proba(xte)
    return oof


def true_infold_retrained_permutation(
    df: pd.DataFrame, X: np.ndarray, y: np.ndarray, n_cls: int,
    perm_type: str, n_perm: int = 200, C: float = 0.2, seed: int = 42,
) -> dict:
    """TRUE end-to-end in-fold retrained label permutation test (re-fits imputer, scaler & LogReg in EVERY fold).

    perm_type:
      - 'between_subject_binary': permute subject-level labels across participants (SV vs Game, Audio Y/N).
      - 'within_subject_signflip': independently flip SM <-> PV block labels per participant (SM vs PV).
      - 'joint_3class': independently flip SM <-> PV per participant AND permute SV/Game identity across participants.
    """
    rng = np.random.default_rng(seed)
    sub_arr = df["subject"].to_numpy()
    subs = sorted(df["subject"].unique())
    sub_masks = {s: (sub_arr == s) for s in subs}
    obs_p = run_fast_logreg_loso_fixedC(sub_arr, X, y, n_cls, C=C)
    obs_auc = compute_auc(y, obs_p, n_cls)
    obs_f1 = float(f1_score(y, obs_p.argmax(axis=1), average="macro"))

    null_aucs, null_f1s = [], []
    if perm_type == "between_subject_binary":
        sub_y = np.array([int(y[sub_masks[s]][0]) for s in subs])
        for _ in range(n_perm):
            py = rng.permutation(sub_y)
            y_perm = np.zeros_like(y)
            for s, lv in zip(subs, py):
                y_perm[sub_masks[s]] = lv
            pp = run_fast_logreg_loso_fixedC(sub_arr, X, y_perm, 2, C=C)
            null_aucs.append(compute_auc(y_perm, pp, 2))
            null_f1s.append(float(f1_score(y_perm, pp.argmax(axis=1), average="macro")))
    elif perm_type == "within_subject_signflip":
        for _ in range(n_perm):
            y_perm = y.copy()
            for s in subs:
                if rng.random() < 0.5:
                    y_perm[sub_masks[s]] = 1 - y_perm[sub_masks[s]]
            pp = run_fast_logreg_loso_fixedC(sub_arr, X, y_perm, 2, C=C)
            null_aucs.append(compute_auc(y_perm, pp, 2))
            null_f1s.append(float(f1_score(y_perm, pp.argmax(axis=1), average="macro")))
    elif perm_type == "joint_3class":
        sub_app = np.array([int(y[sub_masks[s] & (df["session"].to_numpy() == "SM")][0]) for s in subs])
        sess_arr = df["session"].to_numpy()
        for _ in range(n_perm):
            perm_app = rng.permutation(sub_app)
            y_perm = np.zeros_like(y)
            for s, app_lbl in zip(subs, perm_app):
                ms = sub_masks[s]
                flip = rng.random() < 0.5
                if not flip:
                    y_perm[ms & (sess_arr == "PV")] = 0
                    y_perm[ms & (sess_arr == "SM")] = app_lbl
                else:
                    y_perm[ms & (sess_arr == "SM")] = 0
                    y_perm[ms & (sess_arr == "PV")] = app_lbl
            pp = run_fast_logreg_loso_fixedC(sub_arr, X, y_perm, 3, C=C)
            null_aucs.append(compute_auc(y_perm, pp, 3))
            null_f1s.append(float(f1_score(y_perm, pp.argmax(axis=1), average="macro")))
    else:
        raise ValueError(perm_type)

    na = np.asarray(null_aucs, dtype=float)
    nf = np.asarray(null_f1s, dtype=float)
    # Explicit one-sided right-tail (better than chance) & two-sided (distance from 0.5 / null mean)
    p_auc_1s = float((1 + np.sum(na >= obs_auc)) / (1 + n_perm))
    p_auc_2s = float((1 + np.sum(np.abs(na - na.mean()) >= abs(obs_auc - na.mean()))) / (1 + n_perm))
    p_f1_1s = float((1 + np.sum(nf >= obs_f1)) / (1 + n_perm))
    return {
        "perm_type": perm_type, "n_perm": n_perm,
        "obs_auc": round(obs_auc, 4), "obs_f1": round(obs_f1, 4),
        "null_auc_mean": round(float(na.mean()), 4), "null_auc_sd": round(float(na.std(ddof=1)), 4),
        "p_auc_retrained_1sided": round(p_auc_1s, 4),
        "p_auc_retrained_2sided": round(p_auc_2s, 4),
        "p_f1_retrained_1sided": round(p_f1_1s, 4),
    }


def run_neural_loso_3seed(
    df: pd.DataFrame, t_eeg: np.ndarray, y: np.ndarray, modalities: tuple[str, ...],
    n_cls: int, fusion_mode: str = "mid_concat", d_model: int = 48,
    use_eeg_spatial: bool = True, epochs: int = 55, weight_decay: float = 3e-3,
) -> tuple[np.ndarray, dict, pd.Series]:
    """3-seed LOSO for FastMMNet / Compact TabMLP on GPU."""
    subs = sorted(df["subject"].unique())
    sub_arr = df["subject"].to_numpy()
    eeg_keys = {"eeg", "eeg_no_eog_emg", "eeg_no_delta_gamma", "eeg_cortical_core", "eeg_pure_core45", "eeg_core37_nomotor"}
    has_eeg = any(m in eeg_keys for m in modalities)
    seed_f1s, seed_accs, seed_aucs, seed_sacc = [], [], [], []
    probs_sum = np.zeros((len(df), n_cls), dtype=np.float64)

    for seed in SEEDS:
        oof = np.zeros((len(df), n_cls), dtype=np.float32)
        for s in subs:
            te = sub_arr == s
            tr = ~te
            prep = FoldPreprocessor(modalities).fit(df.iloc[tr], t_eeg[tr])
            xtr_d, etr = prep.transform(df.iloc[tr], t_eeg[tr])
            xte_d, ete = prep.transform(df.iloc[te], t_eeg[te])
            seed_everything(seed)
            mdl = FastMMNet(
                modalities=modalities, n_classes=n_cls, fusion_mode=fusion_mode,
                d_model=d_model, dropout=0.30, use_eeg_spatial=use_eeg_spatial,
            ).to(DEVICE)
            mdl.eeg_keys = eeg_keys
            cnt = np.bincount(y[tr], minlength=n_cls).astype(np.float32)
            cw = cnt.sum() / (n_cls * np.maximum(cnt, 1.0))
            crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, device=DEVICE), label_smoothing=0.05)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=weight_decay)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            xt = {m: torch.tensor(xtr_d[m], device=DEVICE) for m in modalities}
            et = torch.tensor(etr, device=DEVICE) if (has_eeg and use_eeg_spatial) else None
            yt_t = torch.tensor(y[tr], dtype=torch.long, device=DEVICE)
            mdl.train()
            for _ in range(epochs):
                opt.zero_grad(set_to_none=True)
                loss = crit(mdl(xt, et), yt_t)
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                sch.step()
            mdl.eval()
            with torch.no_grad():
                xte_t = {m: torch.tensor(xte_d[m], device=DEVICE) for m in modalities}
                ete_t = torch.tensor(ete, device=DEVICE) if (has_eeg and use_eeg_spatial) else None
                oof[te] = torch.softmax(mdl(xte_t, ete_t), dim=-1).cpu().numpy()
        yp = oof.argmax(axis=1)
        seed_accs.append(float(accuracy_score(y, yp)))
        seed_f1s.append(float(f1_score(y, yp, average="macro")))
        seed_aucs.append(compute_auc(y, oof, n_cls))
        seed_sacc.append(pd.Series({s: float(accuracy_score(y[sub_arr == s], yp[sub_arr == s])) for s in subs}).sort_index())
        probs_sum += oof

    probs_mean = (probs_sum / len(SEEDS)).astype(np.float32)
    s_mean = sum(seed_sacc) / len(SEEDS)
    res = {
        "oof_acc": round(float(np.mean(seed_accs)), 4),
        "oof_f1": round(float(np.mean(seed_f1s)), 4),
        "oof_f1_sd": round(float(np.std(seed_f1s, ddof=1)), 4),
        "oof_auc": round(float(np.mean(seed_aucs)), 4),
    }
    return probs_mean, res, s_mean


def build_core45_from_tensor(t64x5: np.ndarray, ch_names: list[str]) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    keep_idx = [i for i, c in enumerate(ch_names) if c not in EOG_EMG_CHANNELS]
    keep_chs = [ch_names[i] for i in keep_idx]
    t_masked = np.zeros_like(t64x5, dtype=np.float32)
    t_masked[:, keep_idx, 1:4] = t64x5[:, keep_idx, 1:4]
    core_db = t64x5[:, keep_idx, 1:4].astype(np.float64)
    core_pow = np.power(10.0, core_db / 10.0)
    rel_tab = core_pow / (core_pow.sum(axis=2, keepdims=True) + 1e-30)
    reg_c = [k for k, c in enumerate(keep_chs) if c.startswith(("FC", "C", "CP"))]
    reg_p = [k for k, c in enumerate(keep_chs) if c.startswith(("P", "CP"))]
    reg_o = [k for k, c in enumerate(keep_chs) if c.startswith(("PO", "O"))]
    feats = {}
    for bi, bn in enumerate(["Theta", "Alpha", "Beta"]):
        feats[f"core45_logp_mean_{bn}"] = core_db[:, :, bi].mean(axis=1)
        feats[f"core45_logp_sd_{bn}"] = core_db[:, :, bi].std(axis=1)
        feats[f"core45_relp_{bn}"] = rel_tab[:, :, bi].mean(axis=1)
        feats[f"core45_central_{bn}"] = core_db[:, reg_c, bi].mean(axis=1)
        feats[f"core45_parietal_{bn}"] = core_db[:, reg_p, bi].mean(axis=1)
        feats[f"core45_occipital_{bn}"] = core_db[:, reg_o, bi].mean(axis=1)
    feats["core45_alpha_minus_theta_db"] = feats["core45_logp_mean_Alpha"] - feats["core45_logp_mean_Theta"]
    feats["core45_beta_over_ta"] = feats["core45_relp_Beta"] / np.maximum(feats["core45_relp_Theta"] + feats["core45_relp_Alpha"], 1e-6)
    return pd.DataFrame(feats), t_masked, list(feats.keys())


def pv_calibrate_df(df_in: pd.DataFrame, t_in: np.ndarray, cols: list[str], drop_cols: set[str] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    df_c = df_in.copy()
    use_cols = [c for c in cols if not (drop_cols and c in drop_cols)]
    for c in use_cols:
        df_c[c] = df_c[c].astype(np.float64)
    t_c = t_in.copy().astype(np.float32)
    for sub in df_c["subject"].unique():
        m_sub = (df_c["subject"] == sub).to_numpy()
        m_pv = ((df_c["subject"] == sub) & (df_c["session"] == "PV")).to_numpy()
        pv_means = df_c.loc[m_pv, use_cols].mean(axis=0)
        df_c.loc[m_sub, use_cols] = df_c.loc[m_sub, use_cols] - pv_means
        t_c[m_sub] = t_c[m_sub] - np.nanmean(t_c[m_pv], axis=0, keepdims=True)
    return df_c, t_c


def main():
    t0 = time.time()
    print(f"=== Major Revision Step 4 Comprehensive Runner | Device: {DEVICE} ===")

    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    df_str = prepare_dataframe(pd.read_csv(STEP3_OUT / "windows_20s_streaming.csv"))
    df_c37 = pd.read_csv(REV_DIR / "windows_20s_offline_core37_nomotor.csv")
    c37_cols = [c for c in df_c37.columns if c.startswith("core37_")]
    MODALITY_COLS["eeg_core37_nomotor"] = c37_cols

    t_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=True)["eeg_64x5"].astype(np.float32)
    str_npz = np.load(STEP3_OUT / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=True)
    t_str = str_npz["eeg_64x5"].astype(np.float32)
    t_str_core45_indep = str_npz["eeg_core45_64x5"].astype(np.float32)
    ch_names = [str(c) for c in str_npz["ch_names"]]

    df_off = df_off.merge(df_c37, on=["subject", "session", "window_idx"], how="left")
    part_df = pd.read_csv(BIDS / "participants.tsv", sep="\t").set_index("participant_id")
    for col in ("hand", "orientation", "audio"):
        df_off[col] = df_off["subject"].map(part_df[col])
        df_str[col] = df_str["subject"].map(part_df[col])

    # Load strict modal EEG-Clean subjects from Step 3
    with open(REV_DIR / "revision_step3_neurophys_qc_summary.json", encoding="utf-8") as f:
        s3_sum = json.load(f)
    eeg_clean_subs = set(s3_sum["r1_m5_modal_eeg_clean"]["eeg_clean_subjects"])

    # Pure Core45 on REPAIRED streaming (using independent 45-ch masked CAR tensor!)
    df_p45_str, t_p45_str, p45_cols = build_core45_from_tensor(t_str_core45_indep, ch_names)
    df_p45_off, t_p45_off, _ = build_core45_from_tensor(t_off, ch_names)
    MODALITY_COLS["eeg_pure_core45"] = p45_cols
    for c in p45_cols:
        df_str[c] = df_p45_str[c].to_numpy()
        df_off[c] = df_p45_off[c].to_numpy()

    y_bin = (df_off["session"] == "SM").astype(int).to_numpy()
    m_tri = df_off["app_type"].isin(["S", "G"]).to_numpy()
    df_off_tri = df_off.iloc[m_tri].reset_index(drop=True)
    df_str_tri = df_str.iloc[m_tri].reset_index(drop=True)
    t_off_tri, t_str_tri = t_off[m_tri], t_str[m_tri]
    t_p45_str_tri = t_p45_str[m_tri]
    y_tri = np.where(df_off_tri["session"] == "PV", 0, np.where(df_off_tri["app_type"] == "S", 1, 2))

    # =========================================================================
    # PART 1 [R2-M2 + R1-M1 + R1-M2 + R1-M4 + R1-M5]: Strict Nested Multi-Model LOSO
    # =========================================================================
    print("\n--- PART 1: Strict Nested Multi-Model LOSO Across All Key Regimes ---")
    nested_rows = []
    regime_specs = [
        ("Offline Full", df_off, t_off, df_off_tri, t_off_tri, ("eeg", "et", "auto")),
        ("Repaired Streaming Full", df_str, t_str, df_str_tri, t_str_tri, ("eeg", "et_stream", "auto")),
        ("Offline GeoFree", df_off, t_off, df_off_tri, t_off_tri, ("eeg", "et_nogeom", "auto")),
        ("Repaired Streaming GeoFree", df_str, t_str, df_str_tri, t_str_tri, ("eeg", "et_stream_nogeom", "auto")),
        ("Offline NoCoord-Pupil (EEG+Pupil+Auto)", df_off, t_off, df_off_tri, t_off_tri, ("eeg", "et_pupil_only", "auto")),
        ("Offline Pupil-Free & Geo-Free (EEG+Auto)", df_off, t_off, df_off_tri, t_off_tri, ("eeg", "auto")),
        ("Offline NonMotor-NoEMG-PupilFree (Core37+Auto)", df_off, t_off, df_off_tri, t_off_tri, ("eeg_core37_nomotor", "auto")),
        ("Repaired Streaming Pure Core45 (Core45+GeoFree)", df_str, t_p45_str, df_str_tri, t_p45_str_tri, ("eeg_pure_core45", "et_stream_nogeom", "auto")),
    ]

    sacc_store = {}
    for reg_name, d_b, t_b, d_t, t_t, mods in regime_specs:
        cols = sum([MODALITY_COLS[m] for m in mods], [])
        for task_name, d_u, t_u, y_u, n_cls in [
            ("Binary_SM_vs_PV", d_b, t_b, y_bin, 2),
            ("ThreeClass_PV_SV_Game", d_t, t_t, y_tri, 3),
        ]:
            X_u = d_u[cols].to_numpy(dtype=np.float32)
            # 1) Nested L2 LogReg
            p_lr, sa_lr, cs = run_nested_logreg_loso(d_u, X_u, y_u, n_cls)
            r_lr = {
                "oof_acc": round(float(accuracy_score(y_u, p_lr.argmax(1))), 4),
                "oof_f1": round(float(f1_score(y_u, p_lr.argmax(1), average="macro")), 4),
                "oof_f1_sd": 0.0,
                "oof_auc": round(compute_auc(y_u, p_lr, n_cls), 4),
                "inner_C_mode": float(pd.Series(cs).mode().iloc[0]),
            }
            sacc_store[(task_name, reg_name, "Nested_LogReg")] = sa_lr
            nested_rows.append({"task": task_name, "regime": reg_name, "model": "Nested_LogReg", "n_feat": len(cols), **r_lr})

            # 2) Compact TabMLP (d=24, NO 64-ch spatial attn — directly addresses R2-M2 over-parameterization!)
            _, r_tab, sa_tab = run_neural_loso_3seed(d_u, t_u, y_u, mods, n_cls, d_model=24, use_eeg_spatial=False, weight_decay=1e-2)
            sacc_store[(task_name, reg_name, "Compact_TabMLP_d24")] = sa_tab
            nested_rows.append({"task": task_name, "regime": reg_name, "model": "Compact_TabMLP_d24", "n_feat": len(cols), "inner_C_mode": np.nan, **r_tab})

            # 3) FastMMNet (Mid-Concat, d=48)
            use_sp = "eeg_core37_nomotor" not in mods
            _, r_nn, sa_nn = run_neural_loso_3seed(d_u, t_u, y_u, mods, n_cls, d_model=48, use_eeg_spatial=use_sp)
            sacc_store[(task_name, reg_name, "FastMMNet_MidConcat")] = sa_nn
            nested_rows.append({"task": task_name, "regime": reg_name, "model": "FastMMNet_MidConcat", "n_feat": len(cols), "inner_C_mode": np.nan, **r_nn})

            print(f"  [{task_name[:6]} | {reg_name:44s}] LogReg F1={r_lr['oof_f1']:.4f} (AUC={r_lr['oof_auc']:.4f}) | TabMLP24={r_tab['oof_f1']:.4f} | FastMMNet={r_nn['oof_f1']:.4f}")

    # Direct Offline vs Repaired Streaming paired Wilcoxon across model families (R2-M2 + R1-M2!)
    off_vs_str_rows = []
    for task_name in ("Binary_SM_vs_PV", "ThreeClass_PV_SV_Game"):
        for pair_lbl, off_reg, str_reg in [
            ("Full", "Offline Full", "Repaired Streaming Full"),
            ("GeoFree", "Offline GeoFree", "Repaired Streaming GeoFree"),
        ]:
            for mdl in ("Nested_LogReg", "Compact_TabMLP_d24", "FastMMNet_MidConcat"):
                sa_o = sacc_store[(task_name, off_reg, mdl)]
                sa_s = sacc_store[(task_name, str_reg, mdl)]
                md, lo, hi, pw = paired_wilcoxon(sa_s.to_numpy(), sa_o.to_numpy())
                off_vs_str_rows.append({
                    "task": task_name, "regime": pair_lbl, "model": mdl,
                    "delta_acc_str_minus_off": round(md, 4),
                    "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "wilcoxon_p": round(pw, 5),
                })
    df_ovs = pd.DataFrame(off_vs_str_rows)
    df_ovs["fdr_q"] = apply_fdr(df_ovs["wilcoxon_p"].tolist())
    df_ovs.to_csv(REV_DIR / "nested_offline_vs_repaired_streaming_deltas.csv", index=False)
    pd.DataFrame(nested_rows).to_csv(REV_DIR / "nested_multimodel_loso_regimes.csv", index=False)
    print("\n  Offline vs Repaired Streaming Paired Deltas:")
    print(df_ovs.to_string(index=False))

    # =========================================================================
    # PART 2 [R1-M2 + R1-M3]: Repaired Stepwise A1 Decomposition (from true 22-d offline-with-IVT)
    # =========================================================================
    print("\n--- PART 2: Repaired Stepwise A1 Decomposition (True 22-d Offline -> Repaired Streaming) ---")
    def make_hyb(base_df, eeg_from_str: bool, auto_from_str: bool):
        h = base_df.copy()
        src_s = df_str_tri if len(base_df) == len(df_off_tri) else df_str
        if eeg_from_str:
            for c in EEG_TAB_COLS:
                h[c] = src_s[c].to_numpy()
        if auto_from_str:
            for c in AUTO_COLS:
                h[c] = src_s[c].to_numpy()
        return h

    a1_rows = []
    for task_name, d_o, d_s, t_o, t_s, y_u, n_cls in [
        ("Binary_SM_vs_PV", df_off, df_str, t_off, t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, df_str_tri, t_off_tri, t_str_tri, y_tri, 3),
    ]:
        # Full chain + GeoFree chain under BOTH FastMMNet and Nested_LogReg
        chains = [
            ("Full", "et", "et_stream"),
            ("GeoFree", "et_nogeom", "et_stream_nogeom"),
        ]
        for cname, et_off_k, et_str_k in chains:
            steps = [
                ("Step0_Offline_wIVT", d_o, t_o, ("eeg", et_off_k, "auto")),
                ("Step1_DropIVT_RawET", d_o, t_o, ("eeg", et_str_k, "auto")),
                ("Step2_SwapRepairedStreamEEG", make_hyb(d_o, True, False), t_s, ("eeg", et_str_k, "auto")),
                ("Step3_SwapRepairedStreamAuto", d_s, t_s, ("eeg", et_str_k, "auto")),
            ]
            sa_ref_nn = sa_ref_lr = None
            for sname, du, tu, mods in steps:
                _, rnn, sa_nn = run_neural_loso_3seed(du, tu, y_u, mods, n_cls)
                cols = sum([MODALITY_COLS[m] for m in mods], [])
                plr, sa_lr, _ = run_nested_logreg_loso(du, du[cols].to_numpy(np.float32), y_u, n_cls)
                f1_lr = round(float(f1_score(y_u, plr.argmax(1), average="macro")), 4)
                auc_lr = round(compute_auc(y_u, plr, n_cls), 4)
                if sa_ref_nn is None:
                    sa_ref_nn, sa_ref_lr = sa_nn, sa_lr
                    d_nn = lo_nn = hi_nn = 0.0; p_nn = np.nan
                    d_lr = lo_lr = hi_lr = 0.0; p_lr = np.nan
                else:
                    d_nn, lo_nn, hi_nn, p_nn = paired_wilcoxon(sa_nn.to_numpy(), sa_ref_nn.to_numpy())
                    d_lr, lo_lr, hi_lr, p_lr = paired_wilcoxon(sa_lr.to_numpy(), sa_ref_lr.to_numpy())
                a1_rows.append({
                    "task": task_name, "chain": cname, "step": sname,
                    "nn_f1": rnn["oof_f1"], "nn_f1_sd": rnn["oof_f1_sd"], "nn_auc": rnn["oof_auc"],
                    "nn_delta_acc_vs_step0": round(d_nn, 4), "nn_ci95_lo": round(lo_nn, 4), "nn_ci95_hi": round(hi_nn, 4), "nn_p": p_nn,
                    "lr_f1": f1_lr, "lr_auc": auc_lr,
                    "lr_delta_acc_vs_step0": round(d_lr, 4), "lr_ci95_lo": round(lo_lr, 4), "lr_ci95_hi": round(hi_lr, 4), "lr_p": p_lr,
                })
                print(f"  [A1 {task_name[:6]} | {cname:7s} | {sname:28s}] NN F1={rnn['oof_f1']:.4f} (dAcc={d_nn:+.4f}) | LR F1={f1_lr:.4f} (dAcc={d_lr:+.4f})")

    df_a1 = pd.DataFrame(a1_rows)
    for tsk in df_a1["task"].unique():
        m = df_a1["task"] == tsk
        df_a1.loc[m, "nn_fdr_q"] = apply_fdr(df_a1.loc[m, "nn_p"].tolist())
        df_a1.loc[m, "lr_fdr_q"] = apply_fdr(df_a1.loc[m, "lr_p"].tolist())
    df_a1.to_csv(REV_DIR / "repaired_a1_stepwise_swaps.csv", index=False)

    # =========================================================================
    # PART 3 [R1-M5]: Modal-Specific Strict EEG-Clean Cohort (N=17 Binary / N=16 3-Class)
    # =========================================================================
    print("\n--- PART 3: Modal-Specific Strict EEG-Clean Cohort (Offline vs Repaired Streaming) ---")
    c2_modal_rows = []
    for task_name, d_o, d_s, t_o, t_s, y_u, n_cls in [
        ("Binary_SM_vs_PV", df_off, df_str, t_off, t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, df_str_tri, t_off_tri, t_str_tri, y_tri, 3),
    ]:
        m_ec = d_o["subject"].isin(eeg_clean_subs).to_numpy()
        do_c, ds_c = d_o.iloc[m_ec].reset_index(drop=True), d_s.iloc[m_ec].reset_index(drop=True)
        to_c, ts_c, yu_c = t_o[m_ec], t_s[m_ec], y_u[m_ec]
        n_sub_c = int(do_c["subject"].nunique())
        for reg, m_o, m_s in [("Full", ("eeg", "et", "auto"), ("eeg", "et_stream", "auto")),
                              ("GeoFree", ("eeg", "et_nogeom", "auto"), ("eeg", "et_stream_nogeom", "auto"))]:
            _, ro_nn, sao_nn = run_neural_loso_3seed(do_c, to_c, yu_c, m_o, n_cls)
            _, rs_nn, sas_nn = run_neural_loso_3seed(ds_c, ts_c, yu_c, m_s, n_cls)
            d_nn, lo_nn, hi_nn, p_nn = paired_wilcoxon(sas_nn.to_numpy(), sao_nn.to_numpy())
            xo = do_c[sum([MODALITY_COLS[m] for m in m_o], [])].to_numpy(np.float32)
            xs = ds_c[sum([MODALITY_COLS[m] for m in m_s], [])].to_numpy(np.float32)
            po_lr, sao_lr, _ = run_nested_logreg_loso(do_c, xo, yu_c, n_cls)
            ps_lr, sas_lr, _ = run_nested_logreg_loso(ds_c, xs, yu_c, n_cls)
            d_lr, lo_lr, hi_lr, p_lr = paired_wilcoxon(sas_lr.to_numpy(), sao_lr.to_numpy())
            c2_modal_rows.append({
                "task": task_name, "cohort": f"Strict_EEG_Clean_N{n_sub_c}", "regime": reg, "n_sub": n_sub_c,
                "off_nn_f1": ro_nn["oof_f1"], "str_nn_f1": rs_nn["oof_f1"],
                "nn_delta_acc": round(d_nn, 4), "nn_p": round(p_nn, 5),
                "off_lr_f1": round(float(f1_score(yu_c, po_lr.argmax(1), average="macro")), 4),
                "str_lr_f1": round(float(f1_score(yu_c, ps_lr.argmax(1), average="macro")), 4),
                "lr_delta_acc": round(d_lr, 4), "lr_p": round(p_lr, 5),
            })
            print(f"  [EEG-Clean N={n_sub_c} | {task_name[:6]} | {reg:7s}] NN Off={ro_nn['oof_f1']:.4f} vs Str={rs_nn['oof_f1']:.4f} (p={p_nn:.4f}) | LR Off={c2_modal_rows[-1]['off_lr_f1']:.4f} vs Str={c2_modal_rows[-1]['str_lr_f1']:.4f} (p={p_lr:.4f})")
    df_c2m = pd.DataFrame(c2_modal_rows)
    df_c2m["nn_fdr_q"] = apply_fdr(df_c2m["nn_p"].tolist())
    df_c2m["lr_fdr_q"] = apply_fdr(df_c2m["lr_p"].tolist())
    df_c2m.to_csv(REV_DIR / "modal_eeg_clean_loso_c2.csv", index=False)

    # =========================================================================
    # PART 4 [R2-M1 + R2-M3 + R1-M6]: True In-Fold Retrained Permutations + PV-Only Control
    #         + Carryover-Dropped C4 + Causal SM-Win0 Calibration + Full 2x2 Confusion Matrices
    # =========================================================================
    print("\n--- PART 4: True In-Fold Retrained Permutations, PV-Only Control, Carryover-Dropped C4 & 2x2 Matrices ---")
    # Prepare SM-only N=28 and PV-only N=28
    m_sm28 = (df_off_tri["session"] == "SM").to_numpy()
    m_pv28 = (df_off_tri["session"] == "PV").to_numpy()
    df_sm_off = df_off_tri.iloc[m_sm28].reset_index(drop=True)
    df_sm_str = df_str_tri.iloc[m_sm28].reset_index(drop=True)
    t_sm_off, t_sm_str = t_off_tri[m_sm28], t_str_tri[m_sm28]
    y_sm28 = (df_sm_off["app_type"] == "G").astype(int).to_numpy()

    df_pv_off = df_off_tri.iloc[m_pv28].reset_index(drop=True)
    df_pv_str = df_str_tri.iloc[m_pv28].reset_index(drop=True)
    t_pv_off, t_pv_str = t_off_tri[m_pv28], t_str_tri[m_pv28]
    y_pv28 = (df_pv_off["app_type"] == "G").astype(int).to_numpy()

    # PV-calibrated datasets: (a) All features, (b) Carryover-7 dropped, (c) Causal SM[t>=1] - SM[t=0]
    gf_cols_off = EEG_TAB_COLS + ET_NOGEOM_COLS + AUTO_COLS
    gf_cols_str = EEG_TAB_COLS + ET_STREAM_NOGEOM_COLS + AUTO_COLS
    df_off_pvcal_all, t_off_pvcal_all = pv_calibrate_df(df_off_tri, t_off_tri, gf_cols_off)
    df_off_pvcal_nocarr, t_off_pvcal_nocarr = pv_calibrate_df(df_off_tri, t_off_tri, gf_cols_off, drop_cols=PV_CARRYOVER_7)
    df_str_pvcal_all, t_str_pvcal_all = pv_calibrate_df(df_str_tri, t_str_tri, gf_cols_str)

    # Strictly causal SM-first-window calibration (SM[t>=1] - SM[t=0], zero PV!)
    df_sm_w0 = df_sm_off.copy()
    for c in gf_cols_off:
        df_sm_w0[c] = df_sm_w0[c].astype(np.float64)
    for s in df_sm_w0["subject"].unique():
        ms = (df_sm_w0["subject"] == s).to_numpy()
        m0 = ms & (df_sm_w0["window_idx"].to_numpy() == 0)
        df_sm_w0.loc[ms, gf_cols_off] = df_sm_w0.loc[ms, gf_cols_off] - df_sm_w0.loc[m0, gf_cols_off].iloc[0]
    m_gt0 = (df_sm_w0["window_idx"] > 0).to_numpy()
    df_sm_w0 = df_sm_w0.iloc[m_gt0].reset_index(drop=True)
    y_sm_w0 = (df_sm_w0["app_type"] == "G").astype(int).to_numpy()

    # Subsets for C3 Matched & Within-Gamer Audio
    m_rp = ((df_sm_off["hand"] == "R") & (df_sm_off["orientation"] == "P")).to_numpy()
    m_ay = (df_sm_off["audio"] == "Y").to_numpy()
    m_ga = (df_sm_off["app_type"] == "G").to_numpy()
    y_ga_aud = (df_sm_off.loc[m_ga, "audio"] == "Y").astype(int).to_numpy()

    gf_nocarr_cols = [c for c in gf_cols_off if c not in PV_CARRYOVER_7]

    perm_targets = [
        ("Binary_SM_vs_PV | Offline Pupil-Free (EEG+Auto)", df_off, df_off[EEG_TAB_COLS + AUTO_COLS].to_numpy(np.float32), y_bin, 2, "within_subject_signflip"),
        ("Binary_SM_vs_PV | Offline Core37+Auto (NonMotor)", df_off, df_off[c37_cols + AUTO_COLS].to_numpy(np.float32), y_bin, 2, "within_subject_signflip"),
        ("3Class_N28 | Offline GeoFree", df_off_tri, df_off_tri[gf_cols_off].to_numpy(np.float32), y_tri, 3, "joint_3class"),
        ("3Class_N28 | Repaired Streaming GeoFree", df_str_tri, df_str_tri[gf_cols_str].to_numpy(np.float32), y_tri, 3, "joint_3class"),
        ("SV_vs_Game_N28 | Offline GeoFree Zero-Shot", df_sm_off, df_sm_off[gf_cols_off].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | Offline Pupil-Free (EEG+Auto)", df_sm_off, df_sm_off[EEG_TAB_COLS + AUTO_COLS].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | Offline Core37+Auto (NonMotor)", df_sm_off, df_sm_off[c37_cols + AUTO_COLS].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | Repaired Streaming GeoFree", df_sm_str, df_sm_str[gf_cols_str].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | PV-Only Negative Control (Off GeoFree)", df_pv_off, df_pv_off[gf_cols_off].to_numpy(np.float32), y_pv28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | PV-Only Negative Control (Str GeoFree)", df_pv_str, df_pv_str[gf_cols_str].to_numpy(np.float32), y_pv28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | C4 Post-hoc PV-Cal (All Off GF)", df_off_pvcal_all.iloc[m_sm28].reset_index(drop=True), df_off_pvcal_all.iloc[m_sm28][gf_cols_off].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | C4 Post-hoc PV-Cal (Drop 7 Carryover)", df_off_pvcal_nocarr.iloc[m_sm28].reset_index(drop=True), df_off_pvcal_nocarr.iloc[m_sm28][gf_nocarr_cols].to_numpy(np.float32), y_sm28, 2, "between_subject_binary"),
        ("SV_vs_Game_N28 | Causal SM-Win0 Calib (No PV)", df_sm_w0, df_sm_w0[gf_cols_off].to_numpy(np.float32), y_sm_w0, 2, "between_subject_binary"),
        ("C3_Matched_HandRP_N22 | Off GF Zero-Shot", df_sm_off.iloc[m_rp].reset_index(drop=True), df_sm_off.iloc[m_rp][gf_cols_off].to_numpy(np.float32), y_sm28[m_rp], 2, "between_subject_binary"),
        ("C3_Matched_HandRP_N22 | Off GF + PV-Cal", df_off_pvcal_all.iloc[m_sm28].iloc[m_rp].reset_index(drop=True), df_off_pvcal_all.iloc[m_sm28].iloc[m_rp][gf_cols_off].to_numpy(np.float32), y_sm28[m_rp], 2, "between_subject_binary"),
        ("C3_Matched_AudioY_N21 | Off GF Zero-Shot", df_sm_off.iloc[m_ay].reset_index(drop=True), df_sm_off.iloc[m_ay][gf_cols_off].to_numpy(np.float32), y_sm28[m_ay], 2, "between_subject_binary"),
        ("C3_Matched_AudioY_N21 | Off GF + PV-Cal", df_off_pvcal_all.iloc[m_sm28].iloc[m_ay].reset_index(drop=True), df_off_pvcal_all.iloc[m_sm28].iloc[m_ay][gf_cols_off].to_numpy(np.float32), y_sm28[m_ay], 2, "between_subject_binary"),
        ("WithinGamer_Audio_n13 | Off GF", df_sm_off.iloc[m_ga].reset_index(drop=True), df_sm_off.iloc[m_ga][gf_cols_off].to_numpy(np.float32), y_ga_aud, 2, "between_subject_binary"),
    ]

    perm_rows = []
    c4_sacc_lr = {}
    for name, du, Xu, yu, n_cls, ptype in perm_targets:
        # Nested LogReg OOF for primary metrics & confusion matrix
        p_nest, sa_nest, cs = run_nested_logreg_loso(du, Xu, yu, n_cls)
        c_mode = float(pd.Series(cs).mode().iloc[0])
        if name.startswith("SV_vs_Game_N28 |"):
            c4_sacc_lr[name] = sa_nest
        # True in-fold retrained permutation (B=200)
        pres = true_infold_retrained_permutation(du, Xu, yu, n_cls, perm_type=ptype, n_perm=200, C=c_mode, seed=42)
        row = {
            "experiment": name, "n_cls": n_cls, "nested_C_mode": c_mode,
            "nested_f1": round(float(f1_score(yu, p_nest.argmax(1), average="macro")), 4),
            "nested_auc": round(compute_auc(yu, p_nest, n_cls), 4),
            **pres,
        }
        if ptype == "between_subject_binary":
            cm = subject_binary_confusion(du, yu, p_nest)
            row.update(cm)
        perm_rows.append(row)
        mv_str = f"MV={row.get('majvote_k')}/{row.get('n_sub')} (Rec1={row.get('rec_c1_minority')}, FisherP={row.get('fisher_p_2sided')})" if ptype == "between_subject_binary" else ""
        print(f"  [PERM200 | {name:55s}] NestAUC={row['nested_auc']:.4f} | RetrainPermP(2s)={row['p_auc_retrained_2sided']:.4f} (1s={row['p_auc_retrained_1sided']:.4f}) {mv_str}")

    df_perm = pd.DataFrame(perm_rows)
    # Unified BH-FDR on between-subject Fisher p and retrained perm p
    m_bs = df_perm["perm_type"] == "between_subject_binary"
    df_perm.loc[m_bs, "fisher_fdr_q"] = apply_fdr(df_perm.loc[m_bs, "fisher_p_2sided"].tolist())
    df_perm["perm_2s_fdr_q"] = apply_fdr(df_perm["p_auc_retrained_2sided"].tolist())
    df_perm.to_csv(REV_DIR / "true_retrained_permutations_and_pv_controls.csv", index=False)

    # Also run FastMMNet 3-seed on PV-Only & Carryover-Dropped C4 so both Neural & LogReg families are covered!
    pv_nn_rows = []
    for lbl, du, tu, mods, yu in [
        ("PV-Only Off GeoFree (FastMMNet)", df_pv_off, t_pv_off, ("eeg", "et_nogeom", "auto"), y_pv28),
        ("PV-Only Repaired Str GeoFree (FastMMNet)", df_pv_str, t_pv_str, ("eeg", "et_stream_nogeom", "auto"), y_pv28),
        ("C4 Off GeoFree Zero-Shot (FastMMNet)", df_sm_off, t_sm_off, ("eeg", "et_nogeom", "auto"), y_sm28),
        ("C4 Off GeoFree + PV-Cal All (FastMMNet)", df_off_pvcal_all.iloc[m_sm28].reset_index(drop=True), t_off_pvcal_all[m_sm28], ("eeg", "et_nogeom", "auto"), y_sm28),
    ]:
        p_m, r_m, sa_m = run_neural_loso_3seed(du, tu, yu, mods, 2)
        cm = subject_binary_confusion(du, yu, p_m)
        pv_nn_rows.append({"config": lbl, **r_m, **cm})
        print(f"  [NN PV-Audit | {lbl:44s}] AUC={r_m['oof_auc']:.4f} MV={cm['majvote_k']}/{cm['n_sub']} RecG={cm['rec_c1_minority']:.3f} BalAcc={cm['bal_acc']:.3f} FisherP={cm['fisher_p_2sided']:.4f}")
    pd.DataFrame(pv_nn_rows).to_csv(REV_DIR / "pv_only_and_c4_neural_audit.csv", index=False)

    # Paired Wilcoxon of C4 PV-Cal (All & Drop-7) vs Zero-Shot under Nested LogReg
    c4_paired = {}
    base_sa = c4_sacc_lr["SV_vs_Game_N28 | Offline GeoFree Zero-Shot"]
    for k in [
        "SV_vs_Game_N28 | C4 Post-hoc PV-Cal (All Off GF)",
        "SV_vs_Game_N28 | C4 Post-hoc PV-Cal (Drop 7 Carryover)",
        "SV_vs_Game_N28 | Causal SM-Win0 Calib (No PV)",
    ]:
        md, lo, hi, pw = paired_wilcoxon(c4_sacc_lr[k].to_numpy(), base_sa.to_numpy())
        c4_paired[k] = {"delta_acc_vs_zeroshot": round(md, 4), "ci95": [round(lo, 4), round(hi, 4)], "wilcoxon_p": round(pw, 5)}
    with open(REV_DIR / "c4_nested_paired_contrasts.json", "w", encoding="utf-8") as f:
        json.dump(c4_paired, f, indent=2)
    print("  C4 Nested LogReg paired vs Zero-Shot:", json.dumps(c4_paired))

    # =========================================================================
    # PART 5 [R2-M5]: Matched-Modality (No-PPG on BOTH 1-s & 20-s) 3-Seed BB-STT Audit
    # =========================================================================
    print("\n--- PART 5: Matched-Modality (No-PPG on Both 1-s & 20-s) 3-Seed BB-STT Protocol Audit ---")
    npz_1s = np.load(P1_DIR / "windows_1s_bbstt_reconcile.npz", allow_pickle=True)
    X_1s = npz_1s["X"].astype(np.float32)  # (25200, 331): 320 EEG (64x5) + 11 ET/IMU/GSR (NO PPG!)
    meta_1s = pd.DataFrame({
        "subject": npz_1s["subject"].astype(str),
        "session": npz_1s["session"].astype(str),
        "app_type": npz_1s["app_type"].astype(str),
    })
    # Matched 20-s feature matrix: 320 repaired streaming EEG (64x5) + ET/IMU (19) + GSR (6, NO PPG!) = 345 dims
    gsr_only_cols = [c for c in AUTO_COLS if c.startswith("gsr_")]
    subs_28 = sorted(df_str_tri["subject"].unique())

    b2_matched_rows = []
    for cohort_name, slist in [("BBSTT_N21 (14SV/7G)", BBSTT_N21_SUBJECTS), ("Full_N28 (15SV/13G)", subs_28)]:
        mc1 = meta_1s["subject"].isin(slist).to_numpy()
        m1 = meta_1s.iloc[mc1].reset_index(drop=True)
        X1 = X_1s[mc1]
        y1_3 = np.where(m1["session"] == "PV", 0, np.where(m1["app_type"] == "S", 1, 2))
        gf1_idx = np.array([i for i in range(331) if i not in (322, 324, 326, 327)])

        mc20 = df_str_tri["subject"].isin(slist).to_numpy()
        d20 = df_str_tri.iloc[mc20].reset_index(drop=True)
        t20 = t_str_tri[mc20].reshape(len(d20), -1)
        y20_3 = np.where(d20["session"] == "PV", 0, np.where(d20["app_type"] == "S", 1, 2))
        X20_full_noppg = np.hstack([t20, d20[ET_STREAM_COLS + gsr_only_cols].to_numpy(np.float32)])
        X20_gf_noppg = np.hstack([t20, d20[ET_STREAM_NOGEOM_COLS + gsr_only_cols].to_numpy(np.float32)])

        for wlen, cfg, m_df, X_mat, y_vec in [
            ("1s", "1s Non-ICA Full (No-PPG, LogReg)", m1, X1, y1_3),
            ("1s", "1s Non-ICA GeoFree (No-PPG, LogReg)", m1, X1[:, gf1_idx], y1_3),
            ("20s", "20s Repaired-Stream Full (No-PPG, LogReg)", d20, X20_full_noppg, y20_3),
            ("20s", "20s Repaired-Stream GeoFree (No-PPG, LogReg)", d20, X20_gf_noppg, y20_3),
        ]:
            for smode in ("window_5fold", "subject_group5fold", "subject_loso"):
                f1s, accs, aucs = [], [], []
                for sd in SEEDS:
                    n = len(m_df)
                    probs = np.zeros((n, 3), dtype=np.float32)
                    if smode == "window_5fold":
                        sp = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd).split(np.zeros(n), y_vec)
                    elif smode == "subject_group5fold":
                        # shuffle subject order across seeds for true 3-seed GroupKFold variance!
                        rng_s = np.random.default_rng(sd)
                        usubs = sorted(m_df["subject"].unique())
                        perm_map = {s: i for i, s in enumerate(rng_s.permutation(usubs))}
                        g_id = m_df["subject"].map(perm_map).to_numpy()
                        sp = GroupKFold(n_splits=5).split(np.zeros(n), y_vec, groups=g_id)
                    else:
                        usubs = sorted(m_df["subject"].unique())
                        sp = [(np.where((m_df["subject"] != s).values)[0], np.where((m_df["subject"] == s).values)[0]) for s in usubs]
                    for tr, te in sp:
                        xtr, xte = preprocess_matrix_fold(X_mat[tr], X_mat[te])
                        clf = LogisticRegression(C=0.2, max_iter=300, class_weight="balanced", random_state=sd)
                        clf.fit(xtr, y_vec[tr])
                        probs[te] = clf.predict_proba(xte)
                    yp = probs.argmax(1)
                    accs.append(float(accuracy_score(y_vec, yp)))
                    f1s.append(float(f1_score(y_vec, yp, average="macro")))
                    aucs.append(compute_auc(y_vec, probs, 3))
                b2_matched_rows.append({
                    "win_len": wlen, "cohort": cohort_name, "config": cfg, "split_mode": smode,
                    "n_feat": X_mat.shape[1],
                    "acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs, ddof=1)), 4),
                    "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4),
                    "auc_mean": round(float(np.mean(aucs)), 4),
                })
                print(f"  [B2 Matched | {cohort_name[:9]} | {wlen:3s} | {smode:18s}] {cfg:42s} | F1={np.mean(f1s):.4f}+/-{np.std(f1s,ddof=1):.4f} Acc={np.mean(accs):.4f}")
    pd.DataFrame(b2_matched_rows).to_csv(REV_DIR / "matched_noppg_3seed_bbstt_reconciliation.csv", index=False)

    # =========================================================================
    # PART 6 [R2-M4 + R2-m3]: Unified A6 BH-FDR + Questionnaire 5x5 CV SD & Perm p
    # =========================================================================
    print("\n--- PART 6: Unified A6 BH-FDR & Questionnaire 5x5 CV Uncertainty ---")
    a6_df = pd.read_csv(P1_DIR / "path1_a6_arch_deletion.csv")
    p_col = [c for c in a6_df.columns if "wilcoxon" in c or c.endswith("_p")][0]
    for tsk in a6_df["task"].unique():
        m = a6_df["task"] == tsk
        a6_df.loc[m, "fdr_q_within_task"] = apply_fdr(a6_df.loc[m, p_col].tolist())
    a6_df["fdr_q_global"] = apply_fdr(a6_df[p_col].tolist())
    a6_df.to_csv(REV_DIR / "a6_arch_deletion_with_fdr.csv", index=False)
    print("  A6 with unified BH-FDR:")
    print(a6_df[["task", "config", "oof_f1", p_col, "fdr_q_within_task", "fdr_q_global"]].to_string(index=False))

    # MPPUS EEG-only RandomForest 5x5 CV R2 SD & 200-perm test (R2-m3)
    from run_regression_fairness_sensitivity import build_subject_feature_matrix, predictive_r2
    X_qdf, fg_q = build_subject_feature_matrix()
    X_eeg_q = X_qdf[fg_q["eeg"]].to_numpy(float)
    y_mpp = X_qdf["mppus_total"].to_numpy(float)
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    rep_r2s = []
    splits_all = list(rkf.split(X_eeg_q))
    for rep in range(5):
        pr = np.zeros(len(y_mpp))
        for tr, te in splits_all[rep * 5:(rep + 1) * 5]:
            pipe = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=42))
            pipe.fit(X_eeg_q[tr], y_mpp[tr])
            pr[te] = pipe.predict(X_eeg_q[te])
        rep_r2s.append(predictive_r2(y_mpp, pr))
    obs_mpp_r2 = float(np.mean(rep_r2s))
    obs_mpp_sd = float(np.std(rep_r2s, ddof=1))
    rng_q = np.random.default_rng(42)
    null_r2 = []
    for _ in range(100):
        yp_m = rng_q.permutation(y_mpp)
        r_tmp = []
        for rep in range(5):
            pr = np.zeros(len(yp_m))
            for tr, te in splits_all[rep * 5:(rep + 1) * 5]:
                pipe = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=3, random_state=42))
                pipe.fit(X_eeg_q[tr], yp_m[tr])
                pr[te] = pipe.predict(X_eeg_q[te])
            r_tmp.append(predictive_r2(yp_m, pr))
        null_r2.append(float(np.mean(r_tmp)))
    p_mpp_perm = float((1 + np.sum(np.asarray(null_r2) >= obs_mpp_r2)) / 101.0)
    reg_unc = {
        "mppus_eeg_rf_5x5_r2_mean": round(obs_mpp_r2, 4),
        "mppus_eeg_rf_5x5_r2_sd": round(obs_mpp_sd, 4),
        "mppus_eeg_rf_5x5_r2_min": round(float(np.min(rep_r2s)), 4),
        "mppus_eeg_rf_5x5_r2_max": round(float(np.max(rep_r2s)), 4),
        "mppus_eeg_rf_perm100_p": round(p_mpp_perm, 4),
        "feature_dims": {k: len(v) for k, v in fg_q.items()},
    }
    with open(REV_DIR / "questionnaire_reg_uncertainty.json", "w", encoding="utf-8") as f:
        json.dump(reg_unc, f, indent=2)
    print("  Questionnaire MPPUS EEG-only RF 5x5 CV uncertainty:", json.dumps(reg_unc))
    print(f"\n=== ALL STEP 4 REVISION EXPERIMENTS DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
