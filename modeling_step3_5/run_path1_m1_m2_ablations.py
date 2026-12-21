"""Path 1 — Milestones M1 & M2 MUST-RUN Ablations (R001–R008) on ds007537 (RTX 5060 GPU).

Executes all 8 decisive reviewer-driven ablations from refine-logs/EXPERIMENT_PLAN.md:
  - R001 (A1): 2x2 Factorial Offline-vs-Streaming modality swaps (isolates EEG vs ET vs Auto)
  - R002 (A3): BB-STT DepthZ-only + Strictly Screen-Invariant (EEG+Pupil+Auto) + 1,000-perm test
  - R003 (B1): Classical baselines (LogReg, RF, HistGB) on GeoFree, Streaming, Screen-Invariant & SV-vs-Game
  - R004 (A5): Order-drift classification controls (Late-SM vs PV 1:1 & negative control Early-SM vs Late-SM)
  - R005 (A2): Artifact-channel (frontal EOG + temporal EMG) & Delta/Gamma band masking on Streaming EEG
  - R006 (A4): Dedicated binary SV-vs-Game LOSO (Offline/Streaming/GeoFree/Cortical) + Within-Gamer confound decoding
  - R007 (A6): Architecture deletion (EEG-Tab-Only, EEG-64x5-Only, EEG+ET_NoGeom, BB-STT EEG-Queried CrossAttn)
  - R008 (B3): 3-seed (42-44) OOF INT8 fidelity + 150-window (30 subj x 5 win) cross-subject streaming timing

Strictly zero data leakage: FoldPreprocessor fit on training subjects only, seed before model init.
"""
import copy
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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
    ET_IMU_COLS,
    ET_STREAM_COLS,
    FastMMNet,
    FoldPreprocessor,
    MODALITY_COLS,
    prepare_dataframe,
    seed_everything,
)
from build_streaming_dataset_and_timing import (
    extract_streaming_eeg,
    extract_streaming_et_imu,
    extract_streaming_ppg_gsr,
    read_bids_tsv_gz,
    split_consecutive,
)

SEEDS = (42, 43, 44)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Frontal EOG-sensitive & temporal EMG-sensitive electrodes (19 peripheral channels)
EOG_EMG_CHANNELS = {
    "Fp1", "Fp2", "AF7", "AF8", "AF3", "AF4", "AFz",
    "F7", "F8", "FT9", "FT10", "T7", "T8", "TP9", "TP10", "FT7", "FT8", "TP7", "TP8",
}


def compute_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def bootstrap_ci(vals: np.ndarray, n_boot: int = 3000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    diff = a - b
    mean_diff = float(diff.mean())
    lo, hi = bootstrap_ci(diff)
    if np.allclose(diff, 0.0):
        return mean_diff, lo, hi, 1.0
    p = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return mean_diff, lo, hi, p


def train_fold_neural(
    df_tr: pd.DataFrame,
    t_tr: np.ndarray,
    y_tr: np.ndarray,
    df_te: pd.DataFrame,
    t_te: np.ndarray,
    modalities: tuple[str, ...],
    fusion_mode: str,
    n_classes: int,
    seed: int,
    epochs: int = 55,
    lr: float = 3e-3,
    d_model: int = 48,
    dropout: float = 0.30,
    use_eeg_spatial: bool = True,
    use_eeg_tab: bool = True,
    return_int8_probs: bool = False,
):
    prep = FoldPreprocessor(modalities).fit(df_tr, t_tr)
    x_tr_d, e_tr = prep.transform(df_tr, t_tr)
    x_te_d, e_te = prep.transform(df_te, t_te)

    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    w_cls = len(y_tr) / (n_classes * np.maximum(counts, 1.0))

    seed_everything(seed)
    model = FastMMNet(
        modalities,
        n_classes=n_classes,
        fusion_mode=fusion_mode,
        d_model=d_model,
        dropout=dropout,
        use_eeg_spatial=use_eeg_spatial,
        use_eeg_tab=use_eeg_tab,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w_cls, device=DEVICE), label_smoothing=0.05)

    x_tr_t = {m: torch.tensor(x_tr_d[m], device=DEVICE) for m in modalities}
    e_tr_t = torch.tensor(e_tr, device=DEVICE)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    x_te_t = {m: torch.tensor(x_te_d[m], device=DEVICE) for m in modalities}
    e_te_t = torch.tensor(e_te, device=DEVICE)

    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr_t, e_tr_t)
        loss = loss_fn(logits, y_tr_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x_te_t, e_te_t), dim=-1).cpu().numpy()

    if not return_int8_probs:
        return probs

    # Strictly OOF dynamic INT8 on CPU
    m_cpu = copy.deepcopy(model).cpu().eval()
    m_i8 = torch.ao.quantization.quantize_dynamic(m_cpu, {nn.Linear}, dtype=torch.qint8)
    x_te_cpu = {m: torch.tensor(x_te_d[m]) for m in modalities}
    e_te_cpu = torch.tensor(e_te)
    with torch.no_grad():
        p_fp32_cpu = torch.softmax(m_cpu(x_te_cpu, e_te_cpu), dim=-1).numpy()
        p_i8_cpu = torch.softmax(m_i8(x_te_cpu, e_te_cpu), dim=-1).numpy()
    return probs, p_fp32_cpu, p_i8_cpu


def run_neural_loso(
    df: pd.DataFrame,
    eeg_t: np.ndarray,
    y: np.ndarray,
    modalities: tuple[str, ...],
    fusion_mode: str = "mid_concat",
    n_classes: int = 2,
    seeds: tuple[int, ...] = SEEDS,
    use_eeg_spatial: bool = True,
    use_eeg_tab: bool = True,
    collect_int8: bool = False,
) -> dict:
    subjects = sorted(df["subject"].unique())
    n = len(df)
    all_probs = np.zeros((len(seeds), n, n_classes), dtype=np.float32)
    int8_probs = np.zeros((len(seeds), n, n_classes), dtype=np.float32) if collect_int8 else None
    fp32_probs = np.zeros((len(seeds), n, n_classes), dtype=np.float32) if collect_int8 else None

    seed_accs, seed_f1s, seed_aucs = [], [], []
    subj_accs_per_seed = np.zeros((len(seeds), len(subjects)), dtype=np.float64)

    for si, seed in enumerate(seeds):
        for ui, sub in enumerate(subjects):
            te_m = (df["subject"] == sub).to_numpy()
            tr_m = ~te_m
            res = train_fold_neural(
                df.iloc[tr_m], eeg_t[tr_m], y[tr_m],
                df.iloc[te_m], eeg_t[te_m],
                modalities=modalities,
                fusion_mode=fusion_mode,
                n_classes=n_classes,
                seed=seed,
                use_eeg_spatial=use_eeg_spatial,
                use_eeg_tab=use_eeg_tab,
                return_int8_probs=collect_int8,
            )
            if collect_int8:
                p, p_fp, p_i8 = res
                all_probs[si, te_m] = p
                fp32_probs[si, te_m] = p_fp
                int8_probs[si, te_m] = p_i8
            else:
                all_probs[si, te_m] = res
            subj_accs_per_seed[si, ui] = accuracy_score(y[te_m], all_probs[si, te_m].argmax(axis=1))

        yp = all_probs[si].argmax(axis=1)
        seed_accs.append(accuracy_score(y, yp))
        seed_f1s.append(f1_score(y, yp, average="macro"))
        seed_aucs.append(compute_auc(y, all_probs[si], n_classes))

    ens_probs = all_probs.mean(axis=0)
    ens_pred = ens_probs.argmax(axis=1)
    subj_acc_mean_vec = subj_accs_per_seed.mean(axis=0)
    ci_lo, ci_hi = bootstrap_ci(subj_acc_mean_vec)

    out = {
        "oof_acc": float(np.mean(seed_accs)),
        "oof_acc_sd": float(np.std(seed_accs, ddof=1)) if len(seeds) > 1 else 0.0,
        "oof_f1": float(np.mean(seed_f1s)),
        "oof_f1_sd": float(np.std(seed_f1s, ddof=1)) if len(seeds) > 1 else 0.0,
        "oof_auc": float(np.mean(seed_aucs)),
        "oof_auc_sd": float(np.std(seed_aucs, ddof=1)) if len(seeds) > 1 else 0.0,
        "ens_f1": float(f1_score(y, ens_pred, average="macro")),
        "ens_auc": compute_auc(y, ens_probs, n_classes),
        "subj_acc_mean": float(subj_acc_mean_vec.mean()),
        "subj_acc_sd": float(subj_acc_mean_vec.std(ddof=1)),
        "subj_acc_median": float(np.median(subj_acc_mean_vec)),
        "subj_ci95_lo": ci_lo,
        "subj_ci95_hi": ci_hi,
        "subj_acc_vec": subj_acc_mean_vec,
        "ens_probs": ens_probs,
        "subjects": subjects,
    }
    if collect_int8:
        out["all_fp32_probs"] = fp32_probs
        out["all_int8_probs"] = int8_probs
    return out


def run_classical_loso(
    df: pd.DataFrame,
    y: np.ndarray,
    modalities: tuple[str, ...],
    model_name: str,
    n_classes: int = 2,
) -> dict:
    subjects = sorted(df["subject"].unique())
    n = len(df)
    probs = np.zeros((n, n_classes), dtype=np.float32)
    dummy_t = np.zeros((n, 64, 5), dtype=np.float32)
    subj_accs = np.zeros(len(subjects), dtype=np.float64)

    for ui, sub in enumerate(subjects):
        te_m = (df["subject"] == sub).to_numpy()
        tr_m = ~te_m
        prep = FoldPreprocessor(modalities).fit(df.iloc[tr_m], dummy_t[tr_m])
        x_tr_d, _ = prep.transform(df.iloc[tr_m], dummy_t[tr_m])
        x_te_d, _ = prep.transform(df.iloc[te_m], dummy_t[te_m])
        X_tr = np.hstack([x_tr_d[m] for m in modalities])
        X_te = np.hstack([x_te_d[m] for m in modalities])

        if model_name == "LogReg":
            clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=42)
        elif model_name == "RandomForest":
            clf = RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1)
        elif model_name == "HistGB":
            clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=42)
        else:
            raise ValueError(model_name)

        clf.fit(X_tr, y[tr_m])
        p = clf.predict_proba(X_te)
        # Align probability columns if a training fold somehow lacked a class
        if p.shape[1] == n_classes:
            probs[te_m] = p
        else:
            for ci, c_val in enumerate(clf.classes_):
                probs[te_m, int(c_val)] = p[:, ci]
        subj_accs[ui] = accuracy_score(y[te_m], probs[te_m].argmax(axis=1))

    yp = probs.argmax(axis=1)
    ci_lo, ci_hi = bootstrap_ci(subj_accs)
    return {
        "oof_acc": float(accuracy_score(y, yp)),
        "oof_acc_sd": 0.0,
        "oof_f1": float(f1_score(y, yp, average="macro")),
        "oof_f1_sd": 0.0,
        "oof_auc": compute_auc(y, probs, n_classes),
        "oof_auc_sd": 0.0,
        "ens_f1": float(f1_score(y, yp, average="macro")),
        "ens_auc": compute_auc(y, probs, n_classes),
        "subj_acc_mean": float(subj_accs.mean()),
        "subj_acc_sd": float(subj_accs.std(ddof=1)),
        "subj_acc_median": float(np.median(subj_accs)),
        "subj_ci95_lo": ci_lo,
        "subj_ci95_hi": ci_hi,
        "subj_acc_vec": subj_accs,
        "ens_probs": probs,
        "subjects": subjects,
    }


def subject_label_permutation_p(
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """Subject-level permutation test respecting within-subject block structure.
    For Binary SM vs PV (within-subject condition), randomly flip SM/PV labels per subject (sign-flip test).
    For between-subject tasks (SV vs Game, 3-class active labels), randomly permute subject-level app labels.
    """
    rng = np.random.default_rng(seed)
    obs_f1 = float(f1_score(y_true, probs.argmax(axis=1), average="macro"))
    obs_auc = compute_auc(y_true, probs, n_classes)
    subjects = sorted(df["subject"].unique())
    sub_arr = df["subject"].to_numpy()
    sub_indices = [np.where(sub_arr == s)[0] for s in subjects]

    # Determine whether labels vary within subject (SM vs PV) or are constant per subject (SV vs Game)
    within_varies = any(len(np.unique(y_true[idx])) > 1 for idx in sub_indices)
    null_f1 = np.zeros(n_perm, dtype=np.float64)
    null_auc = np.zeros(n_perm, dtype=np.float64)

    for b in range(n_perm):
        y_perm = y_true.copy()
        if n_classes == 2 and within_varies:
            # Randomly swap class 0 and 1 within each subject independently
            flips = rng.integers(0, 2, size=len(subjects))
            for idx, fl in zip(sub_indices, flips):
                if fl == 1:
                    y_perm[idx] = 1 - y_perm[idx]
        elif n_classes == 2 and not within_varies:
            # Permute subject-level labels across subjects
            sub_y = np.array([y_true[idx[0]] for idx in sub_indices])
            perm_sub_y = rng.permutation(sub_y)
            for idx, py in zip(sub_indices, perm_sub_y):
                y_perm[idx] = py
        else:
            # 3-class block-preserving permutation: permute subject-level active label (1 vs 2) across subjects
            # and apply a random circular block shift within each subject so contiguous SM (30) / PV (15) autocorrelation is preserved.
            active_labels = np.array([int(y_true[idx][y_true[idx] > 0][0]) for idx in sub_indices])
            perm_act = rng.permutation(active_labels)
            for idx, pa in zip(sub_indices, perm_act):
                blk = y_true[idx].copy()
                blk[blk > 0] = pa
                shift = int(rng.integers(0, len(blk)))
                y_perm[idx] = np.roll(blk, shift)

        null_f1[b] = f1_score(y_perm, probs.argmax(axis=1), average="macro")
        null_auc[b] = compute_auc(y_perm, probs, n_classes)

    p_f1 = float((np.sum(null_f1 >= obs_f1) + 1) / (n_perm + 1))
    p_auc = float((np.sum(null_auc >= obs_auc) + 1) / (n_perm + 1))
    return {
        "obs_f1": obs_f1,
        "null_f1_mean": float(null_f1.mean()),
        "perm_p_f1": p_f1,
        "obs_auc": obs_auc,
        "null_auc_mean": float(null_auc.mean()),
        "perm_p_auc": p_auc,
    }


def make_hybrid_df(df_off: pd.DataFrame, df_str: pd.DataFrame, eeg_src: str, et_src: str, auto_src: str) -> pd.DataFrame:
    out = df_off.copy()
    if eeg_src == "stream":
        for c in EEG_TAB_COLS:
            out[c] = df_str[c].values
    if et_src == "stream":
        for c in ET_STREAM_COLS:
            out[c] = df_str[c].values
    if auto_src == "stream":
        for c in AUTO_COLS:
            out[c] = df_str[c].values
    return out


def eval_participant_majvote_binary(df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Independent participant-level majority vote for binary between-subject task (e.g., SV vs Game, or Within-Gamer).
    Reports exact two-sided 2x2 Fisher exact test (valid for imbalanced classes), Balanced Accuracy, and binomial test vs 0.5.
    """
    subjects = sorted(df["subject"].unique())
    yt_sub, yp_sub, sub_accs = [], [], []
    for sub in subjects:
        m = (df["subject"] == sub).to_numpy()
        yt = int(y_true[m][0])
        yp_mean = int(probs[m, 1].mean() >= 0.5)
        yt_sub.append(yt)
        yp_sub.append(yp_mean)
        sub_accs.append(float(accuracy_score(y_true[m], probs[m].argmax(axis=1))))
    yt_arr = np.asarray(yt_sub, dtype=int)
    yp_arr = np.asarray(yp_sub, dtype=int)
    n_sub = len(subjects)
    correct = int((yt_arr == yp_arr).sum())
    tn = int(((yt_arr == 0) & (yp_arr == 0)).sum())
    fp = int(((yt_arr == 0) & (yp_arr == 1)).sum())
    fn = int(((yt_arr == 1) & (yp_arr == 0)).sum())
    tp = int(((yt_arr == 1) & (yp_arr == 1)).sum())
    p_fisher = float(stats.fisher_exact([[tn, fp], [fn, tp]], alternative="two-sided").pvalue)
    rec0 = tn / max(tn + fp, 1)
    rec1 = tp / max(tp + fn, 1)
    bal_acc = 0.5 * (rec0 + rec1)
    p_binom = float(stats.binomtest(correct, n_sub, 0.5, alternative="two-sided").pvalue)
    return {
        "n_subjects": n_sub,
        "majvote_k": correct,
        "majvote_acc": correct / n_sub,
        "majvote_bal_acc": bal_acc,
        "majvote_fisher_p": p_fisher,
        "majvote_binom_p": p_binom,
        "subj_acc_vec": np.asarray(sub_accs, dtype=np.float64),
        "mean_subj_win_acc": float(np.mean(sub_accs)),
        "n_below_50pct": int(sum(a < 0.5 for a in sub_accs)),
    }


def run_150_window_timing(df_off: pd.DataFrame) -> dict:
    """R008 part 2: Measure real causal streaming extraction latency across 30 subjects x 5 windows = 150 diverse windows."""
    print("\n=== R008-B: Measuring 150-Window (30 Subjects x 5 Windows) Real Streaming Latency ===")
    t_eeg, t_et, t_auto, t_seq, t_par = [], [], [], [], []
    et_valid_flags = []
    ONE_SEC_LO, ONE_SEC_HI = 0.95, 1.05

    subjects = sorted(df_off["subject"].unique())
    for sub in subjects:
        sub_dir = BIDS_ROOT / sub
        raw = mne.io.read_raw_brainvision(sub_dir / "eeg" / f"{sub}_task-phoneuse_eeg.vhdr", preload=True, verbose=False)
        ch_names_all = list(raw.ch_names)
        eeg_idx = [i for i, c in enumerate(ch_names_all) if c not in ("PPG", "GSR")]
        ch_names = [ch_names_all[i] for i in eeg_idx]
        all_data = raw.get_data()
        eeg_data = all_data[eeg_idx]
        ppg_data = all_data[ch_names_all.index("PPG")] if "PPG" in ch_names_all else np.zeros(raw.n_times)
        gsr_data = all_data[ch_names_all.index("GSR")] if "GSR" in ch_names_all else np.zeros(raw.n_times)
        sfreq = float(raw.info["sfreq"])

        # Anchor SM start from EEG events & ET TTL
        ev_df = pd.read_csv(sub_dir / "eeg" / f"{sub}_task-phoneuse_events.tsv", sep="\t")
        s12 = ev_df[ev_df["trial_type"].astype(str).str.strip().str.contains(r"S\s*12$", regex=True, na=False)].drop_duplicates(subset=["sample"]).sort_values("sample")
        sm_samples = s12["sample"].to_numpy(dtype=int)

        beh = sub_dir / "beh"
        cyc = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
        imu = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
        pe = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")
        et_cols = ["timestamp", "x_coordinate", "y_coordinate", "gaze_status", "gaze3d_z", "pupil_size_left", "pupil_size_right"]
        imu_cols = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
        for c in et_cols:
            cyc[c] = pd.to_numeric(cyc[c], errors="coerce")
        for c in ["timestamp"] + imu_cols:
            imu[c] = pd.to_numeric(imu[c], errors="coerce")
        ttl_in = pe[(pe["direction"].astype(str) == "in") & (pd.to_numeric(pe["value"], errors="coerce") == 1.0)]
        ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
        t0_us = float(np.nanmin([cyc["timestamp"].min(), imu["timestamp"].min(), ts_us.min()]))
        ts_us = ts_us[(ts_us - t0_us) / 1e6 > 1.0]
        t_s = (ts_us - t0_us) / 1e6
        clusters = split_consecutive(np.where((np.diff(t_s) >= ONE_SEC_LO) & (np.diff(t_s) <= ONE_SEC_HI))[0])
        sm_t0_us = float(ts_us[clusters[0][-1] + 1])

        et_ts = cyc["timestamp"].to_numpy()
        imu_ts = imu["timestamp"].to_numpy()
        et_np = {c: cyc[c].to_numpy() for c in et_cols}
        imu_np = {c: imu[c].to_numpy() for c in imu_cols}

        sub_rows = df_off[(df_off["subject"] == sub) & (df_off["session"] == "SM")].reset_index(drop=True)
        # Pick 5 evenly spaced SM windows: 0, 7, 14, 21, 28
        for w_idx in (0, 7, 14, 21, 28):
            if w_idx >= len(sm_samples):
                continue
            s0 = int(sm_samples[w_idx])
            s1 = min(s0 + int(20.0 * sfreq), eeg_data.shape[1])
            e_sl = eeg_data[:, s0:s1]
            p_sl = ppg_data[s0:s1]
            g_sl = gsr_data[s0:s1]
            a_us = sm_t0_us + w_idx * 20.0e6
            b_us = a_us + 20.0e6
            em = (et_ts >= a_us) & (et_ts < b_us)
            im = (imu_ts >= a_us) & (imu_ts < b_us)
            c_sl = {k: v[em] for k, v in et_np.items()}
            i_sl = {k: v[im] for k, v in imu_np.items()}
            et_valid_flags.append(float(sub_rows.loc[w_idx, "et_valid_pct"]) < 70.0)

            t0 = time.perf_counter()
            extract_streaming_eeg(e_sl, sfreq, ch_names)
            t1 = time.perf_counter()
            extract_streaming_et_imu(c_sl, i_sl)
            t2 = time.perf_counter()
            extract_streaming_ppg_gsr(p_sl, g_sl, sfreq)
            t3 = time.perf_counter()

            t_eeg.append((t1 - t0) * 1000.0)
            t_et.append((t2 - t1) * 1000.0)
            t_auto.append((t3 - t2) * 1000.0)
            t_seq.append((t3 - t0) * 1000.0)

            tp0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as ex:
                f1 = ex.submit(extract_streaming_eeg, e_sl, sfreq, ch_names)
                f2 = ex.submit(extract_streaming_et_imu, c_sl, i_sl)
                f3 = ex.submit(extract_streaming_ppg_gsr, p_sl, g_sl, sfreq)
                _ = f1.result(), f2.result(), f3.result()
            t_par.append((time.perf_counter() - tp0) * 1000.0)

    def summ(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "n": int(len(a)),
            "mean_ms": round(float(a.mean()), 2),
            "sd_ms": round(float(a.std(ddof=1)), 2),
            "median_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "max_ms": round(float(a.max()), 2),
        }

    low_et = np.asarray(et_valid_flags, dtype=bool)
    res = {
        "n_windows": len(t_par),
        "n_subjects": len(subjects),
        "eeg_ms": summ(t_eeg),
        "et_imu_ms": summ(t_et),
        "ppg_gsr_ms": summ(t_auto),
        "sequential_ms": summ(t_seq),
        "threaded_parallel_ms": summ(t_par),
        "threaded_low_et_lt70_ms": summ(np.asarray(t_par)[low_et]) if low_et.any() else None,
        "threaded_normal_et_ms": summ(np.asarray(t_par)[~low_et]),
    }
    print(f"  150-Window Threaded Parallel: mean={res['threaded_parallel_ms']['mean_ms']}ms, "
          f"median={res['threaded_parallel_ms']['median_ms']}ms, p95={res['threaded_parallel_ms']['p95_ms']}ms, "
          f"max={res['threaded_parallel_ms']['max_ms']}ms")
    return res


def main():
    t_start = time.time()
    print(f"=== Path 1 M1+M2 Core Ablations (R001–R008) | Device: {DEVICE} ===")

    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    df_str = prepare_dataframe(pd.read_csv(STEP3_OUT / "windows_20s_streaming.csv"))
    off_npz = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=True)
    str_npz = np.load(STEP3_OUT / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=True)
    t_off = off_npz["eeg_64x5"].astype(np.float32)
    t_str = str_npz["eeg_64x5"].astype(np.float32)
    ch_names = [str(c) for c in str_npz["ch_names"]]

    # Verify strict 1-to-1 row alignment
    assert (df_off["subject"].values == df_str["subject"].values).all()
    assert (df_off["session"].values == df_str["session"].values).all()
    assert (df_off["window_idx"].values == df_str["window_idx"].values).all()

    # Load participant metadata for within-Gamer confound labels (hand, orientation, audio)
    part_df = pd.read_csv(BIDS_ROOT / "participants.tsv", sep="\t")
    part_map = part_df.set_index("participant_id")
    for col in ("hand", "orientation", "audio"):
        df_off[col] = df_off["subject"].map(part_map[col])
        df_str[col] = df_str["subject"].map(part_map[col])

    # Task masks & labels
    y_bin = (df_off["session"] == "SM").astype(int).to_numpy()
    m_tri = df_off["app_type"].isin(["S", "G"]).to_numpy()
    df_off_tri = df_off.iloc[m_tri].reset_index(drop=True)
    df_str_tri = df_str.iloc[m_tri].reset_index(drop=True)
    t_off_tri = t_off[m_tri]
    t_str_tri = t_str[m_tri]
    y_tri = np.where(df_off_tri["session"] == "PV", 0, np.where(df_off_tri["app_type"] == "S", 1, 2))

    # =========================================================================
    # R001 (A1): 2x2 Factorial Offline-vs-Streaming Modality Swaps
    # =========================================================================
    print("\n--- R001 (A1): 2x2 Factorial Offline-vs-Streaming Swaps ---")
    a1_rows = []
    a1_specs = [
        ("OffEEG + OffET + OffAuto (Offline Baseline)", "off", "off", "off", ("eeg", "et_stream", "auto")),
        ("StreamEEG + OffET + OffAuto", "stream", "off", "off", ("eeg", "et_stream", "auto")),
        ("OffEEG + StreamET + OffAuto", "off", "stream", "off", ("eeg", "et_stream", "auto")),
        ("OffEEG + OffET + StreamAuto", "off", "off", "stream", ("eeg", "et_stream", "auto")),
        ("StreamEEG + StreamET + StreamAuto (Full Stream)", "stream", "stream", "stream", ("eeg", "et_stream", "auto")),
        ("GeoFree: OffEEG + OffET_gf + OffAuto", "off", "off", "off", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree: StreamEEG + OffET_gf + OffAuto", "stream", "off", "off", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree: OffEEG + StreamET_gf + OffAuto", "off", "stream", "off", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree: OffEEG + OffET_gf + StreamAuto", "off", "off", "stream", ("eeg", "et_stream_nogeom", "auto")),
        ("GeoFree: Full Streaming GeoFree", "stream", "stream", "stream", ("eeg", "et_stream_nogeom", "auto")),
        ("Unimodal: Offline EEG only", "off", "off", "off", ("eeg",)),
        ("Unimodal: Streaming EEG only", "stream", "off", "off", ("eeg",)),
        ("Unimodal: Offline ET_NoGeom (no I-VT)", "off", "off", "off", ("et_stream_nogeom",)),
        ("Unimodal: Streaming ET_NoGeom", "off", "stream", "off", ("et_stream_nogeom",)),
    ]
    a1_vecs = {}
    for task_name, d_o, d_s, to_, ts_, y_t, n_cls in [
        ("Binary_SM_vs_PV", df_off, df_str, t_off, t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, df_str_tri, t_off_tri, t_str_tri, y_tri, 3),
    ]:
        for name, e_src, et_src, a_src, mods in a1_specs:
            hyb_df = make_hybrid_df(d_o, d_s, e_src, et_src, a_src)
            hyb_t = ts_ if e_src == "stream" else to_
            res = run_neural_loso(hyb_df, hyb_t, y_t, mods, "mid_concat", n_cls)
            a1_vecs[(task_name, name)] = res["subj_acc_vec"]
            base_key = (
                "GeoFree: OffEEG + OffET_gf + OffAuto" if name.startswith("GeoFree:")
                else ("Unimodal: Offline EEG only" if "EEG only" in name
                      else ("Unimodal: Offline ET_NoGeom (no I-VT)" if "ET_NoGeom" in name
                            else "OffEEG + OffET + OffAuto (Offline Baseline)"))
            )
            diff_m, ci_lo, ci_hi, p_w = paired_wilcoxon(res["subj_acc_vec"], a1_vecs[(task_name, base_key)])
            a1_rows.append({
                "task": task_name, "config": name, "eeg_src": e_src, "et_src": et_src, "auto_src": a_src,
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                "delta_acc_vs_off_base": round(diff_m, 4), "delta_ci95_lo": round(ci_lo, 4),
                "delta_ci95_hi": round(ci_hi, 4), "wilcoxon_p_vs_off": p_w,
            })
            print(f"  [A1 {task_name[:6]}] {name:48s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (dAcc={diff_m:+.4f}, p={p_w:.4g})")
    pd.DataFrame(a1_rows).to_csv(OUT_DIR / "path1_a1_factorial_swaps.csv", index=False)

    # =========================================================================
    # R002 (A3): DepthZ-Only + Strictly Screen-Invariant + 1,000-Perm Test
    # =========================================================================
    print("\n--- R002 (A3): DepthZ-Only, Strictly Screen-Invariant (EEG+Pupil+Auto) & 1,000-Perm ---")
    a3_rows = []
    a3_specs = [
        ("DepthZ-Only (BB-STT Geom, LogReg)", "classical", "LogReg", ("depthz_only",)),
        ("DepthZ-Only (BB-STT Geom, RF)", "classical", "RandomForest", ("depthz_only",)),
        ("Strictly Screen-Invariant (EEG+Pupil+Auto, Mid-Concat)", "neural", "mid_concat", ("eeg", "et_pupil_only", "auto")),
        ("Strictly Screen-Invariant (EEG+Pupil, Mid-Concat)", "neural", "mid_concat", ("eeg", "et_pupil_only")),
        ("Strictly Screen-Invariant (EEG+Pupil+Auto, LogReg)", "classical", "LogReg", ("eeg", "et_pupil_only", "auto")),
        ("GeoFree Physio (Mid-Concat, Reference)", "neural", "mid_concat", ("eeg", "et_nogeom", "auto")),
    ]
    for task_name, d_o, to_, y_t, n_cls in [
        ("Binary_SM_vs_PV", df_off, t_off, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, t_off_tri, y_tri, 3),
    ]:
        for name, kind, sub_m, mods in a3_specs:
            if kind == "classical":
                res = run_classical_loso(d_o, y_t, mods, sub_m, n_cls)
            else:
                res = run_neural_loso(d_o, to_, y_t, mods, sub_m, n_cls)
            perm = subject_label_permutation_p(d_o, y_t, res["ens_probs"], n_cls, n_perm=1000)
            a3_rows.append({
                "task": task_name, "config": name,
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                "subj_acc_mean": round(res["subj_acc_mean"], 4), "subj_acc_sd": round(res["subj_acc_sd"], 4),
                "ens_f1": round(res["ens_f1"], 4), "null_f1_mean": round(perm["null_f1_mean"], 4),
                "perm_p_f1": round(perm["perm_p_f1"], 5), "perm_p_auc": round(perm["perm_p_auc"], 5),
            })
            print(f"  [A3 {task_name[:6]}] {name:55s} | F1={res['oof_f1']:.4f} AUC={res['oof_auc']:.4f} (perm p={perm['perm_p_f1']:.4f})")
    pd.DataFrame(a3_rows).to_csv(OUT_DIR / "path1_a3_screen_invariant_and_perm.csv", index=False)

    # =========================================================================
    # R003 (B1): Classical Baselines on GeoFree & Streaming + Paired Tests
    # =========================================================================
    print("\n--- R003 (B1): Classical Baselines on GeoFree & Streaming ---")
    b1_rows = []
    b1_regimes = [
        ("Offline GeoFree", df_off, df_off_tri, t_off, t_off_tri, ("eeg", "et_nogeom", "auto")),
        ("Streaming Full", df_str, df_str_tri, t_str, t_str_tri, ("eeg", "et_stream", "auto")),
        ("Streaming GeoFree", df_str, df_str_tri, t_str, t_str_tri, ("eeg", "et_stream_nogeom", "auto")),
    ]
    for reg_name, d_b, d_t, tb, tt, mods in b1_regimes:
        for task_name, df_use, t_use, y_t, n_cls in [
            ("Binary_SM_vs_PV", d_b, tb, y_bin, 2),
            ("ThreeClass_PV_SV_Game", d_t, tt, y_tri, 3),
        ]:
            nn_res = run_neural_loso(df_use, t_use, y_t, mods, "mid_concat", n_cls)
            b1_rows.append({
                "regime": reg_name, "task": task_name, "model": "FastMMNet (Mid-Concat)",
                "oof_acc": round(nn_res["oof_acc"], 4), "oof_f1": round(nn_res["oof_f1"], 4),
                "oof_auc": round(nn_res["oof_auc"], 4), "diff_vs_nn": 0.0, "wilcoxon_p_vs_nn": 1.0,
            })
            for cm in ("LogReg", "RandomForest", "HistGB"):
                cr = run_classical_loso(df_use, y_t, mods, cm, n_cls)
                dm, _, _, pw = paired_wilcoxon(cr["subj_acc_vec"], nn_res["subj_acc_vec"])
                b1_rows.append({
                    "regime": reg_name, "task": task_name, "model": cm,
                    "oof_acc": round(cr["oof_acc"], 4), "oof_f1": round(cr["oof_f1"], 4),
                    "oof_auc": round(cr["oof_auc"], 4), "diff_vs_nn": round(dm, 4), "wilcoxon_p_vs_nn": pw,
                })
                print(f"  [B1 {reg_name:17s} | {task_name[:6]}] {cm:12s}: F1={cr['oof_f1']:.4f} AUC={cr['oof_auc']:.4f} (vs NN {nn_res['oof_f1']:.4f}, dAcc={dm:+.4f}, p={pw:.3g})")
    pd.DataFrame(b1_rows).to_csv(OUT_DIR / "path1_b1_classical_all_regimes.csv", index=False)

    # =========================================================================
    # R004 (A5): Order-Drift Classification Controls
    # =========================================================================
    print("\n--- R004 (A5): Order-Drift Controls (Late-SM vs PV 1:1 & Early-SM vs Late-SM) ---")
    a5_rows = []
    # Slice 1: Late-SM (win 15..29) vs PV (win 0..14) -> 1:1 balanced (900 windows, 30 subjects x 30)
    m_late_pv = ((df_off["session"] == "SM") & (df_off["window_idx"] >= 15)) | (df_off["session"] == "PV")
    df_lpv = df_off.iloc[m_late_pv.to_numpy()].reset_index(drop=True)
    t_lpv = t_off[m_late_pv.to_numpy()]
    y_lpv = (df_lpv["session"] == "SM").astype(int).to_numpy()

    # Slice 2: Negative Control Early-SM (win 0..14) vs Late-SM (win 15..29) -> 1:1 balanced (900 windows)
    m_sm_only = (df_off["session"] == "SM").to_numpy()
    df_el = df_off.iloc[m_sm_only].reset_index(drop=True)
    t_el = t_off[m_sm_only]
    y_el = (df_el["window_idx"] >= 15).astype(int).to_numpy()

    a5_configs = [
        ("Full Physio (Mid-Concat)", ("eeg", "et", "auto")),
        ("GeoFree Physio (Mid-Concat)", ("eeg", "et_nogeom", "auto")),
        ("Strictly Screen-Invariant (EEG+Pupil+Auto)", ("eeg", "et_pupil_only", "auto")),
        ("EEG only", ("eeg",)),
        ("PPG+GSR only", ("auto",)),
    ]
    for ctrl_name, d_c, t_c, y_c in [
        ("LateSM_vs_PV_1to1", df_lpv, t_lpv, y_lpv),
        ("NegCtrl_EarlySM_vs_LateSM", df_el, t_el, y_el),
    ]:
        for cname, mods in a5_configs:
            res = run_neural_loso(d_c, t_c, y_c, mods, "mid_concat", 2)
            perm = subject_label_permutation_p(d_c, y_c, res["ens_probs"], 2, n_perm=1000)
            a5_rows.append({
                "control_task": ctrl_name, "config": cname, "n_win": len(d_c),
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_auc": round(res["oof_auc"], 4), "perm_p_auc": round(perm["perm_p_auc"], 5),
            })
            print(f"  [A5 {ctrl_name:25s}] {cname:42s} | F1={res['oof_f1']:.4f} AUC={res['oof_auc']:.4f} (perm p={perm['perm_p_auc']:.4f})")
    pd.DataFrame(a5_rows).to_csv(OUT_DIR / "path1_a5_order_drift_controls.csv", index=False)

    # =========================================================================
    # R005 (A2): Artifact-Channel & Band-Masking Audit on Streaming EEG
    # =========================================================================
    print("\n--- R005 (A2): Artifact-Channel (EOG/EMG) & Delta/Gamma Band Masking on Streaming EEG ---")
    eog_emg_mask = np.array([c in EOG_EMG_CHANNELS for c in ch_names], dtype=bool)
    print(f"  Masking {int(eog_emg_mask.sum())}/64 peripheral EOG/EMG electrodes: {[c for c in ch_names if c in EOG_EMG_CHANNELS]}")

    t_str_no_ch = t_str.copy()
    t_str_no_ch[:, eog_emg_mask, :] = 0.0
    t_str_no_dg = t_str.copy()
    t_str_no_dg[:, :, [0, 4]] = 0.0  # Band 0=Delta, Band 4=Gamma
    t_str_core = t_str.copy()
    t_str_core[:, eog_emg_mask, :] = 0.0
    t_str_core[:, :, [0, 4]] = 0.0

    a2_specs = [
        ("Streaming EEG Unmasked (64ch x 5 bands)", "eeg", t_str, False),
        ("Streaming EEG Mask EOG/EMG Channels (-19 ch)", "eeg_no_eog_emg", t_str_no_ch, False),
        ("Streaming EEG Mask Delta & Gamma (TAB only)", "eeg_no_delta_gamma", t_str_no_dg, False),
        ("Streaming EEG Cortical Core (No EOG/EMG & No D/G)", "eeg_cortical_core", t_str_core, False),
        ("Offline ICA EEG Reference (64ch x 5 bands)", "eeg", t_off, True),
    ]
    a2_rows = []
    for scope, et_add in [("EEG_Only", ()), ("GeoFree_Physio", ("et_stream_nogeom", "auto"))]:
        for task_name, m_idx, y_t, n_cls in [
            ("ThreeClass_PV_SV_Game", m_tri, y_tri, 3),
            ("Binary_SM_vs_PV", np.ones(len(df_str), dtype=bool), y_bin, 2),
        ]:
            base_vec = None
            for label, eeg_key, t_arr, is_off in a2_specs:
                df_use = (df_off if is_off else df_str).iloc[m_idx].reset_index(drop=True)
                mods = (eeg_key,) + et_add
                res = run_neural_loso(df_use, t_arr[m_idx], y_t, mods, "mid_concat", n_cls)
                if base_vec is None:
                    base_vec = res["subj_acc_vec"]
                dm, ci_lo, ci_hi, pw = paired_wilcoxon(res["subj_acc_vec"], base_vec)
                a2_rows.append({
                    "scope": scope, "task": task_name, "variant": label,
                    "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                    "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                    "delta_acc_vs_raw_stream": round(dm, 4), "wilcoxon_p_vs_raw_stream": pw,
                })
                print(f"  [A2 {scope:14s} | {task_name[:6]}] {label:48s} | F1={res['oof_f1']:.4f} AUC={res['oof_auc']:.4f} (dAcc={dm:+.4f}, p={pw:.3g})")
    pd.DataFrame(a2_rows).to_csv(OUT_DIR / "path1_a2_artifact_masking.csv", index=False)

    # =========================================================================
    # R006 (A4): Dedicated Binary SV vs. Game LOSO & Within-Gamer Confound Decoding
    # =========================================================================
    print("\n--- R006 (A4): Dedicated Binary SV vs. Game LOSO & Within-Gamer Confound Decoding ---")
    m_sm_svg = (df_off["session"] == "SM") & (df_off["app_type"].isin(["S", "G"]))
    m_sm_svg_np = m_sm_svg.to_numpy()
    df_off_svg = df_off.iloc[m_sm_svg_np].reset_index(drop=True)
    df_str_svg = df_str.iloc[m_sm_svg_np].reset_index(drop=True)
    y_svg = (df_off_svg["app_type"] == "G").astype(int).to_numpy()

    a4_rows = []
    svg_configs = [
        ("Offline Full Physio (Mid-Concat)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et", "auto"), "neural"),
        ("Offline Full Physio (LogReg)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et", "auto"), "LogReg"),
        ("Offline GeoFree Physio (Mid-Concat)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et_nogeom", "auto"), "neural"),
        ("Offline EEG + ET_NoGeom (Mid-Concat)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et_nogeom"), "neural"),
        ("Offline Screen-Invariant (EEG+Pupil+Auto)", df_off_svg, t_off[m_sm_svg_np], ("eeg", "et_pupil_only", "auto"), "neural"),
        ("Streaming Full Physio (Mid-Concat)", df_str_svg, t_str[m_sm_svg_np], ("eeg", "et_stream", "auto"), "neural"),
        ("Streaming Full Physio (LogReg)", df_str_svg, t_str[m_sm_svg_np], ("eeg", "et_stream", "auto"), "LogReg"),
        ("Streaming GeoFree Physio (Mid-Concat)", df_str_svg, t_str[m_sm_svg_np], ("eeg", "et_stream_nogeom", "auto"), "neural"),
        ("Streaming Cortical-Core GeoFree (No EOG/EMG & D/G)", df_str_svg, t_str_core[m_sm_svg_np], ("eeg_cortical_core", "et_stream_nogeom", "auto"), "neural"),
    ]
    for cname, d_u, t_u, mods, kind in svg_configs:
        res = run_neural_loso(d_u, t_u, y_svg, mods, "mid_concat", 2) if kind == "neural" else run_classical_loso(d_u, y_svg, mods, kind, 2)
        mv = eval_participant_majvote_binary(d_u, y_svg, res["ens_probs"])
        perm = subject_label_permutation_p(d_u, y_svg, res["ens_probs"], 2, n_perm=1000)
        a4_rows.append({
            "task": "Binary_SV_vs_Game_N28", "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(d_u),
            "win_acc": round(res["oof_acc"], 4), "win_f1": round(res["oof_f1"], 4), "win_auc": round(res["oof_auc"], 4),
            "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4),
            "majvote_binom_p": round(mv["majvote_binom_p"], 4), "perm_p_auc": round(perm["perm_p_auc"], 5),
        })
        print(f"  [A4 SV-vs-Game] {cname:50s} | WinAUC={res['oof_auc']:.4f} | MajVote={mv['majvote_k']}/{mv['n_subjects']} ({mv['majvote_acc']*100:.1f}%, binom p={mv['majvote_binom_p']:.4f}, perm p={perm['perm_p_auc']:.4f})")

    # Within-Gamer (n=13) Confound Predictability: audio=Y vs N & hand=B/Landscape vs R/Portrait
    m_gam = ((df_off["session"] == "SM") & (df_off["app_type"] == "G")).to_numpy()
    df_off_g = df_off.iloc[m_gam].reset_index(drop=True)
    df_str_g = df_str.iloc[m_gam].reset_index(drop=True)
    y_aud = (df_off_g["audio"].astype(str) == "Y").astype(int).to_numpy()
    y_hnd = (df_off_g["hand"].astype(str) == "B").astype(int).to_numpy()

    for target_name, y_g in [("WithinGamer_Audio_Y_vs_N_n13", y_aud), ("WithinGamer_HandB_Land_vs_HandR_Port_n13", y_hnd)]:
        for cname, d_u, t_u, mods, kind in [
            ("Offline Full Physio (LogReg)", df_off_g, t_off[m_gam], ("eeg", "et", "auto"), "LogReg"),
            ("Offline Full Physio (Mid-Concat)", df_off_g, t_off[m_gam], ("eeg", "et", "auto"), "neural"),
            ("Offline GeoFree Physio (Mid-Concat)", df_off_g, t_off[m_gam], ("eeg", "et_nogeom", "auto"), "neural"),
            ("Streaming Full Physio (Mid-Concat)", df_str_g, t_str[m_gam], ("eeg", "et_stream", "auto"), "neural"),
        ]:
            res = run_neural_loso(d_u, t_u, y_g, mods, "mid_concat", 2) if kind == "neural" else run_classical_loso(d_u, y_g, mods, kind, 2)
            mv = eval_participant_majvote_binary(d_u, y_g, res["ens_probs"])
            perm = subject_label_permutation_p(d_u, y_g, res["ens_probs"], 2, n_perm=1000)
            a4_rows.append({
                "task": target_name, "config": cname, "n_subjects": mv["n_subjects"], "n_win": len(d_u),
                "win_acc": round(res["oof_acc"], 4), "win_f1": round(res["oof_f1"], 4), "win_auc": round(res["oof_auc"], 4),
                "majvote_k": mv["majvote_k"], "majvote_acc": round(mv["majvote_acc"], 4),
                "majvote_binom_p": round(mv["majvote_binom_p"], 4), "perm_p_auc": round(perm["perm_p_auc"], 5),
            })
            print(f"  [A4 {target_name[:22]}] {cname:36s} | WinAUC={res['oof_auc']:.4f} | MajVote={mv['majvote_k']}/13 (binom p={mv['majvote_binom_p']:.4f})")
    pd.DataFrame(a4_rows).to_csv(OUT_DIR / "path1_a4_dedicated_sv_vs_game_and_confounds.csv", index=False)

    # =========================================================================
    # R007 (A6): Architecture Deletion & BB-STT EEG-Queried CrossAttn
    # =========================================================================
    print("\n--- R007 (A6): Architecture Deletion & BB-STT EEG-Queried CrossAttn ---")
    a6_rows = []
    a6_specs = [
        ("EEG Full (64-ch SpatialAttn + 39 Tab)", ("eeg",), "mid_concat", True, True),
        ("EEG-Tab-Only (Drop 64-ch SpatialAttn)", ("eeg",), "mid_concat", False, True),
        ("EEG-64x5-Only (Drop 39 Tabular)", ("eeg",), "mid_concat", True, False),
        ("GeoFree Full (EEG+ET_NoGeom+Auto, Mid-Concat)", ("eeg", "et_nogeom", "auto"), "mid_concat", True, True),
        ("GeoFree Drop PPG+GSR (EEG+ET_NoGeom, Mid-Concat)", ("eeg", "et_nogeom"), "mid_concat", True, True),
        ("Full Physio Mid-Concat (Primary)", ("eeg", "et", "auto"), "mid_concat", True, True),
        ("Full Physio Self-CrossAttn (Existing)", ("eeg", "et", "auto"), "cross_attn", True, True),
        ("Full Physio BB-STT EEG-Queried CrossAttn", ("eeg", "et", "auto"), "bbstt_cross_attn", True, True),
        ("GeoFree BB-STT EEG-Queried CrossAttn", ("eeg", "et_nogeom", "auto"), "bbstt_cross_attn", True, True),
    ]
    for task_name, d_o, to_, y_t, n_cls in [
        ("Binary_SM_vs_PV", df_off, t_off, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, t_off_tri, y_tri, 3),
    ]:
        vecs_a6 = {}
        for cname, mods, fmode, u_sp, u_tb in a6_specs:
            res = run_neural_loso(d_o, to_, y_t, mods, fmode, n_cls, use_eeg_spatial=u_sp, use_eeg_tab=u_tb)
            vecs_a6[cname] = res["subj_acc_vec"]
            ref_name = (
                "EEG Full (64-ch SpatialAttn + 39 Tab)" if cname.startswith("EEG")
                else ("GeoFree Full (EEG+ET_NoGeom+Auto, Mid-Concat)" if cname.startswith("GeoFree")
                      else "Full Physio Mid-Concat (Primary)")
            )
            dm, _, _, pw = paired_wilcoxon(res["subj_acc_vec"], vecs_a6[ref_name])
            a6_rows.append({
                "task": task_name, "config": cname, "ref_config": ref_name,
                "oof_acc": round(res["oof_acc"], 4), "oof_f1": round(res["oof_f1"], 4),
                "oof_f1_sd": round(res["oof_f1_sd"], 4), "oof_auc": round(res["oof_auc"], 4),
                "delta_acc_vs_ref": round(dm, 4), "wilcoxon_p_vs_ref": pw,
            })
            print(f"  [A6 {task_name[:6]}] {cname:48s} | F1={res['oof_f1']:.4f}±{res['oof_f1_sd']:.3f} AUC={res['oof_auc']:.4f} (dAcc={dm:+.4f}, p={pw:.3g})")
    pd.DataFrame(a6_rows).to_csv(OUT_DIR / "path1_a6_arch_deletion.csv", index=False)

    # =========================================================================
    # R008 (B3): 3-Seed OOF INT8 Fidelity & 150-Window Cross-Subject Latency
    # =========================================================================
    print("\n--- R008-A (B3): 3-Seed (42–44) Strictly OOF Dynamic INT8 Fidelity ---")
    b3_int8 = []
    for task_name, d_o, d_s, to_, ts_, y_t, n_cls in [
        ("Binary_SM_vs_PV", df_off, df_str, t_off, t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df_off_tri, df_str_tri, t_off_tri, t_str_tri, y_tri, 3),
    ]:
        for pipe_name, df_u, t_u, mods in [
            ("Offline_MidConcat", d_o, to_, ("eeg", "et", "auto")),
            ("Streaming_MidConcat", d_s, ts_, ("eeg", "et_stream", "auto")),
        ]:
            res = run_neural_loso(df_u, t_u, y_t, mods, "mid_concat", n_cls, collect_int8=True)
            fp_f1s, i8_f1s, agrees, max_dps = [], [], [], []
            for si in range(len(SEEDS)):
                pf = res["all_fp32_probs"][si]
                pi = res["all_int8_probs"][si]
                fp_f1s.append(f1_score(y_t, pf.argmax(axis=1), average="macro"))
                i8_f1s.append(f1_score(y_t, pi.argmax(axis=1), average="macro"))
                agrees.append(float((pf.argmax(axis=1) == pi.argmax(axis=1)).mean()))
                max_dps.append(float(np.abs(pf - pi).max()))
            row = {
                "task": task_name, "pipeline": pipe_name, "n_seeds": len(SEEDS),
                "fp32_oof_f1_mean": round(float(np.mean(fp_f1s)), 4),
                "fp32_oof_f1_sd": round(float(np.std(fp_f1s, ddof=1)), 4),
                "int8_oof_f1_mean": round(float(np.mean(i8_f1s)), 4),
                "int8_oof_f1_sd": round(float(np.std(i8_f1s, ddof=1)), 4),
                "agree_mean": round(float(np.mean(agrees)), 5),
                "agree_min": round(float(np.min(agrees)), 5),
                "max_prob_diff_mean": round(float(np.mean(max_dps)), 5),
                "max_prob_diff_worst": round(float(np.max(max_dps)), 5),
            }
            b3_int8.append(row)
            print(f"  [B3 {task_name[:6]} | {pipe_name:19s}] FP32 F1={row['fp32_oof_f1_mean']:.4f}±{row['fp32_oof_f1_sd']:.3f} vs "
                  f"INT8 F1={row['int8_oof_f1_mean']:.4f}±{row['int8_oof_f1_sd']:.3f} | agree={row['agree_mean']*100:.2f}% (min {row['agree_min']*100:.2f}%)")
    pd.DataFrame(b3_int8).to_csv(OUT_DIR / "path1_b3_3seed_oof_int8.csv", index=False)

    timing_150 = run_150_window_timing(df_off)
    with open(OUT_DIR / "path1_b3_150win_timing.json", "w", encoding="utf-8") as f:
        json.dump({"oof_int8_3seed": b3_int8, "timing_150_windows": timing_150}, f, indent=2)

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n=== ALL M1+M2 ABLATIONS (R001–R008) COMPLETED IN {elapsed:.2f} MIN ===")


if __name__ == "__main__":
    if "--only-timing" in sys.argv:
        df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
        b3_int8 = pd.read_csv(OUT_DIR / "path1_b3_3seed_oof_int8.csv").to_dict(orient="records")
        timing_150 = run_150_window_timing(df_off)
        with open(OUT_DIR / "path1_b3_150win_timing.json", "w", encoding="utf-8") as f:
            json.dump({"oof_int8_3seed": b3_int8, "timing_150_windows": timing_150}, f, indent=2)
        print("=== R008-B 150-WINDOW TIMING COMPLETED ===")
    else:
        main()
