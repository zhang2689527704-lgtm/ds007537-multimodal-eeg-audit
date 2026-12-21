"""Step 3A (Audit-Repaired): Strict Participant-Level LOSO Classification, Geometry-Free & Streaming Ablations,
Paired Statistical Model Comparisons, Active SV-vs-Game Confound Audit, and Strictly OOF INT8 Quantization Check.

Fixes all audit findings:
  - [P0-1] Adds Geometry-Only (2 coords) diagnostic & Geometry-Free Full Physiology LOSO ablations.
  - [P0-2] Computes 2-class Active (SV vs Game) participant-level majority-vote accuracy + binomial p + confound breakdown.
  - [P0-3a] Runs INT8 dynamic quantization STRICTLY OUT-OF-FOLD across all 30/28 LOSO folds (never on training data!).
  - [P0-3b] Evaluates TRUE LOSO accuracy on the real causal streaming dataset (windows_20s_streaming.csv).
  - [P1-1] Elevates Full Physio (Mid-Concat) as honest primary neural model; keeps Cross-Attn as interpretable variant;
           runs paired participant-level Wilcoxon tests across all models with BH-FDR.
  - [P1-2] Strictly separates 3-Seed Mean (where OOF Acc == mean(subj_acc)) from 3-Seed Ensemble in all tables & outputs.
  - [P1-5] Adds Clean-EEG-only (<=300 uV, 1,266 windows) sensitivity LOSO evaluation.
"""
import copy
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from features_and_models import FastMMNet, FoldPreprocessor, prepare_dataframe, seed_everything

warnings.filterwarnings("ignore")

WORKSPACE_ROOT = Path(r"f:\A multimodal dataset of EEG")
STEP2_OUT = WORKSPACE_ROOT / "analysis_step2" / "outputs"
OUT_DIR = WORKSPACE_ROOT / "modeling_step3_5" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44]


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


def bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def model_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1024.0, 2)


def train_fold_model(
    df_tr: pd.DataFrame,
    t_tr: np.ndarray,
    y_tr: np.ndarray,
    df_te: pd.DataFrame,
    t_te: np.ndarray,
    modalities: tuple[str, ...],
    n_classes: int,
    fusion_mode: str,
    seed: int,
    epochs: int = 55,
    lr: float = 3.0e-3,
    weight_decay: float = 3.0e-3,
    eval_int8_oof: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, FastMMNet | None]:
    """Train one LOSO fold (full-batch on GPU for speed & zero mini-batch overhead); optionally evaluate OOF INT8."""
    prep = FoldPreprocessor(modalities).fit(df_tr, t_tr)
    x_tr_np, eeg_tr_np = prep.transform(df_tr, t_tr)
    x_te_np, eeg_te_np = prep.transform(df_te, t_te)

    # Seed strictly BEFORE model initialization
    seed_everything(seed)
    model = FastMMNet(modalities=modalities, n_classes=n_classes, fusion_mode=fusion_mode, d_model=48, dropout=0.30).to(DEVICE)

    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    cls_w = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=DEVICE), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tr_t = {m: torch.tensor(x_tr_np[m], device=DEVICE) for m in modalities}
    eeg_tr_t = torch.tensor(eeg_tr_np, device=DEVICE) if "eeg" in modalities else None
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_tr_t, eeg_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        x_te_t = {m: torch.tensor(x_te_np[m], device=DEVICE) for m in modalities}
        eeg_te_t = torch.tensor(eeg_te_np, device=DEVICE) if "eeg" in modalities else None
        logits_te, w_te = model(x_te_t, eeg_te_t, return_weights=True)
        probs_fp32 = torch.softmax(logits_te, dim=-1).cpu().numpy()
        weights = w_te.cpu().numpy()

    probs_int8 = None
    model_cpu = None
    if eval_int8_oof:
        model_cpu = copy.deepcopy(model).cpu().eval()
        model_int8 = torch.ao.quantization.quantize_dynamic(model_cpu, {nn.Linear}, dtype=torch.qint8).eval()
        with torch.no_grad():
            x_te_cpu = {m: torch.tensor(x_te_np[m]) for m in modalities}
            eeg_te_cpu = torch.tensor(eeg_te_np) if "eeg" in modalities else None
            probs_int8 = torch.softmax(model_int8(x_te_cpu, eeg_te_cpu), dim=-1).numpy()

    return probs_fp32, weights, probs_int8, model_cpu


def compute_single_run_metrics(df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> tuple[dict, pd.Series]:
    y_pred = probs.argmax(axis=1)
    oof_acc = float(accuracy_score(y_true, y_pred))
    oof_f1 = float(f1_score(y_true, y_pred, average="macro"))
    oof_bacc = float(balanced_accuracy_score(y_true, y_pred))
    oof_auc = float(roc_auc_score(y_true, probs[:, 1])) if n_classes == 2 else float(
        roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    )

    sub_accs = {}
    for sub, idx in df.groupby("subject").groups.items():
        pos = df.index.get_indexer(idx)
        sub_accs[sub] = float(accuracy_score(y_true[pos], y_pred[pos]))
    s_series = pd.Series(sub_accs).sort_index()
    arr = s_series.to_numpy(dtype=float)
    q25, q75 = np.percentile(arr, [25, 75])
    ci_lo, ci_hi = bootstrap_ci_mean(arr, n_boot=2000, seed=42)

    m = {
        "oof_acc": oof_acc,
        "oof_macro_f1": oof_f1,
        "oof_bal_acc": oof_bacc,
        "oof_auc": oof_auc,
        "subj_acc_mean": float(arr.mean()),
        "subj_acc_sd": float(arr.std(ddof=1)),
        "subj_acc_median": float(np.median(arr)),
        "subj_acc_iqr": float(q75 - q25),
        "subj_acc_ci95_lo": ci_lo,
        "subj_acc_ci95_hi": ci_hi,
    }
    return m, s_series


def eval_classical_loso(
    df: pd.DataFrame, eeg_tensor: np.ndarray, y: np.ndarray, modalities: tuple[str, ...], model_name: str, n_classes: int
) -> tuple[np.ndarray, dict, pd.Series]:
    subjects = sorted(df["subject"].unique())
    oof_probs = np.zeros((len(df), n_classes), dtype=np.float32)

    for sub in subjects:
        te = (df["subject"] == sub).to_numpy()
        tr = ~te
        prep = FoldPreprocessor(modalities).fit(df.iloc[tr], eeg_tensor[tr])
        x_tr_d, _ = prep.transform(df.iloc[tr], eeg_tensor[tr])
        x_te_d, _ = prep.transform(df.iloc[te], eeg_tensor[te])
        X_tr = np.hstack([x_tr_d[m] for m in modalities])
        X_te = np.hstack([x_te_d[m] for m in modalities])

        if model_name == "LogReg":
            clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=42)
        elif model_name == "RandomForest":
            clf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3,
                                         class_weight="balanced", random_state=42, n_jobs=-1)
        elif model_name == "HistGB":
            clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05,
                                                 class_weight="balanced", random_state=42)
        else:
            raise ValueError(model_name)
        clf.fit(X_tr, y[tr])
        oof_probs[te] = clf.predict_proba(X_te)

    m, s_acc = compute_single_run_metrics(df, y, oof_probs, n_classes)
    out = {
        "oof_acc": round(m["oof_acc"], 4), "oof_acc_seed_sd": 0.0,
        "oof_macro_f1": round(m["oof_macro_f1"], 4), "oof_f1_seed_sd": 0.0,
        "oof_bal_acc": round(m["oof_bal_acc"], 4),
        "oof_auc": round(m["oof_auc"], 4), "oof_auc_seed_sd": 0.0,
        "subj_acc_mean": round(m["subj_acc_mean"], 4), "subj_acc_sd": round(m["subj_acc_sd"], 4),
        "subj_acc_median": round(m["subj_acc_median"], 4), "subj_acc_iqr": round(m["subj_acc_iqr"], 4),
        "subj_acc_ci95_lo": round(m["subj_acc_ci95_lo"], 4), "subj_acc_ci95_hi": round(m["subj_acc_ci95_hi"], 4),
        "ens_oof_acc": round(m["oof_acc"], 4), "ens_oof_f1": round(m["oof_macro_f1"], 4), "ens_oof_auc": round(m["oof_auc"], 4),
    }
    return oof_probs, out, s_acc


def eval_neural_loso_multiseed(
    df: pd.DataFrame,
    eeg_tensor: np.ndarray,
    y: np.ndarray,
    modalities: tuple[str, ...],
    fusion_mode: str,
    n_classes: int,
    eval_int8_oof: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict, pd.Series, dict | None]:
    """Strict 3-seed LOSO: reports 3-seed MEAN metrics consistently (no mixing with ensemble!) + separate Ensemble columns."""
    subjects = sorted(df["subject"].unique())
    seed_ms = []
    seed_sub_accs = []
    probs_sum = np.zeros((len(df), n_classes), dtype=np.float64)
    weights_sum = np.zeros((len(df), len(modalities)), dtype=np.float64)

    int8_report = None
    for s_idx, seed in enumerate(SEEDS):
        do_int8 = eval_int8_oof and (s_idx == 0)
        oof_p = np.zeros((len(df), n_classes), dtype=np.float32)
        oof_w = np.zeros((len(df), len(modalities)), dtype=np.float32)
        oof_p_int8 = np.zeros((len(df), n_classes), dtype=np.float32) if do_int8 else None
        sample_model_cpu = None

        for sub in subjects:
            te = (df["subject"] == sub).to_numpy()
            tr = ~te
            p_sub, w_sub, p_i8, m_cpu = train_fold_model(
                df.iloc[tr], eeg_tensor[tr], y[tr],
                df.iloc[te], eeg_tensor[te],
                modalities=modalities, n_classes=n_classes, fusion_mode=fusion_mode,
                seed=seed, eval_int8_oof=do_int8,
            )
            oof_p[te] = p_sub
            oof_w[te] = w_sub
            if do_int8 and p_i8 is not None:
                oof_p_int8[te] = p_i8
                if sample_model_cpu is None:
                    sample_model_cpu = m_cpu

        m, s_ser = compute_single_run_metrics(df, y, oof_p, n_classes)
        seed_ms.append(m)
        seed_sub_accs.append(s_ser)
        probs_sum += oof_p
        weights_sum += oof_w

        if do_int8 and oof_p_int8 is not None and sample_model_cpu is not None:
            m_i8, _ = compute_single_run_metrics(df, y, oof_p_int8, n_classes)
            # Latency benchmark on CPU FP32, CPU INT8, GPU FP32 using fold-0 architecture (exact deployed dims!)
            m_int8_bench = torch.ao.quantization.quantize_dynamic(sample_model_cpu, {nn.Linear}, dtype=torch.qint8).eval()
            m_gpu_bench = copy.deepcopy(sample_model_cpu).to(DEVICE).eval() if DEVICE.type == "cuda" else None
            prep_b = FoldPreprocessor(modalities).fit(df, eeg_tensor)
            x_b_np, eeg_b_np = prep_b.transform(df.iloc[:32], eeg_tensor[:32])

            lat_rows = {}
            for rt_name, mdl, dev in [
                ("FP32_CPU", sample_model_cpu, torch.device("cpu")),
                ("INT8_CPU", m_int8_bench, torch.device("cpu")),
                ("FP32_GPU", m_gpu_bench, DEVICE) if m_gpu_bench is not None else (None, None, None),
            ]:
                if rt_name is None:
                    continue
                for bsz in (1, 32):
                    bx = {mm: torch.tensor(x_b_np[mm][:bsz], device=dev) for mm in modalities}
                    be = torch.tensor(eeg_b_np[:bsz], device=dev) if "eeg" in modalities else None
                    with torch.no_grad():
                        for _ in range(15):
                            mdl(bx, be)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        ts = []
                        for _ in range(100):
                            t0 = time.perf_counter()
                            mdl(bx, be)
                            if dev.type == "cuda":
                                torch.cuda.synchronize()
                            ts.append((time.perf_counter() - t0) * 1000.0)
                    lat_rows[(rt_name, bsz)] = {
                        "mean_ms": round(float(np.mean(ts)), 3),
                        "p95_ms": round(float(np.percentile(ts, 95)), 3),
                        "throughput": round(bsz / (float(np.mean(ts)) / 1000.0), 1),
                    }

            int8_report = {
                "seed": seed,
                "n_params": int(sum(p.numel() for p in sample_model_cpu.parameters())),
                "size_fp32_kb": model_size_kb(sample_model_cpu),
                "size_int8_kb": model_size_kb(m_int8_bench),
                "oof_acc_fp32": round(m["oof_acc"], 4),
                "oof_acc_int8": round(m_i8["oof_acc"], 4),
                "oof_f1_fp32": round(m["oof_macro_f1"], 4),
                "oof_f1_int8": round(m_i8["oof_macro_f1"], 4),
                "oof_auc_fp32": round(m["oof_auc"], 4),
                "oof_auc_int8": round(m_i8["oof_auc"], 4),
                "oof_pred_agreement": round(float(np.mean(oof_p.argmax(axis=1) == oof_p_int8.argmax(axis=1))), 4),
                "oof_max_prob_diff": round(float(np.max(np.abs(oof_p - oof_p_int8))), 5),
                "oof_mean_prob_diff": round(float(np.mean(np.abs(oof_p - oof_p_int8))), 5),
                "latencies": {f"{k[0]}_bs{k[1]}": v for k, v in lat_rows.items()},
            }

    probs_ens = (probs_sum / len(SEEDS)).astype(np.float32)
    weights_ens = (weights_sum / len(SEEDS)).astype(np.float32)
    ens_m, _ = compute_single_run_metrics(df, y, probs_ens, n_classes)

    # Per-subject 3-seed mean accuracy (strictly consistent with 3-seed mean OOF Acc!)
    subj_mean_across_seeds = pd.concat(seed_sub_accs, axis=1).mean(axis=1)
    s_arr = subj_mean_across_seeds.to_numpy(dtype=float)
    q25, q75 = np.percentile(s_arr, [25, 75])
    ci_lo, ci_hi = bootstrap_ci_mean(s_arr, n_boot=2000, seed=42)

    agg = {
        "oof_acc": round(float(np.mean([x["oof_acc"] for x in seed_ms])), 4),
        "oof_acc_seed_sd": round(float(np.std([x["oof_acc"] for x in seed_ms], ddof=1)), 4),
        "oof_macro_f1": round(float(np.mean([x["oof_macro_f1"] for x in seed_ms])), 4),
        "oof_f1_seed_sd": round(float(np.std([x["oof_macro_f1"] for x in seed_ms], ddof=1)), 4),
        "oof_bal_acc": round(float(np.mean([x["oof_bal_acc"] for x in seed_ms])), 4),
        "oof_auc": round(float(np.mean([x["oof_auc"] for x in seed_ms])), 4),
        "oof_auc_seed_sd": round(float(np.std([x["oof_auc"] for x in seed_ms], ddof=1)), 4),
        # Strictly 3-seed MEAN participant-level stats (so mean(subj_acc) == oof_acc identically!)
        "subj_acc_mean": round(float(s_arr.mean()), 4),
        "subj_acc_sd": round(float(s_arr.std(ddof=1)), 4),
        "subj_acc_median": round(float(np.median(s_arr)), 4),
        "subj_acc_iqr": round(float(q75 - q25), 4),
        "subj_acc_ci95_lo": round(ci_lo, 4),
        "subj_acc_ci95_hi": round(ci_hi, 4),
        # Clearly separated 3-seed Ensemble OOF columns
        "ens_oof_acc": round(ens_m["oof_acc"], 4),
        "ens_oof_f1": round(ens_m["oof_macro_f1"], 4),
        "ens_oof_auc": round(ens_m["oof_auc"], 4),
    }
    return probs_ens, weights_ens, agg, subj_mean_across_seeds, int8_report


def audit_active_sv_vs_game(tri_oof: pd.DataFrame) -> dict:
    """Explicitly audit independent participant-level SV vs Game separation & confound-matched subgroups."""
    sm = tri_oof[tri_oof["session"] == "SM"].copy()
    # Active-only binary view: condition on SV (1) vs Game (2) probabilities
    p_sv = sm["prob_c1"].to_numpy()
    p_gm = sm["prob_c2"].to_numpy()
    sm["pred_active"] = np.where(p_gm >= p_sv, 2, 1)
    sm["active_prob_game"] = p_gm / (p_sv + p_gm + 1e-12)

    win_acc_3cls = float((sm["y_true"] == sm["y_pred"]).mean())
    win_acc_2cls = float((sm["y_true"] == sm["pred_active"]).mean())
    win_auc_2cls = float(roc_auc_score((sm["y_true"] == 2).astype(int), sm["active_prob_game"]))

    sub_rows = []
    for sub, g in sm.groupby("subject"):
        yt = int(g["y_true"].iloc[0])
        maj_3 = int(g["y_pred"].mode().iloc[0])
        maj_2 = int(g["pred_active"].mode().iloc[0])
        sub_rows.append({
            "subject": sub, "app_type": g["app_type"].iloc[0],
            "hand": g["hand"].iloc[0], "orientation": g["orientation"].iloc[0], "audio": g["audio"].iloc[0],
            "sm_acc_3cls": float((g["y_true"] == g["y_pred"]).mean()),
            "sm_acc_2cls": float((g["y_true"] == g["pred_active"]).mean()),
            "maj_correct_3cls": int(maj_3 == yt),
            "maj_correct_2cls": int(maj_2 == yt),
        })
    sdf = pd.DataFrame(sub_rows)
    n_tot = len(sdf)
    k_maj2 = int(sdf["maj_correct_2cls"].sum())
    p_binom2 = float(stats.binomtest(k_maj2, n_tot, p=0.5, alternative="two-sided").pvalue)
    k_maj3 = int(sdf["maj_correct_3cls"].sum())
    p_binom3 = float(stats.binomtest(k_maj3, n_tot, p=0.5, alternative="two-sided").pvalue)

    g_only = sdf[sdf["app_type"] == "G"]
    conf_matched = g_only[(g_only["hand"] == "R") & (g_only["orientation"] == "P") & (g_only["audio"] == "Y")]
    conf_aud_y = g_only[g_only["audio"] == "Y"]
    conf_aud_n = g_only[g_only["audio"] == "N"]
    conf_hand_b = g_only[g_only["hand"] == "B"]
    conf_hand_r = g_only[g_only["hand"] == "R"]

    return {
        "n_subjects": n_tot,
        "sm_window_acc_3cls": round(win_acc_3cls, 4),
        "sm_window_acc_2cls_sv_vs_game": round(win_acc_2cls, 4),
        "sm_window_auc_sv_vs_game": round(win_auc_2cls, 4),
        "participant_majvote_3cls_k": k_maj3,
        "participant_majvote_3cls_acc": round(k_maj3 / n_tot, 4),
        "participant_majvote_3cls_binom_p": round(p_binom3, 4),
        "participant_majvote_2cls_k": k_maj2,
        "participant_majvote_2cls_acc": round(k_maj2 / n_tot, 4),
        "participant_majvote_2cls_binom_p": round(p_binom2, 4),
        "n_subjects_below_50pct_sm_acc": int((sdf["sm_acc_3cls"] < 0.5).sum()),
        "zero_acc_subjects": sdf.loc[sdf["sm_acc_3cls"] == 0.0, "subject"].tolist(),
        "gaming_by_confounds": {
            "hand_B_landscape_n": int(len(conf_hand_b)),
            "hand_B_landscape_mean_acc": round(float(conf_hand_b["sm_acc_3cls"].mean()), 4),
            "hand_R_portrait_n": int(len(conf_hand_r)),
            "hand_R_portrait_mean_acc": round(float(conf_hand_r["sm_acc_3cls"].mean()), 4),
            "audio_N_n": int(len(conf_aud_n)),
            "audio_N_mean_acc": round(float(conf_aud_n["sm_acc_3cls"].mean()), 4),
            "audio_Y_n": int(len(conf_aud_y)),
            "audio_Y_mean_acc": round(float(conf_aud_y["sm_acc_3cls"].mean()), 4),
            "all_3_matched_to_SV_n": int(len(conf_matched)),
            "all_3_matched_to_SV_mean_acc": round(float(conf_matched["sm_acc_3cls"].mean()), 4) if len(conf_matched) else np.nan,
            "all_3_matched_subjects": conf_matched["subject"].tolist(),
        },
    }


def run_task_suite(
    task_name: str,
    df_off: pd.DataFrame, t_off: np.ndarray,
    df_str: pd.DataFrame, t_str: np.ndarray,
    y: np.ndarray, n_classes: int,
) -> tuple[list[dict], list[dict], dict]:
    print(f"\n{'=' * 78}\nTask: {task_name} | N_subj={df_off['subject'].nunique()} | N_win={len(df_off)}\n{'=' * 78}", flush=True)
    summary_rows = []
    subj_acc_map: dict[str, pd.Series] = {}
    int8_reports = {}

    meta_cols = ["subject", "session", "window_idx", "app_type", "sex", "age", "hand", "orientation", "audio", "sas_total", "mppus_total", "qc_tier"]
    oof_primary = df_off[meta_cols].copy()
    oof_primary["y_true"] = y

    # 1) Geometry diagnostic & classical baselines
    for grp, label, mods, cname in [
        ("Diagnostic", "Geom-Only (GazeY+DepthZ, LogReg)", ("geom_only",), "LogReg"),
        ("Classical", "LogReg (Full Physio)", ("eeg", "et", "auto"), "LogReg"),
        ("Classical", "RandomForest (Full Physio)", ("eeg", "et", "auto"), "RandomForest"),
        ("Classical", "HistGB (Full Physio)", ("eeg", "et", "auto"), "HistGB"),
    ]:
        t0 = time.time()
        _, m, s_acc = eval_classical_loso(df_off, t_off, y, mods, cname, n_classes)
        subj_acc_map[label] = s_acc
        print(f"  [{grp:<10}] {label:<42} ({time.time()-t0:4.1f}s) | Acc={m['oof_acc']:.4f} F1={m['oof_macro_f1']:.4f} AUC={m['oof_auc']:.4f}", flush=True)
        summary_rows.append({"task": task_name, "group": grp, "config": label, "modalities": "+".join(mods), "fusion": "flat", **m})

    # 2) Neural Ablations (Offline full, Geometry-Free, Clean-EEG, Auxiliary)
    neural_configs = [
        ("Unimodal", "EEG only", ("eeg",), "mid_concat", False),
        ("Unimodal", "ET+IMU only", ("et",), "mid_concat", False),
        ("Unimodal", "ET_NoGeom only (No GazeY/Z/Accel)", ("et_nogeom",), "mid_concat", False),
        ("Unimodal", "PPG+GSR only", ("auto",), "mid_concat", False),
        ("Bimodal", "EEG + ET/IMU", ("eeg", "et"), "mid_concat", False),
        ("Bimodal", "EEG + PPG/GSR", ("eeg", "auto"), "mid_concat", False),
        ("Bimodal", "ET/IMU + PPG/GSR", ("et", "auto"), "mid_concat", False),
        ("GeoFree", "GeoFree Physio (Mid-Concat)", ("eeg", "et_nogeom", "auto"), "mid_concat", False),
        ("GeoFree", "GeoFree Physio (Cross-Attn)", ("eeg", "et_nogeom", "auto"), "cross_attn", False),
        ("Fusion", "Full Physio (Early Fusion)", ("eeg", "et", "auto"), "early", False),
        ("Fusion", "Full Physio (Mid-Concat, Primary)", ("eeg", "et", "auto"), "mid_concat", True),
        ("Fusion", "Full Physio (Cross-Attn, Interp.)", ("eeg", "et", "auto"), "cross_attn", False),
        ("Auxiliary", "Physio + UserProfile (Mid-Concat)", ("eeg", "et", "auto", "profile"), "mid_concat", False),
        ("Auxiliary", "Physio + Gestures [Manual] (Mid-Concat)", ("eeg", "et", "auto", "gesture"), "mid_concat", False),
    ]

    attn_rows = None
    for grp, label, mods, fmode, do_int8 in neural_configs:
        t0 = time.time()
        p_ens, w_ens, m, s_acc, i8_rep = eval_neural_loso_multiseed(df_off, t_off, y, mods, fmode, n_classes, eval_int8_oof=do_int8)
        subj_acc_map[label] = s_acc
        print(f"  [{grp:<10}] {label:<42} ({time.time()-t0:4.1f}s) | Acc={m['oof_acc']:.4f}±{m['oof_acc_seed_sd']:.3f} "
              f"F1={m['oof_macro_f1']:.4f}±{m['oof_f1_seed_sd']:.3f} AUC={m['oof_auc']:.4f} (EnsF1={m['ens_oof_f1']:.4f})", flush=True)
        summary_rows.append({"task": task_name, "group": grp, "config": label, "modalities": "+".join(mods), "fusion": fmode, **m})

        if label == "Full Physio (Mid-Concat, Primary)":
            for c in range(n_classes):
                oof_primary[f"prob_c{c}"] = p_ens[:, c]
            oof_primary["y_pred"] = p_ens.argmax(axis=1)
            if i8_rep is not None:
                int8_reports["offline_midconcat"] = i8_rep
        elif label == "Full Physio (Cross-Attn, Interp.)":
            attn_rows = df_off[["subject", "session", "window_idx", "app_type"]].copy()
            for j, mn in enumerate(mods):
                attn_rows[f"w_{mn}"] = w_ens[:, j]

    # 3) Clean-EEG Sensitivity Check (excluding eeg_clean_flag == 0, i.e., >300 uV artifact windows)
    clean_mask = (df_off["eeg_clean_flag"] == 1).to_numpy()
    t0 = time.time()
    _, _, m_cln, _, _ = eval_neural_loso_multiseed(
        df_off.loc[clean_mask].reset_index(drop=True), t_off[clean_mask], y[clean_mask],
        ("eeg", "et", "auto"), "mid_concat", n_classes, eval_int8_oof=False,
    )
    print(f"  [CleanEEG  ] {'Full Physio Mid-Concat (EEG<=300uV)':<42} ({time.time()-t0:4.1f}s) | Acc={m_cln['oof_acc']:.4f} F1={m_cln['oof_macro_f1']:.4f} AUC={m_cln['oof_auc']:.4f} (n={int(clean_mask.sum())})", flush=True)
    summary_rows.append({"task": task_name, "group": "Sensitivity", "config": "Full Physio Mid-Concat (Clean EEG <=300uV)",
                         "modalities": "eeg+et+auto", "fusion": "mid_concat", **m_cln})

    # 4) REAL Causal Streaming Pipeline LOSO Evaluation (No ICA, No Bad-Ch Interp, No I-VT, No cvxEDA)
    for label, mods, do_int8 in [
        ("Streaming Causal Full Physio (Mid-Concat)", ("eeg", "et_stream", "auto"), True),
        ("Streaming Causal GeoFree Physio (Mid-Concat)", ("eeg", "et_stream_nogeom", "auto"), False),
    ]:
        t0 = time.time()
        _, _, m_st, s_acc_st, i8_st = eval_neural_loso_multiseed(df_str, t_str, y, mods, "mid_concat", n_classes, eval_int8_oof=do_int8)
        subj_acc_map[label] = s_acc_st
        print(f"  [Streaming ] {label:<42} ({time.time()-t0:4.1f}s) | Acc={m_st['oof_acc']:.4f}±{m_st['oof_acc_seed_sd']:.3f} "
              f"F1={m_st['oof_macro_f1']:.4f} AUC={m_st['oof_auc']:.4f}", flush=True)
        summary_rows.append({"task": task_name, "group": "Streaming", "config": label, "modalities": "+".join(mods), "fusion": "mid_concat", **m_st})
        if do_int8 and i8_st is not None:
            int8_reports["streaming_midconcat"] = i8_st

    # 5) Paired participant-level Wilcoxon comparisons against Primary (Full Physio Mid-Concat)
    primary_key = "Full Physio (Mid-Concat, Primary)"
    p_base = subj_acc_map[primary_key]
    comp_targets = [
        "Geom-Only (GazeY+DepthZ, LogReg)", "LogReg (Full Physio)", "RandomForest (Full Physio)",
        "EEG only", "ET+IMU only", "ET_NoGeom only (No GazeY/Z/Accel)",
        "GeoFree Physio (Mid-Concat)", "Full Physio (Early Fusion)", "Full Physio (Cross-Attn, Interp.)",
        "Streaming Causal Full Physio (Mid-Concat)", "Streaming Causal GeoFree Physio (Mid-Concat)",
        "Physio + Gestures [Manual] (Mid-Concat)",
    ]
    comp_rows = []
    for tgt in comp_targets:
        a = p_base.to_numpy()
        b = subj_acc_map[tgt].loc[p_base.index].to_numpy()
        diff = a - b
        try:
            _, pw = stats.wilcoxon(a, b)
        except ValueError:
            pw = 1.0
        ci_lo, ci_hi = bootstrap_ci_mean(diff, n_boot=2000, seed=42)
        comp_rows.append({
            "task": task_name, "primary": primary_key, "comparator": tgt, "n_subjects": len(a),
            "primary_mean_acc": round(float(a.mean()), 4),
            "comparator_mean_acc": round(float(b.mean()), 4),
            "diff_primary_minus_comp": round(float(diff.mean()), 4),
            "diff_ci95_lo": round(ci_lo, 4), "diff_ci95_hi": round(ci_hi, 4),
            "wilcoxon_p": float(pw),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df["fdr_q"] = bh_fdr(comp_df["wilcoxon_p"].to_numpy())
    comp_rows = comp_df.to_dict(orient="records")

    tag = "binary" if n_classes == 2 else "triclass"
    oof_primary.to_csv(OUT_DIR / f"loso_{tag}_oof_predictions.csv", index=False)
    if attn_rows is not None:
        attn_rows.to_csv(OUT_DIR / f"loso_{tag}_modality_weights.csv", index=False)

    extra = {"int8_oof": int8_reports}
    if n_classes == 3:
        extra["active_sv_vs_game"] = audit_active_sv_vs_game(oof_primary)
    return summary_rows, comp_rows, extra


def main():
    t_start = time.time()
    print(f"=== Step 3A (Repaired): Strict LOSO, Geometry-Free, Streaming & OOF INT8 (Device: {DEVICE}) ===", flush=True)
    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    t_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=False)["eeg_64x5"]

    df_str = prepare_dataframe(pd.read_csv(OUT_DIR / "windows_20s_streaming.csv"))
    t_str = np.load(OUT_DIR / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=False)["eeg_64x5"]

    all_rows, all_comps, all_extras = [], [], {}

    # Binary SM vs PV (N=30)
    y_bin = (df_off["session"] == "SM").astype(int).to_numpy()
    r_b, c_b, e_b = run_task_suite("Binary_SM_vs_PV", df_off.reset_index(drop=True), t_off,
                                   df_str.reset_index(drop=True), t_str, y_bin, n_classes=2)
    all_rows.extend(r_b); all_comps.extend(c_b); all_extras["binary"] = e_b

    # Three-Class PV vs SV vs Game (N=28)
    m3 = (df_off["app_type"] != "R").to_numpy()
    df3_off = df_off.loc[m3].reset_index(drop=True)
    df3_str = df_str.loc[m3].reset_index(drop=True)
    y3 = np.where(df3_off["session"] == "PV", 0, np.where(df3_off["app_type"] == "S", 1, 2))
    r_3, c_3, e_3 = run_task_suite("ThreeClass_PV_SV_Game", df3_off, t_off[m3], df3_str, t_str[m3], y3, n_classes=3)
    all_rows.extend(r_3); all_comps.extend(c_3); all_extras["triclass"] = e_3

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "loso_classification_summary.csv", index=False)
    pd.DataFrame(all_comps).to_csv(OUT_DIR / "loso_paired_model_comparisons.csv", index=False)
    with open(OUT_DIR / "loso_int8_oof_and_active_audit.json", "w", encoding="utf-8") as f:
        json.dump(all_extras, f, indent=2)

    print(f"\nCompleted repaired Step 3A in {(time.time()-t_start)/60:.2f} min.", flush=True)
    print("\nActive SV vs Game Participant-Level Audit (Mid-Concat Primary):")
    print(json.dumps(all_extras["triclass"]["active_sv_vs_game"], indent=2))
    print("\nStrictly OOF INT8 vs FP32 Summary (Streaming Mid-Concat):")
    for tag in ("binary", "triclass"):
        rep = all_extras[tag]["int8_oof"]["streaming_midconcat"]
        print(f"  [{tag}] FP32 OOF F1={rep['oof_f1_fp32']} vs INT8 OOF F1={rep['oof_f1_int8']} | "
              f"agree={rep['oof_pred_agreement']*100:.2f}% | max|dp|={rep['oof_max_prob_diff']} | "
              f"size {rep['size_fp32_kb']}->{rep['size_int8_kb']} KB | "
              f"CPU bs1 FP32={rep['latencies']['FP32_CPU_bs1']['mean_ms']}ms vs INT8={rep['latencies']['INT8_CPU_bs1']['mean_ms']}ms")


if __name__ == "__main__":
    main()
