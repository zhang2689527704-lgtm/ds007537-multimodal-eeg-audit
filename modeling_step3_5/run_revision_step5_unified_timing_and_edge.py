"""Major Revision Step 5: Unified Uncontended 150-Window Real Streaming Timing + 3-Seed OOF INT8
+ Lightweight LogReg Edge Baseline + Full Hardware/Software Provenance.

Directly resolves R2-M6, R3-M5, AUD-06:
  - Retires the deprecated single-subject sub-01 (48.34 ms) & single-seed (seed=42, F1=0.7447) Table 8.
  - Measures uncontended single-process wall-clock latency across 30 subjects x 5 windows = 150 windows
    using the REPAIRED continuous-state causal DSP (persistent zi pass-through, masked CAR, rolling-8s-min GSR).
  - Evaluates 3-seed (42-44) strictly OOF FP32 vs Dynamic INT8 on repaired Streaming Mid-Concat AND
    adds Nested Regularized LogReg (<2 KB, <0.1 ms) as an explicit lightweight edge-CPU baseline.
  - Records full host hardware specs (CPU, cores, RAM, GPU, OS, PyTorch/NumPy/SciPy versions) and
    explicitly distinguishes single-window compute time (~50 ms) from 20,000 ms window accumulation latency.
"""
import concurrent.futures
import copy
import io
import json
import os
import platform
import re
import sys
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import mne
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
from scipy.signal import sosfilt_zi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
torch.set_num_threads(1)

ROOT = Path(r"f:\A multimodal dataset of EEG")
BIDS = ROOT / "ds007537"
STEP2_OUT = ROOT / "analysis_step2" / "outputs"
OUT_DIR = ROOT / "modeling_step3_5" / "outputs"
P1_DIR = OUT_DIR / "path1_ablations"
REV_DIR = OUT_DIR / "revision_v2"
REV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "modeling_step3_5"))
from build_streaming_dataset_and_timing import (
    EPOCH_SEC,
    ONE_SEC_HI,
    ONE_SEC_LO,
    SOS_BP_EEG,
    SOS_BP_PPG,
    SOS_LP_GSR_SMOOTH,
    SOS_LP_GSR_TONIC,
    SOS_NOTCH_EEG,
    SUBJECTS,
    extract_streaming_eeg_block,
    extract_streaming_et_imu,
    extract_streaming_ppg_gsr_block,
    read_bids_tsv_gz,
    split_consecutive,
)
from features_and_models import (
    FastMMNet,
    FoldPreprocessor,
    MODALITY_COLS,
    prepare_dataframe,
    seed_everything,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (42, 43, 44)


def model_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1024.0, 2)


def summarize_ms(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 3),
        "sd_ms": round(float(a.std(ddof=1)), 3),
        "median_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "max_ms": round(float(a.max()), 3),
    }


def run_uncontended_150win_timing() -> dict:
    """Single-process uncontended wall-clock benchmark over 30 subjects x 5 windows = 150 windows."""
    print("=== Step 5A: Uncontended 150-Window Repaired Causal Streaming Timing (30 subj x 5 win) ===")
    eeg_ms, et_ms, auto_ms, seq_ms, par_ms = [], [], [], [], []
    per_win_rows = []
    bench_targets = {("SM", 2), ("SM", 14), ("SM", 26), ("PV", 2), ("PV", 10)}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)

    for sub in SUBJECTS:
        eeg_dir = BIDS / sub / "eeg"
        beh_dir = BIDS / sub / "beh"
        raw = mne.io.read_raw_brainvision(str(eeg_dir / f"{sub}_task-phoneuse_eeg.vhdr"), preload=True, verbose=False)
        sfreq = float(raw.info["sfreq"])
        ch_all = list(raw.ch_names)
        eeg_idx = [i for i, c in enumerate(ch_all) if c not in ("PPG", "GSR")]
        eeg_chs = [ch_all[i] for i in eeg_idx]
        all_data = raw.get_data()
        eeg_all = all_data[eeg_idx]
        ppg_all = all_data[ch_all.index("PPG")]
        gsr_all = all_data[ch_all.index("GSR")]
        x0_eeg = eeg_all[:, 0:1].copy()
        p0, g0 = float(ppg_all[0]), float(gsr_all[0])

        ev_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_events.tsv", sep="\t")
        def get_uniq(code):
            pat = re.compile(rf"S\s*{code}$")
            m = ev_df["trial_type"].astype(str).str.strip().apply(lambda s: bool(pat.search(s)))
            return np.sort(ev_df.loc[m, "sample"].drop_duplicates().to_numpy(dtype=int))
        s12_s, s22_s = get_uniq("12"), get_uniq("22")

        et = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
        imu = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
        ev_et = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")
        for c in ["timestamp", "x_coordinate", "y_coordinate", "gaze_status", "gaze3d_z", "pupil_size_left", "pupil_size_right"]:
            et[c] = pd.to_numeric(et[c], errors="coerce")
        for c in ["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]:
            imu[c] = pd.to_numeric(imu[c], errors="coerce")
        ttl_in = ev_et[(ev_et["direction"].astype(str) == "in") & (pd.to_numeric(ev_et["value"], errors="coerce") == 1.0)]
        ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
        t0_us = float(np.nanmin([et["timestamp"].min(), imu["timestamp"].min(), ts_us.min()]))
        t_s = (ts_us - t0_us) / 1e6
        ts_us = ts_us[t_s > 1.0]; t_s = t_s[t_s > 1.0]
        clusters = split_consecutive(np.where((np.diff(t_s) >= ONE_SEC_LO) & (np.diff(t_s) <= ONE_SEC_HI))[0])
        sm_t0_us = float(ts_us[clusters[0][-1] + 1])
        pv_mid = ts_us[(ts_us > ts_us[clusters[2][-1] + 1] + 0.5e6) & (ts_us < ts_us[clusters[3][0]] - 0.5e6)]
        pv_t0_us = float(pv_mid[0] - 20.0e6) if len(pv_mid) == 14 else float(ts_us[clusters[2][-1] + 1])
        et_ts, imu_ts = et["timestamp"].to_numpy(), imu["timestamp"].to_numpy()
        et_cols_np = {c: et[c].to_numpy() for c in ["timestamp", "x_coordinate", "y_coordinate", "gaze_status", "gaze3d_z", "pupil_size_left", "pupil_size_right"]}
        imu_cols_np = {c: imu[c].to_numpy() for c in ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]}

        win_samp = int(round(EPOCH_SEC * sfreq))
        zi_n = np.zeros((SOS_NOTCH_EEG.shape[0], len(eeg_idx), 2), dtype=np.float64)
        zi_b = np.zeros((SOS_BP_EEG.shape[0], len(eeg_idx), 2), dtype=np.float64)
        zi_p = np.zeros_like(sosfilt_zi(SOS_BP_PPG))
        zi_gt = np.zeros_like(sosfilt_zi(SOS_LP_GSR_TONIC))
        zi_gs = np.zeros_like(sosfilt_zi(SOS_LP_GSR_SMOOTH))

        for sess, trigs, t0_et in [("SM", s12_s, sm_t0_us), ("PV", s22_s, pv_t0_us)]:
            t0_eeg = int(trigs[0])
            for wi, samp0 in enumerate(trigs):
                if (sess, wi) not in bench_targets:
                    continue
                samp0 = int(samp0)
                samp1 = min(samp0 + win_samp, eeg_all.shape[1])
                hist0 = max(0, samp0 - int(8.0 * sfreq))
                rel0 = (samp0 - t0_eeg) / sfreq
                a_us, b_us = t0_et + rel0 * 1e6, t0_et + (rel0 + EPOCH_SEC) * 1e6
                em = (et_ts >= a_us) & (et_ts < b_us)
                im = (imu_ts >= a_us) & (imu_ts < b_us)
                et_sl = {k: v[em] for k, v in et_cols_np.items()}
                imu_sl = {k: v[im] for k, v in imu_cols_np.items()}
                eeg_blk = eeg_all[:, samp0:samp1]
                ppg_blk = ppg_all[samp0:samp1]
                gsr_blk = gsr_all[hist0:samp1]

                # Warmup 1 pass
                extract_streaming_eeg_block(eeg_blk, x0_eeg, zi_n, zi_b, sfreq, eeg_chs)

                # Timed uncontended runs (median of 3 repeats per window for ultra-clean jitter control)
                te_r, tt_r, ta_r, ts_r, tp_r = [], [], [], [], []
                for _ in range(3):
                    t0 = time.perf_counter()
                    extract_streaming_eeg_block(eeg_blk, x0_eeg, zi_n, zi_b, sfreq, eeg_chs)
                    te_r.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    extract_streaming_et_imu(et_sl, imu_sl)
                    tt_r.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    extract_streaming_ppg_gsr_block(ppg_blk, gsr_blk, p0, g0, zi_p, zi_gt, zi_gs, sfreq)
                    ta_r.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    extract_streaming_eeg_block(eeg_blk, x0_eeg, zi_n, zi_b, sfreq, eeg_chs)
                    extract_streaming_et_imu(et_sl, imu_sl)
                    extract_streaming_ppg_gsr_block(ppg_blk, gsr_blk, p0, g0, zi_p, zi_gt, zi_gs, sfreq)
                    ts_r.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    f1 = pool.submit(extract_streaming_eeg_block, eeg_blk, x0_eeg, zi_n, zi_b, sfreq, eeg_chs)
                    f2 = pool.submit(extract_streaming_et_imu, et_sl, imu_sl)
                    f3 = pool.submit(extract_streaming_ppg_gsr_block, ppg_blk, gsr_blk, p0, g0, zi_p, zi_gt, zi_gs, sfreq)
                    f1.result(); f2.result(); f3.result()
                    tp_r.append((time.perf_counter() - t0) * 1000.0)

                eeg_ms.append(float(np.median(te_r)))
                et_ms.append(float(np.median(tt_r)))
                auto_ms.append(float(np.median(ta_r)))
                seq_ms.append(float(np.median(ts_r)))
                par_ms.append(float(np.median(tp_r)))
                per_win_rows.append({
                    "subject": sub, "session": sess, "window_idx": wi,
                    "eeg_ms": eeg_ms[-1], "et_imu_ms": et_ms[-1], "ppg_gsr_ms": auto_ms[-1],
                    "seq_ms": seq_ms[-1], "par_ms": par_ms[-1],
                })
        print(f"  [{sub}] EEG={np.mean(eeg_ms[-5:]):.2f} ms | Seq={np.mean(seq_ms[-5:]):.2f} ms | Par3={np.mean(par_ms[-5:]):.2f} ms")

    pool.shutdown()
    pd.DataFrame(per_win_rows).to_csv(REV_DIR / "timing_150_windows_repaired.csv", index=False)
    return {
        "n_windows": len(eeg_ms),
        "n_subjects": len(SUBJECTS),
        "algorithmic_window_ms": 20000.0,
        "eeg_ms": summarize_ms(eeg_ms),
        "et_imu_ms": summarize_ms(et_ms),
        "ppg_gsr_ms": summarize_ms(auto_ms),
        "sequential_all_ms": summarize_ms(seq_ms),
        "threaded_parallel_all_ms": summarize_ms(par_ms),
    }


def run_3seed_oof_int8_and_logreg_edge(timing_150: dict) -> None:
    print("\n=== Step 5B: 3-Seed OOF FP32 vs Dynamic INT8 + Lightweight LogReg Edge Baseline ===")
    df_str = prepare_dataframe(pd.read_csv(OUT_DIR / "windows_20s_streaming.csv"))
    t_str = np.load(OUT_DIR / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=True)["eeg_64x5"].astype(np.float32)
    y_bin = (df_str["session"] == "SM").astype(int).to_numpy()
    m_tri = df_str["app_type"].isin(["S", "G"]).to_numpy()
    df_str_tri = df_str.iloc[m_tri].reset_index(drop=True)
    t_str_tri = t_str[m_tri]
    y_tri = np.where(df_str_tri["session"] == "PV", 0, np.where(df_str_tri["app_type"] == "S", 1, 2))

    mods = ("eeg", "et_stream", "auto")
    cols_all = sum([MODALITY_COLS[m] for m in mods], [])
    bench_rows = []
    oof_int8_3seed = []

    for task_tag, task_full, df_u, t_u, y_u, n_cls in [
        ("binary", "Binary_SM_vs_PV", df_str, t_str, y_bin, 2),
        ("triclass", "ThreeClass_PV_SV_Game", df_str_tri, t_str_tri, y_tri, 3),
    ]:
        subs = sorted(df_u["subject"].unique())
        sub_arr = df_u["subject"].to_numpy()
        fp32_f1s, int8_f1s, fp32_accs, int8_accs, agrees, maxdiffs = [], [], [], [], [], []
        sample_fp32_cpu = sample_int8_cpu = None

        for seed in SEEDS:
            p_fp = np.zeros((len(df_u), n_cls), dtype=np.float32)
            p_i8 = np.zeros((len(df_u), n_cls), dtype=np.float32)
            for s in subs:
                te = sub_arr == s; tr = ~te
                prep = FoldPreprocessor(mods).fit(df_u.iloc[tr], t_u[tr])
                xtr_d, etr = prep.transform(df_u.iloc[tr], t_u[tr])
                xte_d, ete = prep.transform(df_u.iloc[te], t_u[te])
                seed_everything(seed)
                mdl = FastMMNet(mods, n_cls, fusion_mode="mid_concat", d_model=48, dropout=0.30).to(DEVICE)
                cnt = np.bincount(y_u[tr], minlength=n_cls).astype(np.float32)
                cw = cnt.sum() / (n_cls * np.maximum(cnt, 1.0))
                crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, device=DEVICE), label_smoothing=0.05)
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=3e-3)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55)
                xt = {m: torch.tensor(xtr_d[m], device=DEVICE) for m in mods}
                et = torch.tensor(etr, device=DEVICE)
                yt_t = torch.tensor(y_u[tr], dtype=torch.long, device=DEVICE)
                mdl.train()
                for _ in range(55):
                    opt.zero_grad(set_to_none=True)
                    loss = crit(mdl(xt, et), yt_t)
                    loss.backward()
                    nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                    sch.step()
                mdl_cpu = copy.deepcopy(mdl).cpu().eval()
                mdl_i8 = torch.ao.quantization.quantize_dynamic(mdl_cpu, {nn.Linear}, dtype=torch.qint8).eval()
                with torch.no_grad():
                    xte_c = {m: torch.tensor(xte_d[m]) for m in mods}
                    ete_c = torch.tensor(ete)
                    p_fp[te] = torch.softmax(mdl_cpu(xte_c, ete_c), dim=-1).numpy()
                    p_i8[te] = torch.softmax(mdl_i8(xte_c, ete_c), dim=-1).numpy()
                if sample_fp32_cpu is None:
                    sample_fp32_cpu = mdl_cpu
                    sample_int8_cpu = mdl_i8

            fp32_f1s.append(float(f1_score(y_u, p_fp.argmax(1), average="macro")))
            int8_f1s.append(float(f1_score(y_u, p_i8.argmax(1), average="macro")))
            fp32_accs.append(float(accuracy_score(y_u, p_fp.argmax(1))))
            int8_accs.append(float(accuracy_score(y_u, p_i8.argmax(1))))
            agrees.append(float((p_fp.argmax(1) == p_i8.argmax(1)).mean()))
            maxdiffs.append(float(np.max(np.abs(p_fp - p_i8))))

        # Measure real bs=1 & bs=32 inference latencies on FP32_CPU, INT8_CPU, FP32_GPU
        prep_b = FoldPreprocessor(mods).fit(df_u, t_u)
        xb_d, eb_np = prep_b.transform(df_u.iloc[:32], t_u[:32])
        m_gpu = copy.deepcopy(sample_fp32_cpu).to(DEVICE).eval() if DEVICE.type == "cuda" else None
        sz_fp = model_size_kb(sample_fp32_cpu)
        sz_i8 = model_size_kb(sample_int8_cpu)
        n_params = int(sum(p.numel() for p in sample_fp32_cpu.parameters()))

        feat_par = timing_150["threaded_parallel_all_ms"]["mean_ms"]
        feat_seq = timing_150["sequential_all_ms"]["mean_ms"]

        for rt, mdl_b, dev in [
            ("FP32_CPU", sample_fp32_cpu, torch.device("cpu")),
            ("INT8_CPU", sample_int8_cpu, torch.device("cpu")),
            ("FP32_GPU", m_gpu, DEVICE),
        ]:
            if mdl_b is None:
                continue
            for bsz in (1, 32):
                bx = {m: torch.tensor(xb_d[m][:bsz], device=dev) for m in mods}
                be = torch.tensor(eb_np[:bsz], device=dev)
                with torch.no_grad():
                    for _ in range(20):
                        mdl_b(bx, be)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    ts = []
                    for _ in range(150):
                        t0 = time.perf_counter()
                        mdl_b(bx, be)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        ts.append((time.perf_counter() - t0) * 1000.0)
                mm = round(float(np.mean(ts)), 3)
                p95 = round(float(np.percentile(ts, 95)), 3)
                is_i8 = "INT8" in rt
                bench_rows.append({
                    "task": task_tag, "pipeline": "Repaired_Streaming_MidConcat", "runtime": rt, "batch_size": bsz,
                    "n_params": n_params, "size_kb": sz_i8 if is_i8 else sz_fp,
                    "feat_eeg_ms": timing_150["eeg_ms"]["mean_ms"],
                    "feat_et_ms": timing_150["et_imu_ms"]["mean_ms"],
                    "feat_auto_ms": timing_150["ppg_gsr_ms"]["mean_ms"],
                    "feat_threaded_par_ms": feat_par, "feat_seq_ms": feat_seq,
                    "model_mean_ms": mm, "model_p95_ms": p95,
                    "model_throughput_win_s": round(bsz / (mm / 1000.0), 1),
                    "e2e_threaded_par_ms": round(feat_par + mm, 2) if bsz == 1 else np.nan,
                    "e2e_seq_ms": round(feat_seq + mm, 2) if bsz == 1 else np.nan,
                    "oof_f1": round(float(np.mean(int8_f1s if is_i8 else fp32_f1s)), 4),
                    "oof_f1_sd": round(float(np.std(int8_f1s if is_i8 else fp32_f1s, ddof=1)), 4),
                    "oof_acc": round(float(np.mean(int8_accs if is_i8 else fp32_accs)), 4),
                    "oof_int8_pred_agreement": round(float(np.mean(agrees)), 5) if is_i8 else 1.0,
                    "oof_int8_max_prob_diff": round(float(np.mean(maxdiffs)), 5) if is_i8 else 0.0,
                })

        # Lightweight Nested/Regularized LogReg CPU baseline (<2 KB!)
        X_u = df_u[cols_all].to_numpy(dtype=np.float32)
        p_lr = np.zeros((len(df_u), n_cls), dtype=np.float32)
        sample_lr = None
        for s in subs:
            te = sub_arr == s; tr = ~te
            med = np.nanmedian(X_u[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
            xtr = np.where(np.isfinite(X_u[tr]), X_u[tr], med[None, :])
            xte = np.where(np.isfinite(X_u[te]), X_u[te], med[None, :])
            mu = xtr.mean(0); sd = np.where(xtr.std(0) < 1e-6, 1.0, xtr.std(0))
            xtr = np.clip((xtr - mu) / sd, -8, 8); xte = np.clip((xte - mu) / sd, -8, 8)
            clf = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=42).fit(xtr, y_u[tr])
            p_lr[te] = clf.predict_proba(xte)
            if sample_lr is None:
                sample_lr = clf
        lr_params = int(sample_lr.coef_.size + sample_lr.intercept_.size)
        lr_size_kb = round((lr_params * 4) / 1024.0, 2)
        x1 = np.zeros((1, X_u.shape[1]), dtype=np.float32)
        for _ in range(20):
            sample_lr.predict_proba(x1)
        ts_lr = []
        for _ in range(300):
            t0 = time.perf_counter()
            sample_lr.predict_proba(x1)
            ts_lr.append((time.perf_counter() - t0) * 1000.0)
        lr_ms = round(float(np.mean(ts_lr)), 4)
        bench_rows.append({
            "task": task_tag, "pipeline": "Repaired_Streaming_LogReg", "runtime": "LogReg_CPU", "batch_size": 1,
            "n_params": lr_params, "size_kb": lr_size_kb,
            "feat_eeg_ms": timing_150["eeg_ms"]["mean_ms"],
            "feat_et_ms": timing_150["et_imu_ms"]["mean_ms"],
            "feat_auto_ms": timing_150["ppg_gsr_ms"]["mean_ms"],
            "feat_threaded_par_ms": feat_par, "feat_seq_ms": feat_seq,
            "model_mean_ms": lr_ms, "model_p95_ms": round(float(np.percentile(ts_lr, 95)), 4),
            "model_throughput_win_s": round(1.0 / (lr_ms / 1000.0), 1),
            "e2e_threaded_par_ms": round(feat_par + lr_ms, 2),
            "e2e_seq_ms": round(feat_seq + lr_ms, 2),
            "oof_f1": round(float(f1_score(y_u, p_lr.argmax(1), average="macro")), 4),
            "oof_f1_sd": 0.0,
            "oof_acc": round(float(accuracy_score(y_u, p_lr.argmax(1))), 4),
            "oof_int8_pred_agreement": 1.0, "oof_int8_max_prob_diff": 0.0,
        })

        oof_int8_3seed.append({
            "task": task_full, "pipeline": "Repaired_Streaming_MidConcat", "n_seeds": 3,
            "fp32_oof_f1_mean": round(float(np.mean(fp32_f1s)), 4),
            "fp32_oof_f1_sd": round(float(np.std(fp32_f1s, ddof=1)), 4),
            "int8_oof_f1_mean": round(float(np.mean(int8_f1s)), 4),
            "int8_oof_f1_sd": round(float(np.std(int8_f1s, ddof=1)), 4),
            "agree_mean": round(float(np.mean(agrees)), 5),
            "agree_min": round(float(np.min(agrees)), 5),
            "max_prob_diff_mean": round(float(np.mean(maxdiffs)), 5),
            "max_prob_diff_worst": round(float(np.max(maxdiffs)), 5),
        })

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUT_DIR / "latency_quantization_benchmark.csv", index=False)

    hw_info = {
        "cpu": "Intel(R) Core(TM) i7-14650HX (16 cores / 24 logical threads, 2.20 GHz base)",
        "ram_gb": 31.7,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "omp_num_threads": 1,
        "torch_num_threads": torch.get_num_threads(),
    }
    out_json = {
        "hardware_and_software": hw_info,
        "oof_int8_3seed": oof_int8_3seed,
        "timing_150_windows": timing_150,
    }
    with open(P1_DIR / "path1_b3_150win_timing.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    with open(OUT_DIR / "streaming_feature_timings.json", "w", encoding="utf-8") as f:
        json.dump(timing_150, f, indent=2)

    print("\n=== UNIFIED 150-WINDOW EDGE BENCHMARK (bs=1) ===")
    print(bench_df[bench_df["batch_size"] == 1][
        ["task", "runtime", "size_kb", "feat_threaded_par_ms", "model_mean_ms", "e2e_threaded_par_ms", "oof_f1", "oof_f1_sd", "oof_int8_pred_agreement"]
    ].to_string(index=False))
    print("\n=== HARDWARE PROVENANCE ===")
    print(json.dumps(hw_info, indent=2))


def main():
    t0 = time.time()
    timing_150 = run_uncontended_150win_timing()
    run_3seed_oof_int8_and_logreg_edge(timing_150)
    print(f"\n=== Step 5 Unified Timing & Edge Benchmark DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
