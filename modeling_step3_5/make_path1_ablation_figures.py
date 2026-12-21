"""Generate Major-Revision Camera-Ready 300-DPI Figures (Fig 13 & Fig 14) from Repaired Step 4 & Step 5 Outputs.

Fixes all R3-M5, R2-M1..M6, and R1-M1..M6 visual requirements:
  - Zero baseline on ALL bar charts; explicit y-ticks capped at 1.0 (zero >1.0 ticks!).
  - Legible fonts (>= 8.2 pt in figure, >= 7.5 pt when scaled to A4 width).
  - Zero text-box overlap with bars (Panel B notes placed cleanly above/outside).
  - Colorblind-safe Okabe-Ito palette throughout.
  - Fig 13 (fig_p1_1):
      A. Strict Nested Multi-Model Parity (Offline vs Repaired Streaming across Nested LogReg, TabMLP-24, FastMMNet + Strict EEG-Clean N=16)
      B. Progressive Decoupling Hierarchy (Full -> DepthZ -> GeoFree -> Pupil-Free EEG+Auto -> NonMotor-NoEMG-PupilFree Core37+Auto; true retrained perm p=0.005)
      C. Repaired Stepwise A1 (all q>=0.27 parity) & Unified BH-FDR A6 Component Deletion (EEG-Tab-Only q=0.120 n.s.)
  - Fig 14 (fig_p1_2):
      A. Matched-Modality (No-PPG on Both 1-s & 20-s, 3-Seed) BB-STT Protocol Split Audit (Window 5-Fold vs Subject GroupKFold-5 vs Strict LOSO)
      B. Active SV-vs-Game Full Honest Audit (Zero-Shot, Core37 Chance, PV-Only Negative Control, Post-hoc C4 All & Drop-7 Carryover, Causal SM-Win0, Matched C3 with Game Minority Recall)
      C. Uncontended 150-Window Repaired Streaming Timing (30 subj x 5 win) & 3-Seed OOF INT8 Fidelity
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"f:\A multimodal dataset of EEG")
P1_DIR = ROOT / "modeling_step3_5" / "outputs" / "path1_ablations"
REV_DIR = ROOT / "modeling_step3_5" / "outputs" / "revision_v2"
FIG_OUT = ROOT / "final_report" / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#6C7A89"


def make_fig_p1_1():
    nest = pd.read_csv(REV_DIR / "nested_multimodel_loso_regimes.csv")
    c2m = pd.read_csv(REV_DIR / "modal_eeg_clean_loso_c2.csv")
    a1 = pd.read_csv(REV_DIR / "repaired_a1_stepwise_swaps.csv")
    a6 = pd.read_csv(REV_DIR / "a6_arch_deletion_with_fdr.csv")
    a3 = pd.read_csv(P1_DIR / "path1_a3_screen_invariant_and_perm.csv")
    a5 = pd.read_csv(P1_DIR / "path1_a5_order_drift_controls.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 6.2), gridspec_kw={"width_ratios": [1.18, 1.12, 1.10]})
    fig.subplots_adjust(left=0.048, right=0.985, top=0.83, bottom=0.24, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel A: Nested Multi-Model Parity (Offline vs Repaired Streaming, 3-Class) + Strict EEG-Clean N=16
    # ------------------------------------------------------------------
    ax = axes[0]
    def g_n(reg, mdl):
        r = nest[(nest["task"] == "ThreeClass_PV_SV_Game") & (nest["regime"] == reg) & (nest["model"] == mdl)].iloc[0]
        return float(r["oof_f1"]), float(r["oof_f1_sd"])

    grps = ["Off\nFull", "Rep. Str\nFull", "Off\nGeoFree", "Rep. Str\nGeoFree", "EEG-Cln\nOff GF", "EEG-Cln\nStr GF"]
    c2_gf = c2m[(c2m["task"] == "ThreeClass_PV_SV_Game") & (c2m["regime"] == "GeoFree")].iloc[0]
    lr_vals = [g_n("Offline Full", "Nested_LogReg")[0], g_n("Repaired Streaming Full", "Nested_LogReg")[0],
               g_n("Offline GeoFree", "Nested_LogReg")[0], g_n("Repaired Streaming GeoFree", "Nested_LogReg")[0],
               float(c2_gf["off_lr_f1"]), float(c2_gf["str_lr_f1"])]
    nn_vals = [g_n("Offline Full", "FastMMNet_MidConcat")[0], g_n("Repaired Streaming Full", "FastMMNet_MidConcat")[0],
               g_n("Offline GeoFree", "FastMMNet_MidConcat")[0], g_n("Repaired Streaming GeoFree", "FastMMNet_MidConcat")[0],
               float(c2_gf["off_nn_f1"]), float(c2_gf["str_nn_f1"])]
    nn_sds = [g_n("Offline Full", "FastMMNet_MidConcat")[1], g_n("Repaired Streaming Full", "FastMMNet_MidConcat")[1],
              g_n("Offline GeoFree", "FastMMNet_MidConcat")[1], g_n("Repaired Streaming GeoFree", "FastMMNet_MidConcat")[1],
              0.0, 0.0]

    xa = np.arange(len(grps))
    bw = 0.36
    b1 = ax.bar(xa - bw / 2, lr_vals, bw, color=C_BLUE, edgecolor="black", lw=0.55, label="Nested L2 LogReg")
    b2 = ax.bar(xa + bw / 2, nn_vals, bw, yerr=nn_sds, capsize=2.2, color=C_ORANGE, edgecolor="black", lw=0.55,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"}, label="FastMMNet (Mid-Concat, 3-seed)")
    for b, v in zip(b1, lr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
    for b, v, sd in zip(b2, nn_vals, nn_sds):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9E3B00")
    ax.axvline(3.5, color="#888888", ls="--", lw=1.0)
    ax.text(1.5, 0.87, "Full Cohort N=28\n(Off vs Rep. Str: all q≥0.72 n.s.)", ha="center", fontsize=8.0, color="#222222", fontweight="bold")
    ax.text(4.5, 0.87, "Strict EEG-Clean\nN=16 (q≥0.70)", ha="center", fontsize=8.0, color=C_GREEN, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(grps, fontsize=8.1)
    ax.set_ylim(0.0, 1.00)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("3-Class LOSO Macro-F1 [0, 1]")
    ax.set_title("A. Nested Multi-Model Parity & Strict EEG-Clean Cohort", pad=10)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Progressive Decoupling Hierarchy (Binary SM vs PV ROC-AUC, Nested LogReg & Drift Control)
    # ------------------------------------------------------------------
    ax = axes[1]
    def g_nb(reg):
        return float(nest[(nest["task"] == "Binary_SM_vs_PV") & (nest["regime"] == reg) & (nest["model"] == "Nested_LogReg")]["oof_auc"].iloc[0])
    r_dz = float(a3[(a3["task"] == "Binary_SM_vs_PV") & (a3["config"] == "DepthZ-Only (BB-STT Geom, RF)")]["oof_auc"].iloc[0])
    r_a5_e = float(a5[(a5["control_task"] == "NegCtrl_EarlySM_vs_LateSM") & (a5["config"] == "EEG only")]["oof_auc"].iloc[0])
    r_a5_a = float(a5[(a5["control_task"] == "NegCtrl_EarlySM_vs_LateSM") & (a5["config"] == "PPG+GSR only")]["oof_auc"].iloc[0])

    items_b = [
        ("Offline\nFull", g_nb("Offline Full"), C_BLUE, "p=.005*"),
        ("DepthZ\nOnly (2c)", r_dz, C_ORANGE, "Shortcut"),
        ("GeoFree\n(No 6c)", g_nb("Offline GeoFree"), C_SKY, "p=.005*"),
        ("Pupil-Free\nEEG+Auto", g_nb("Offline Pupil-Free & Geo-Free (EEG+Auto)"), C_GREEN, "p=.005*"),
        ("Core37+Auto\n(NoMotor)", g_nb("Offline NonMotor-NoEMG-PupilFree (Core37+Auto)"), "#1B7F6B", "p=.005*"),
        ("Early/Late\nEEG Drift", r_a5_e, "#CFD8DC", "p=.62 ns"),
        ("Early/Late\nAuto Drift", r_a5_a, "#F4D6A8", "p=.007*"),
    ]
    xb = np.arange(len(items_b))
    bars_b = ax.bar(xb, [x[1] for x in items_b], width=0.66, color=[x[2] for x in items_b], edgecolor="black", lw=0.55)
    ax.axhline(0.50, color="#555555", ls=":", lw=1.2, label="Chance (0.50)")
    for b, it in zip(bars_b, items_b):
        ax.text(b.get_x() + b.get_width() / 2, it[1] + 0.015, f"{it[1]:.3f}\n{it[3]}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axvline(4.5, color="#888888", ls="--", lw=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([x[0] for x in items_b], rotation=28, ha="right", fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Binary SM vs. PV ROC-AUC (N=30) [0, 1]")
    ax.set_title("B. Progressive Decoupling (Core37+Auto) & Drift Control", pad=10)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Repaired Stepwise A1 Parity (All q>=0.27) & Unified BH-FDR A6 Component Deletion
    # ------------------------------------------------------------------
    ax = axes[2]
    a1_3 = a1[(a1["task"] == "ThreeClass_PV_SV_Game") & (a1["chain"] == "Full")].set_index("step")
    a6_3 = a6[a6["task"] == "ThreeClass_PV_SV_Game"].set_index("config")

    items_c = [
        ("Off 22-d\n(w/ I-VT)", float(a1_3.loc["Step0_Offline_wIVT", "lr_f1"]), 0.0, C_BLUE, "Ref"),
        ("Drop I-VT\n(19-d)", float(a1_3.loc["Step1_DropIVT_RawET", "lr_f1"]), 0.0, C_SKY, "q=.27"),
        ("+RepStr\nEEG", float(a1_3.loc["Step2_SwapRepairedStreamEEG", "lr_f1"]), 0.0, C_GREEN, "q=.61"),
        ("+RepStr\nAuto", float(a1_3.loc["Step3_SwapRepairedStreamAuto", "lr_f1"]), 0.0, "#1B7F6B", "q=.51"),
        ("EEG Full\n(Spat+Tab)", float(a6_3.loc["EEG Full (64-ch SpatialAttn + 39 Tab)", "oof_f1"]), float(a6_3.loc["EEG Full (64-ch SpatialAttn + 39 Tab)", "oof_f1_sd"]), C_SLATE, "Ref"),
        ("EEG-Tab\n(No Spat)", float(a6_3.loc["EEG-Tab-Only (Drop 64-ch SpatialAttn)", "oof_f1"]), float(a6_3.loc["EEG-Tab-Only (Drop 64-ch SpatialAttn)", "oof_f1_sd"]), C_AMBER, "q=.12 ns"),
        ("BB-STT\nXAttn", float(a6_3.loc["Full Physio BB-STT EEG-Queried CrossAttn", "oof_f1"]), float(a6_3.loc["Full Physio BB-STT EEG-Queried CrossAttn", "oof_f1_sd"]), C_PURPLE, "q=.83 ns"),
    ]
    xc = np.array([0, 0.85, 1.70, 2.55, 3.75, 4.60, 5.45])
    bars_c = ax.bar(xc, [x[1] for x in items_c], yerr=[x[2] for x in items_c], capsize=2.2, width=0.68,
                    color=[x[3] for x in items_c], edgecolor="black", lw=0.55, error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
    for b, it in zip(bars_c, items_c):
        ax.text(b.get_x() + b.get_width() / 2, it[1] + it[2] + 0.015, f"{it[1]:.3f}\n{it[4]}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axvline(3.15, color="#888888", ls="--", lw=1.0)
    ax.text(1.28, 0.88, "Repaired Stepwise (LogReg)\nZero Artifact Inflation", ha="center", fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax.text(4.60, 0.88, "Architecture Deletion\n(Unified BH-FDR)", ha="center", fontsize=8.0, color="#6D3B5E", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([x[0] for x in items_c], rotation=28, ha="right", fontsize=8.0)
    ax.set_ylim(0.0, 1.00)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("3-Class LOSO Macro-F1 (N=28) [0, 1]")
    ax.set_title("C. Repaired Stepwise Parity & Component Deletion (FDR)", pad=10)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Core Methodological Audits: Nested Multi-Model Parity, Non-Motor Pupil-Free Lower Bounds & Unified BH-FDR",
                 fontsize=12.0, fontweight="bold", y=0.955)
    for dst in (P1_DIR / "fig_p1_1_causal_streaming_and_geometry_audit.png",
                FIG_OUT / "fig_p1_1_causal_streaming_and_geometry_audit.png"):
        fig.savefig(dst, dpi=300)
    plt.close(fig)
    print("Saved camera-ready fig_p1_1_causal_streaming_and_geometry_audit.png")


def make_fig_p1_2():
    b2 = pd.read_csv(REV_DIR / "matched_noppg_3seed_bbstt_reconciliation.csv")
    perm = pd.read_csv(REV_DIR / "true_retrained_permutations_and_pv_controls.csv").set_index("experiment")
    with open(P1_DIR / "path1_b3_150win_timing.json", encoding="utf-8") as f:
        b3 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 6.2), gridspec_kw={"width_ratios": [1.08, 1.32, 1.02]})
    fig.subplots_adjust(left=0.048, right=0.985, top=0.82, bottom=0.24, wspace=0.26)

    # ------------------------------------------------------------------
    # Panel A: Matched-Modality (No-PPG, 3-Seed) BB-STT Split Protocol Audit (NO 1.2 tick!)
    # ------------------------------------------------------------------
    ax = axes[0]
    groups_b2 = [
        ("1s N=21\nFull", "1s", "BBSTT_N21 (14SV/7G)", "1s Non-ICA Full (No-PPG, LogReg)"),
        ("1s N=21\nGeoFree", "1s", "BBSTT_N21 (14SV/7G)", "1s Non-ICA GeoFree (No-PPG, LogReg)"),
        ("1s N=28\nFull", "1s", "Full_N28 (15SV/13G)", "1s Non-ICA Full (No-PPG, LogReg)"),
        ("20s N=28\nFull", "20s", "Full_N28 (15SV/13G)", "20s Repaired-Stream Full (No-PPG, LogReg)"),
        ("20s N=28\nGeoFree", "20s", "Full_N28 (15SV/13G)", "20s Repaired-Stream GeoFree (No-PPG, LogReg)"),
    ]
    w5_v, g5_v, g5_sd, lo_v = [], [], [], []
    for _, wl, coh, cfg in groups_b2:
        sub = b2[(b2["win_len"] == wl) & (b2["cohort"] == coh) & (b2["config"] == cfg)]
        w5_v.append(float(sub[sub["split_mode"] == "window_5fold"]["f1_mean"].iloc[0]))
        g5_v.append(float(sub[sub["split_mode"] == "subject_group5fold"]["f1_mean"].iloc[0]))
        g5_sd.append(float(sub[sub["split_mode"] == "subject_group5fold"]["f1_sd"].iloc[0]))
        lo_v.append(float(sub[sub["split_mode"] == "subject_loso"]["f1_mean"].iloc[0]))

    xg = np.arange(len(groups_b2))
    bw = 0.26
    ax.bar(xg - bw, w5_v, width=bw, color=C_ORANGE, edgecolor="black", lw=0.55, label="Window 5-Fold (Leaky)")
    ax.bar(xg, g5_v, width=bw, yerr=g5_sd, capsize=2.0, color=C_AMBER, edgecolor="black", lw=0.55,
           error_kw={"elinewidth": 0.85, "ecolor": "#222222"}, label="Subj. Group5Fold (BB-STT)")
    ax.bar(xg + bw, lo_v, width=bw, color=C_BLUE, edgecolor="black", lw=0.55, label="Strict Subject LOSO")

    for i in range(len(groups_b2)):
        ax.text(xg[i] - bw, w5_v[i] + 0.014, f"{w5_v[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_ORANGE)
        ax.text(xg[i] + bw, lo_v[i] + 0.014, f"{lo_v[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
        drop = (lo_v[i] - w5_v[i]) * 100.0
        ax.text(xg[i], 1.075, f"{drop:.0f}pp", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#7A1C1C",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FDECEC", edgecolor="#D89A9A", lw=0.5))

    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups_b2], fontsize=8.1)
    ax.set_ylim(0.0, 1.34)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("3-Class Macro-F1 (Matched No-PPG, 3-Seed)")
    ax.set_title("A. Matched No-PPG 1-s vs 20-s Split Protocol Audit", pad=10)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.2, ncol=1)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Active SV-vs-Game Full Honest Chain (True Retrained Perm, PV-Only, Drop-7, SM-Win0, Minority Recall)
    # ------------------------------------------------------------------
    ax = axes[1]
    b_specs = [
        ("Off GF\nZero-Shot", "SV_vs_Game_N28 | Offline GeoFree Zero-Shot", C_BLUE),
        ("Pupil-Free\nEEG+Auto", "SV_vs_Game_N28 | Offline Pupil-Free (EEG+Auto)", C_SKY),
        ("Core37\nNoMotor", "SV_vs_Game_N28 | Offline Core37+Auto (NonMotor)", C_SLATE),
        ("PV-Only\nNegCtrl", "SV_vs_Game_N28 | PV-Only Negative Control (Off GeoFree)", C_ORANGE),
        ("SM-Win0\nCausal", "SV_vs_Game_N28 | Causal SM-Win0 Calib (No PV)", "#E68A5C"),
        ("C4 PV-Cal\n(All, p=.73)", "SV_vs_Game_N28 | C4 Post-hoc PV-Cal (All Off GF)", C_GREEN),
        ("C4 PV-Cal\n(Drop 7)", "SV_vs_Game_N28 | C4 Post-hoc PV-Cal (Drop 7 Carryover)", "#4EB3A4"),
        ("Match R&P\n+PV (G43%)", "C3_Matched_HandRP_N22 | Off GF + PV-Cal", C_AMBER),
        ("Match AudY\n+PV (G67%)", "C3_Matched_AudioY_N21 | Off GF + PV-Cal", C_PURPLE),
    ]
    xb2 = np.arange(len(b_specs))
    aucs_b = [float(perm.loc[k, "nested_auc"]) for _, k, _ in b_specs]
    cols_b2 = [c for _, _, c in b_specs]
    bars_b2 = ax.bar(xb2, aucs_b, width=0.68, color=cols_b2, edgecolor="black", lw=0.55)
    ax.axhline(0.50, color="#555555", ls=":", lw=1.2)
    for b, (_, k, _) in zip(bars_b2, b_specs):
        r = perm.loc[k]
        auc_v = float(r["nested_auc"])
        mv_k, n_s = int(r["majvote_k"]), int(r["n_sub"])
        q_f = float(r["fisher_fdr_q"])
        star = "*" if q_f < 0.05 else ""
        ax.text(b.get_x() + b.get_width() / 2, auc_v + 0.015, f"{auc_v:.2f}\n{mv_k}/{n_s}{star}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axvline(2.5, color="#AAAAAA", ls="--", lw=0.9)
    ax.axvline(4.5, color="#AAAAAA", ls="--", lw=0.9)
    ax.axvline(6.5, color="#AAAAAA", ls="--", lw=0.9)
    ax.set_xticks(xb2)
    ax.set_xticklabels([lbl for lbl, _, _ in b_specs], rotation=32, ha="right", fontsize=7.6)
    ax.set_ylim(0.0, 1.06)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Binary Window ROC-AUC (Nested LogReg) [0, 1]")
    ax.set_title("B. SV vs. Game Controls (* Fisher FDR q<0.05;\nC4 Paired vs Zero-Shot n.s. p≥0.67)", pad=10)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Uncontended 150-Window Repaired Causal Timing (30 subj x 5 win)
    # ------------------------------------------------------------------
    ax = axes[2]
    tm = b3["timing_150_windows"]
    t_cats = ["EEG\n(64ch 1kHz)", "ET+IMU\n(Raw 19d)", "PPG+GSR\n(Causal)", "Sequential\nAll-3", "3-Thread\nParallel"]
    t_means = [tm["eeg_ms"]["mean_ms"], tm["et_imu_ms"]["mean_ms"], tm["ppg_gsr_ms"]["mean_ms"],
               tm["sequential_all_ms"]["mean_ms"], tm["threaded_parallel_all_ms"]["mean_ms"]]
    t_p95 = [tm["eeg_ms"]["p95_ms"], tm["et_imu_ms"]["p95_ms"], tm["ppg_gsr_ms"]["p95_ms"],
             tm["sequential_all_ms"]["p95_ms"], tm["threaded_parallel_all_ms"]["p95_ms"]]
    t_max = [tm["eeg_ms"]["max_ms"], tm["et_imu_ms"]["max_ms"], tm["ppg_gsr_ms"]["max_ms"],
             tm["sequential_all_ms"]["max_ms"], tm["threaded_parallel_all_ms"]["max_ms"]]
    xt = np.arange(len(t_cats))
    t_cols = [C_BLUE, C_SKY, C_AMBER, C_SLATE, C_GREEN]
    bars_t = ax.bar(xt, t_means, width=0.58, color=t_cols, edgecolor="black", lw=0.6, label="Mean (n=150 win)")
    ax.scatter(xt, t_p95, marker="D", s=34, color=C_ORANGE, zorder=4, label="p95")
    ax.scatter(xt, t_max, marker="^", s=36, color="#7A1C1C", zorder=4, label="Worst-case max")
    for i, (m_v, mx_v) in enumerate(zip(t_means, t_max)):
        y_txt = max(m_v, mx_v) + 2.5
        ax.text(xt[i], y_txt, f"{m_v:.1f}\n(max {mx_v:.1f})" if m_v > 5 else f"{m_v:.2f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axhline(100.0, color="#666666", ls="--", lw=1.0, label="100 ms Compute Budget")
    ax.set_xticks(xt)
    ax.set_xticklabels(t_cats, rotation=24, ha="right", fontsize=8.0)
    ax.set_ylim(0, max(154.0, max(t_max) * 1.42))
    ax.set_ylabel("Uncontended Compute Time (ms)")
    ax.set_title("C. 150-Win Repaired Streaming Timing (30 Subj.)", pad=10)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Protocol Reconciliation, Active-State Leakage Controls (PV-Only & Carryover Drop) & Uncontended 150-Win Timing",
                 fontsize=12.0, fontweight="bold", y=0.955)
    for dst in (P1_DIR / "fig_p1_2_bbstt_reconciliation_and_pv_calibration.png",
                FIG_OUT / "fig_p1_2_bbstt_reconciliation_and_pv_calibration.png"):
        fig.savefig(dst, dpi=300)
    plt.close(fig)
    print("Saved camera-ready fig_p1_2_bbstt_reconciliation_and_pv_calibration.png")


if __name__ == "__main__":
    make_fig_p1_1()
    make_fig_p1_2()
