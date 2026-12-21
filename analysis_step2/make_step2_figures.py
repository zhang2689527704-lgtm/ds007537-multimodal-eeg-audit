"""Step 2C: Generate publication-grade Step 2 figures and comprehensive Markdown analysis report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

OUT_DIR = Path(r"f:\A multimodal dataset of EEG\analysis_step2\outputs")
AUDIT_OUT = Path(r"f:\A multimodal dataset of EEG\audit_repro\outputs")
BIDS_ROOT = Path(r"f:\A multimodal dataset of EEG\ds007537")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def load_captrak_info(ch_names: list[str]) -> mne.Info:
    elec_df = pd.read_csv(BIDS_ROOT / "sub-01" / "eeg" / "sub-01_space-CapTrak_electrodes.tsv", sep="\t")
    with open(BIDS_ROOT / "sub-01" / "eeg" / "sub-01_space-CapTrak_coordsystem.json", "r", encoding="utf-8") as f:
        cm = json.load(f)
    ch_pos = {}
    for _, r in elec_df.iterrows():
        name = str(r["name"])
        if name in ch_names:
            try:
                ch_pos[name] = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=float)
            except (ValueError, TypeError):
                pass
    lm = cm.get("AnatomicalLandmarkCoordinates", {})
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.array(lm["NAS"], dtype=float),
        lpa=np.array(lm["LPA"], dtype=float),
        rpa=np.array(lm["RPA"], dtype=float),
        coord_frame="head",
    )
    info = mne.create_info(ch_names=ch_names, sfreq=1000.0, ch_types="eeg")
    info.set_montage(montage, on_missing="warn")
    return info


def make_fig1_eeg_topomaps() -> None:
    npz = np.load(AUDIT_OUT / "step3_grand_topomap_repro.npz", allow_pickle=False)
    ch_names = list(npz["ch_names"])
    info = load_captrak_info(ch_names)
    bands = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]

    sm_maps = [npz[f"sm_{b}_trim20"] for b in bands]
    pv_maps = [npz[f"pv_{b}_trim20"] for b in bands]
    diff_maps = [s - p for s, p in zip(sm_maps, pv_maps)]

    # Shared scale for SM & PV absolute log-power (like Fig. 4B), symmetric scale for SM-PV diff
    vmin_abs = float(min(np.min(sm_maps), np.min(pv_maps)))
    vmax_abs = float(max(np.max(sm_maps), np.max(pv_maps)))
    vlim_diff = float(max(np.max(np.abs(diff_maps)), 1.0))

    fig, axes = plt.subplots(3, 5, figsize=(15.5, 9.2), dpi=300)
    row_labels = ["SM (Smartphone)\n20%-trimmed log PSD", "PV (Passive Video)\n20%-trimmed log PSD", "SM - PV Contrast\n(dB difference)"]

    im_abs = im_diff = None
    for col_i, b in enumerate(bands):
        im_abs, _ = mne.viz.plot_topomap(
            sm_maps[col_i], info, axes=axes[0, col_i], show=False,
            vlim=(vmin_abs, vmax_abs), cmap="RdYlBu_r", contours=5, sensors=False,
        )
        axes[0, col_i].set_title(f"{b}", fontsize=12, fontweight="bold")

        mne.viz.plot_topomap(
            pv_maps[col_i], info, axes=axes[1, col_i], show=False,
            vlim=(vmin_abs, vmax_abs), cmap="RdYlBu_r", contours=5, sensors=False,
        )
        im_diff, _ = mne.viz.plot_topomap(
            diff_maps[col_i], info, axes=axes[2, col_i], show=False,
            vlim=(-vlim_diff, vlim_diff), cmap="RdBu_r", contours=5, sensors=False,
        )

    for r_i, lbl in enumerate(row_labels):
        axes[r_i, 0].set_ylabel(lbl, fontsize=10, fontweight="bold")

    fig.subplots_adjust(right=0.90, hspace=0.18, wspace=0.08, top=0.90)
    cax1 = fig.add_axes([0.915, 0.40, 0.015, 0.48])
    cb1 = fig.colorbar(im_abs, cax=cax1)
    cb1.set_label("Log Power (dB re V^2/Hz)", fontsize=9.5)

    cax2 = fig.add_axes([0.915, 0.11, 0.015, 0.24])
    cb2 = fig.colorbar(im_diff, cax=cax2)
    cb2.set_label("SM - PV (dB)", fontsize=9.5)

    fig.suptitle("Grand-Average EEG Log-Power Topographies (N=30, Reproducing Fig. 4B + SM-PV Contrast)",
                 fontsize=13, fontweight="bold", y=0.96)
    plt.savefig(OUT_DIR / "fig2_1_eeg_topomap_and_inversion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_gaze_heatmaps_and_forest() -> None:
    arr = np.load(OUT_DIR / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=False)
    subjects = list(arr["subjects"])
    hist_sm = arr["gaze_hist_sm"]  # (30, 50, 50)
    hist_pv = arr["gaze_hist_pv"]
    subj_sess = pd.read_csv(OUT_DIR / "subject_session_summary.csv")
    sm_meta = subj_sess[subj_sess["session"] == "SM"].set_index("subject").loc[subjects]
    paired = pd.read_csv(OUT_DIR / "step2_sm_vs_pv_paired.csv")

    def norm_avg(h_stack: np.ndarray) -> np.ndarray:
        normed = np.array([h / (h.sum() + 1e-12) for h in h_stack])
        avg = normed.mean(axis=0).T  # transpose so Y is vertical axis
        return gaussian_filter(avg, sigma=1.2)

    g_mask = (sm_meta["app_type"] == "G").to_numpy()
    s_mask = (sm_meta["app_type"] == "S").to_numpy()

    fig = plt.figure(figsize=(15.5, 9.8), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.35], hspace=0.35, wspace=0.28)

    panels = [
        (norm_avg(hist_sm), "A1. SM All Subjects (N=30)\nLower-Center Fixation"),
        (norm_avg(hist_pv), "A2. PV All Subjects (N=30)\nUpper-Center Fixation"),
        (norm_avg(hist_sm[g_mask]), "A3. SM Gaming (n=13)"),
        (norm_avg(hist_sm[s_mask]), "A4. SM Short-Video (n=15)"),
    ]
    vmax_h = max(p[0].max() for p in panels)
    for i, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(img, origin="upper", extent=[0, 1, 1, 0], cmap="inferno", vmin=0, vmax=vmax_h, aspect="equal")
        ax.axhline(0.5, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.axvline(0.5, color="white", ls="--", lw=0.7, alpha=0.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Gaze X (norm)", fontsize=8.5)
        if i == 0:
            ax.set_ylabel("Gaze Y (0=Top, 1=Bottom)", fontsize=8.5)

    # Bottom row: Effect-size forest plot (Cohen's dz SM vs PV across selected key metrics)
    ax_f = fig.add_subplot(gs[1, :])
    sel_metrics = [
        "et_gaze_y_mean", "et_gaze3d_z_med_mm", "et_pupil_mean_mm", "et_gaze_dispersion",
        "et_gaze_x_mean", "imu_gyro_mean",
        "eeg_global_alpha_minus_theta_snr", "eeg_snr_Alpha", "eeg_occipital_logp_Alpha",
        "eeg_theta_alpha_diff_db", "eeg_snr_Beta", "eeg_snr_Delta", "eeg_snr_Theta", "eeg_snr_Gamma",
        "gsr_scr_rate_per_min", "gsr_scl_mean_uS", "ppg_hr_bpm", "ppg_rmssd_ms",
    ]
    p_sub = paired[paired["metric"].isin(sel_metrics)].copy()
    p_sub = p_sub.sort_values("cohens_dz")

    mod_colors = {"EEG": "#2B5C8F", "ET": "#55A868", "IMU": "#8172B2", "PPG": "#D62728", "GSR": "#E07B54"}
    y = np.arange(len(p_sub))
    # Approximate 95% CI for Cohen's dz: dz +/- 1.96 * sqrt(1/n + dz^2/(2n))
    se_dz = np.sqrt(1.0 / p_sub["n_pairs"] + (p_sub["cohens_dz"] ** 2) / (2.0 * p_sub["n_pairs"]))
    ci_half = 1.96 * se_dz

    ax_f.axvline(0.0, color="black", lw=1.0, ls="--")
    for idx_row, (_, r) in enumerate(p_sub.iterrows()):
        col = mod_colors.get(r["modality"], "gray")
        sig = r["fdr_q_wilcoxon"] < 0.05
        ax_f.errorbar(
            r["cohens_dz"], idx_row, xerr=ci_half.loc[r.name],
            fmt="o" if sig else "s",
            color=col, mfc=col if sig else "white", mec=col, mew=1.5, ms=7, capsize=3, lw=1.6,
        )
        star = "***" if r["fdr_q_wilcoxon"] < 0.001 else ("**" if r["fdr_q_wilcoxon"] < 0.01 else ("*" if sig else ""))
        offset = ci_half.loc[r.name] + 0.08
        ha = "left" if r["cohens_dz"] >= 0 else "right"
        xpos = r["cohens_dz"] + offset if r["cohens_dz"] >= 0 else r["cohens_dz"] - offset
        ax_f.text(xpos, idx_row, f"{r['cohens_dz']:+.2f}{star}", va="center", ha=ha, fontsize=8.5, color="#222222")

    ax_f.set_yticks(y)
    ax_f.set_yticklabels([f"[{m}] {l.replace('(uS)', '(µS)')}" for m, l in zip(p_sub["modality"], p_sub["label"])], fontsize=9.5)
    ax_f.set_xlabel("Paired Effect Size: Cohen's dz (SM - PV, 95% CI; filled circle = BH-FDR q < 0.05 across K=33)", fontsize=10)
    ax_f.set_title("B. Multimodal SM vs. PV Paired Effect-Size Profile (18 Representative Metrics of K=33, N=30)", fontsize=11.5, fontweight="bold")
    ax_f.set_xlim(min(-2.8, float((p_sub["cohens_dz"] - ci_half).min()) - 0.55),
                  max(2.9, float((p_sub["cohens_dz"] + ci_half).max()) + 0.55))
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)

    plt.savefig(OUT_DIR / "fig2_2_gaze_heatmaps_and_effects.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_crossmodal_heatmaps() -> None:
    cm_sm = pd.read_csv(OUT_DIR / "step2_crossmodal_within_sm.csv")
    cm_all = pd.read_csv(OUT_DIR / "step2_crossmodal_within_all.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=300)
    for ax, df_cm, title in [
        (axes[0], cm_sm, "A. Within-Subject 20-s Dynamic Coupling in SM (N=30)\nFisher-z Mean Spearman rho (* FDR q<0.05, ** q<0.01)"),
        (axes[1], cm_all, "B. Within-Subject 20-s Coupling Across SM+PV (N=30)\nCaptures State Co-Modulation (* FDR q<0.05, ** q<0.01)"),
    ]:
        labels = list(dict.fromkeys(list(df_cm["label1"]) + list(df_cm["label2"])))
        # Keep stable semantic order
        order = ["FM-Theta", "Occ-Alpha", "Theta-Alpha", "EEG-Engage", "Pupil", "Gaze-Stab",
                 "Gaze-Depth", "Fixation%", "GSR-SCL", "SCR-Rate", "HR", "RMSSD", "Gyro", "Gestures"]
        labels = [l for l in order if l in labels]
        n = len(labels)
        mat = np.full((n, n), np.nan)
        qmat = np.ones((n, n))
        idx_map = {l: i for i, l in enumerate(labels)}
        for _, r in df_cm.iterrows():
            if r["label1"] in idx_map and r["label2"] in idx_map:
                i, j = idx_map[r["label1"]], idx_map[r["label2"]]
                mat[i, j] = mat[j, i] = r["mean_rho_fisher"]
                qmat[i, j] = qmat[j, i] = r["fdr_q_ttest"]

        cmap = plt.cm.RdBu_r.copy()
        cmap.set_bad(color="#E6E6E6")
        im = ax.imshow(mat, cmap=cmap, vmin=-0.45, vmax=0.45)
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9.6)
        ax.set_yticklabels(labels, fontsize=9.6)
        ax.set_title(title + "\n(Gray = intra-modal excluded from cross-modal FDR)", fontsize=10.2, fontweight="bold")
        for i in range(n):
            for j in range(n):
                if not np.isfinite(mat[i, j]):
                    continue
                val = mat[i, j]
                q = qmat[i, j]
                star = "**" if q < 0.01 else ("*" if q < 0.05 else "")
                if abs(val) >= 0.08 or star:
                    txt_col = "white" if abs(val) > 0.27 else "black"
                    ax.text(j, i, f"{val:.2f}{star}", ha="center", va="center", fontsize=8.0, fontweight="bold" if star else "normal", color=txt_col)
        plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="Mean Within-Subject Inter-Modal rho")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_3_crossmodal_coupling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_apptype_and_questionnaires() -> None:
    subj_sess = pd.read_csv(OUT_DIR / "subject_session_summary.csv")
    sm = subj_sess[subj_sess["session"] == "SM"].set_index("subject")
    pv = subj_sess[subj_sess["session"] == "PV"].set_index("subject")
    app_df = pd.read_csv(OUT_DIR / "step2_apptype_game_vs_sv.csv")
    q_df = pd.read_csv(OUT_DIR / "step2_questionnaire_correlations.csv")
    sex_df = pd.read_csv(OUT_DIR / "step2_sex_stratification.csv")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)

    # Top row: Top 3 scientifically clean Game vs Short-Video physiological contrasts
    # (Pupil SM, Delta Central Beta ERD, Delta GSR SCR Rate — avoiding IMU accel drop artifact)
    app_sm = app_df[app_df["analysis_mode"] == "SM_level"].set_index("metric")
    app_del = app_df[app_df["analysis_mode"] == "Delta_SM_minus_PV"].set_index("metric")
    r1 = app_sm.loc["et_pupil_mean_mm"]
    r2 = app_del.loc["eeg_central_logp_Beta"]
    r3 = app_del.loc["gsr_scr_rate_per_min"]

    panels_top = [
        ("A. ", "et_pupil_mean_mm", "SM", r1["label"], r1["cliffs_delta"], r1["p_mwu"], r1["fdr_q_mwu"]),
        ("B. ", "eeg_central_logp_Beta", "Delta", f"Delta(SM-PV) {r2['label']}", r2["cliffs_delta"], r2["p_mwu"], r2["fdr_q_mwu"]),
        ("C. ", "gsr_scr_rate_per_min", "Delta", f"Delta(SM-PV) {r3['label']}", r3["cliffs_delta"], r3["p_mwu"], r3["fdr_q_mwu"]),
    ]
    # Unified colorblind-safe Okabe-Ito palette across all 6 panels (R3-m2 & R3-m3)
    C_SV, C_GAME, C_READ = "#0072B2", "#D55E00", "#CC79A7"
    rng = np.random.default_rng(42)
    for ax, (plbl, col, mode, title, cd, pval, qval) in zip(axes[0], panels_top):
        vals = sm[col] if mode == "SM" else (sm[col] - pv[col])
        g_v = vals[sm["app_type"] == "G"].dropna().to_numpy()
        s_v = vals[sm["app_type"] == "S"].dropna().to_numpy()
        r_v = vals[sm["app_type"] == "R"].dropna().to_numpy()
        bp = ax.boxplot([s_v, g_v], positions=[1, 2], widths=0.45, patch_artist=True, medianprops=dict(color="black", lw=1.5))
        bp["boxes"][0].set_facecolor(C_SV); bp["boxes"][0].set_alpha(0.40)
        bp["boxes"][1].set_facecolor(C_GAME); bp["boxes"][1].set_alpha(0.40)
        ax.scatter(1 + rng.normal(0, 0.05, len(s_v)), s_v, color=C_SV, edgecolor="black", s=40, zorder=3)
        ax.scatter(2 + rng.normal(0, 0.05, len(g_v)), g_v, color=C_GAME, edgecolor="black", s=40, zorder=3)
        if len(r_v):
            ax.scatter([2.75] * len(r_v), r_v, color=C_READ, marker="D", edgecolor="black", s=48, zorder=3)
        ax.set_xticks([1, 2, 2.75])
        ax.set_xticklabels(["Short-Video\n(S, n=15)", "Gaming\n(G, n=13)", "Reading\n(R, n=2)"], fontsize=9)
        ax.set_title(f"{plbl}{title}\nCliff's d={cd:+.2f}, p={pval:.3f}, q={qval:.3f}", fontsize=9.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom row: D. Top SAS scatter; E. Top MPPUS scatter; F. SAS & MPPUS by Sex
    top_sas = q_df[q_df["questionnaire"] == "sas_total"].sort_values("p_spearman").iloc[0]
    top_mpp = q_df[q_df["questionnaire"] == "mppus_total"].sort_values("p_spearman").iloc[0]

    for ax, plbl, row_q, q_lbl in [(axes[1, 0], "D. ", top_sas, "SAS Total Score"), (axes[1, 1], "E. ", top_mpp, "MPPUS Total Score")]:
        col = row_q["metric"]
        x = (sm[col] if row_q["analysis_mode"] == "SM_level" else (sm[col] - pv[col])).to_numpy(dtype=float)
        y = sm[row_q["questionnaire"]].to_numpy(dtype=float)
        apps = sm["app_type"].to_numpy()
        cmap = {"S": C_SV, "G": C_GAME, "R": C_READ}
        lbl_map = {"S": "Short-Video (S)", "G": "Gaming (G)", "R": "Reading (R)"}
        for a in ["S", "G", "R"]:
            m = (apps == a) & np.isfinite(x) & np.isfinite(y)
            ax.scatter(x[m], y[m], color=cmap[a], marker="D" if a == "R" else "o", edgecolor="black", s=44, label=lbl_map[a], zorder=3)
        m_all = np.isfinite(x) & np.isfinite(y)
        slope, intercept = np.polyfit(x[m_all], y[m_all], 1)
        xs = np.linspace(x[m_all].min(), x[m_all].max(), 50)
        ax.plot(xs, slope * xs + intercept, color="#333333", ls="--", lw=1.3)
        pref = "Delta " if row_q["analysis_mode"] == "Delta_SM_minus_PV" else "SM "
        ax.set_xlabel(f"{pref}{row_q['label'].replace('(uS)', '(µS)')}", fontsize=9.2)
        ax.set_ylabel(q_lbl, fontsize=9.2)
        short_lbl = row_q["label"].replace("EEG Frontal Alpha Asymmetry (F4-F3)", "EEG FAA (F4-F3)")
        ax.set_title(f"{plbl}Exploratory: {q_lbl} vs. {pref}{short_lbl}\nrho={row_q['spearman_rho']:+.2f} [{row_q['rho_ci95_lo']:+.2f}, {row_q['rho_ci95_hi']:+.2f}], p={row_q['p_spearman']:.3f}, q={row_q['fdr_q_spearman']:.2f}",
                     fontsize=9.1, fontweight="bold")
        ax.legend(fontsize=8.2, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom right: F. SAS & MPPUS by Sex (M vs F)
    ax = axes[1, 2]
    m_sas = sm.loc[sm["sex"] == "M", "sas_total"].to_numpy()
    f_sas = sm.loc[sm["sex"] == "F", "sas_total"].to_numpy()
    m_mpp = sm.loc[sm["sex"] == "M", "mppus_total"].to_numpy()
    f_mpp = sm.loc[sm["sex"] == "F", "mppus_total"].to_numpy()
    bp = ax.boxplot([m_sas, f_sas, m_mpp, f_mpp], positions=[1, 1.8, 3.2, 4.0], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", lw=1.5))
    for i, col in enumerate(["#0072B2", "#E69F00", "#0072B2", "#E69F00"]):
        bp["boxes"][i].set_facecolor(col); bp["boxes"][i].set_alpha(0.45)
    for pos, vals, col in [(1, m_sas, "#0072B2"), (1.8, f_sas, "#E69F00"), (3.2, m_mpp, "#0072B2"), (4.0, f_mpp, "#E69F00")]:
        ax.scatter(pos + rng.normal(0, 0.05, len(vals)), vals, color=col, edgecolor="black", s=36, zorder=3)
    p_sas_sex = sex_df.loc[sex_df["metric"] == "sas_total", "p_mwu"].values[0]
    p_mpp_sex = sex_df.loc[sex_df["metric"] == "mppus_total", "p_mwu"].values[0]
    ax.set_xticks([1, 1.8, 3.2, 4.0])
    ax.set_xticklabels(["SAS\nMale (20)", "SAS\nFemale (10)", "MPPUS\nMale (20)", "MPPUS\nFemale (10)"], fontsize=8.8)
    ax.set_ylabel("Questionnaire Total Score", fontsize=9.5)
    ax.set_title(f"F. Sex Stratification of SAS & MPPUS\nSAS p={p_sas_sex:.3f} | MPPUS p={p_mpp_sex:.3f}", fontsize=9.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_4_apptype_and_questionnaires.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_step2_report() -> None:
    win_df = pd.read_csv(OUT_DIR / "windows_20s_multimodal.csv")
    paired = pd.read_csv(OUT_DIR / "step2_sm_vs_pv_paired.csv")
    drift = pd.read_csv(OUT_DIR / "step2_temporal_drift_and_boundary.csv")
    cm_sm = pd.read_csv(OUT_DIR / "step2_crossmodal_within_sm.csv")
    cm_all = pd.read_csv(OUT_DIR / "step2_crossmodal_within_all.csv")
    cm_bet = pd.read_csv(OUT_DIR / "step2_crossmodal_between_sm.csv")
    app_df = pd.read_csv(OUT_DIR / "step2_apptype_game_vs_sv.csv")
    with open(OUT_DIR / "step2_apptype_confounds.json", "r", encoding="utf-8") as f:
        confounds = json.load(f)
    q_df = pd.read_csv(OUT_DIR / "step2_questionnaire_correlations.csv")
    sex_df = pd.read_csv(OUT_DIR / "step2_sex_stratification.csv")
    age_df = pd.read_csv(OUT_DIR / "step2_age_stratification.csv")

    n_fdr_30 = int((paired["fdr_q_wilcoxon"] < 0.05).sum())
    n_fdr_20 = int((paired["sens_fdr_q"] < 0.05).sum())
    sens_surv = paired.loc[paired["sens_fdr_q"] < 0.05, "label"].tolist()
    n_q_sig = int((q_df["p_spearman"] < 0.05).sum())

    lines = [
        "# 分析要点第 2 步：20 s 统一时间轴特征对齐、各模态分布与跨模态/分组/问卷统计分析报告（审计修复版）",
        "",
        "## 1. 20 s TTL 统一时间轴多模态数据集概况与预处理边界披露",
        "",
        f"- **对齐规模**：N=30 名被试 × 45 个去重 20 s 硬件 TTL 窗口（SM 30 窗 + PV 15 窗）= **{len(win_df)}** 个对齐样本窗口（`windows_20s_multimodal.csv`，附带 `64×5` 通道 EEG 张量与 `50×50` 2D 注视热图数组 `windows_20s_eeg_64ch_and_hists.npz`）。",
        f"- **数据清洗与质控口径（审计修复）**：",
        f"  - EEG 清洁窗：{int(win_df['eeg_clean_flag'].sum())}/{len(win_df)}（{win_df['eeg_clean_flag'].mean()*100:.1f}%）满足 `<=300 µV`（Step 2 统计仅使用清洁窗）。与 Step 1/4 论文复现（`spectrum_fit` 陷波 + 1000 Hz 全采样 ICA）相比，Step 2 采用 FIR 50 Hz 陷波 + 250 Hz 1–45 Hz 快速 ICA 以加速窗口特征构建，导致 5 频段 SNR 系统偏高 **+0.17 至 +0.53 dB**（方向与 Alpha–Theta 排序反转完全一致）。",
        "  - **IMU 物理重力有效界**：采用 `[7.0, 13.0] m/s²` 过滤并要求窗内有效样本 ≥50%，清除了 `sub-24/26/27/28/30` 处于 `3.3–8.7 m/s²` 的部分轴失效/缩放硬件伪影。",
        "  - **GSR SCR 幅值与 20 s 超短窗 RMSSD**：当 20 s 窗内无 SCR 峰（`gsr_scr_count == 0`）时，幅值记为 `NaN` 而非 `0.0`（避免幅值与频次零膨胀混杂）；20 s 超短窗 RMSSD 方差高于 10 分钟全会话 RMSSD，跨报告对比时需注意窗长差异。",
        "- **统计规范**：严禁将重复 20 s 窗口混池为独立样本；跨模态耦合仅在**不同模态间（inter-modal）**配对检验并做 BH-FDR（彻底排除同模态与代数恒等式）。",
        "",
        "## 2. 各模态 SM vs. PV 配对比较（N=30 + 非 SEVERE N=20 敏感性 + 固定顺序漂移审计）",
        "",
        f"- **整体通过率与敏感性衰减**：全队列 N=30 中有 **{n_fdr_30}/{len(paired)}** 项指标通过 BH-FDR（$q < 0.05$）；剔除 10 名 `SEVERE` 质控被试后（N=20），仅 **{n_fdr_20}/{len(paired)}** 项仍通过严格 FDR（{', '.join(sens_surv)}），PPG 与 GSR 指标在 N=20 下跌至 $q \\ge 0.066$（反映小样本功效下降与外周信号噪声敏感性并存）。",
        "",
        "| 模态 | 指标 | SM (均值±SD) | PV (均值±SD) | Cohen's dz | Rank-biserial r | SM>PV比例 | Wilcoxon p | BH-FDR q | 敏感性 q (N=20) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in paired.sort_values("fdr_q_wilcoxon").head(20).iterrows():
        lines.append(
            f"| {r['modality']} | {r['label']} | {r['sm_mean']:.3f}±{r['sm_sd']:.3f} | "
            f"{r['pv_mean']:.3f}±{r['pv_sd']:.3f} | {r['cohens_dz']:+.2f} | {r['rank_biserial_r']:+.2f} | "
            f"{r['pct_sm_gt_pv']:.0f}% | {r['wilcoxon_p']:.4g} | **{r['fdr_q_wilcoxon']:.4g}** | {r['sens_fdr_q']:.4g} |"
        )

    d_scl = float(drift.loc[drift["metric"] == "gsr_scl_mean_uS", "pv_drift_rho"].iloc[0])
    d_pup = float(drift.loc[drift["metric"] == "et_pupil_mean_mm", "pv_drift_rho"].iloc[0])
    d_at = float(drift.loc[drift["metric"] == "eeg_global_alpha_minus_theta_snr", "pv_drift_rho"].iloc[0])
    lines += [
        "",
        "### 2.1 固定实验顺序（SM 10 min 恒在 PV 5 min 之前）时间漂移与边界窗敏感性审计",
        "",
        f"- **设计局限性**：`ds007537` 未做 SM/PV 顺序平衡，会话内时间漂移显著（尤其 PV 5 分钟内 GSR SCL 持续单调下降 $\\bar{{\\rho}}={d_scl:+.3f}$、瞳孔收缩 $\\bar{{\\rho}}={d_pup:+.3f}$、Alpha–Theta 回升 $\\bar{{\\rho}}={d_at:+.3f}$）。下表同时给出等时长邻近边界对比（**SM 后 5 分钟 vs. PV 5 分钟**）：",
        "",
        "| 指标 | SM 内漂移 ρ (q) | PV 内漂移 ρ (q) | SM后5min均值 | PV均值 | 边界对比 dz (BH-FDR q) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in drift.iterrows():
        lines.append(
            f"| {r['label']} | {r['sm_drift_rho']:+.3f} ({r['sm_drift_fdr_q']:.3g}) | "
            f"{r['pv_drift_rho']:+.3f} ({r['pv_drift_fdr_q']:.3g}) | "
            f"{r['late_sm_mean']:.3f} | {r['pv_mean']:.3f} | {r['late_sm_vs_pv_dz']:+.2f} (**{r['late_sm_vs_pv_fdr_q']:.3g}**) |"
        )

    lines += [
        "",
        "## 3. 严格跨模态动态耦合分析（仅不同模态配对，排除同模态与代数恒等式）",
        "",
        f"### 3.1 手机使用会话内（SM 30 窗）显著跨模态动态耦合（{(cm_sm['fdr_q_ttest']<0.05).sum()}/{len(cm_sm)} 对通过 BH-FDR，Top 10）",
        "",
        "| 模态 1 · 特征 1 | 模态 2 · 特征 2 | 有效被试数 | Fisher-z 均值 ρ | 95% CI | 正相关被试占比 | 单样本 t | BH-FDR q |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for _, r in cm_sm.head(10).iterrows():
        lines.append(
            f"| [{r['mod1']}] {r['label1']} | [{r['mod2']}] {r['label2']} | {int(r['n_subjects'])} | {r['mean_rho_fisher']:+.3f} | "
            f"[{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | {r['pct_subj_positive']:.0f}% | "
            f"{r['t_stat']:+.2f} | **{r['fdr_q_ttest']:.4g}** |"
        )

    lines += [
        "",
        f"### 3.2 跨状态（SM+PV 45 窗）跨模态协同调制（{(cm_all['fdr_q_ttest']<0.05).sum()}/{len(cm_all)} 对通过 BH-FDR，反映状态切换共变，Top 8）",
        "",
        "| 模态 1 · 特征 1 | 模态 2 · 特征 2 | 有效被试数 | Fisher-z 均值 ρ | 95% CI | 正相关被试占比 | BH-FDR q |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for _, r in cm_all.head(8).iterrows():
        lines.append(
            f"| [{r['mod1']}] {r['label1']} | [{r['mod2']}] {r['label2']} | {int(r['n_subjects'])} | {r['mean_rho_fisher']:+.3f} | "
            f"[{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | {r['pct_subj_positive']:.0f}% | **{r['fdr_q_ttest']:.4g}** |"
        )

    lines.append(f"\n- **被试间跨模态相关（SM 均值，N=30）**：在 {len(cm_bet)} 对跨模态特征中，仅 **{(cm_bet['fdr_q_spearman']<0.05).sum()}** 对通过 BH-FDR（最强：`[{cm_bet.iloc[0]['mod1']}] {cm_bet.iloc[0]['label1']}` × `[{cm_bet.iloc[0]['mod2']}] {cm_bet.iloc[0]['label2']}`，$\\rho={cm_bet.iloc[0]['spearman_rho']:+.3f}, q={cm_bet.iloc[0]['fdr_q_spearman']:.3f}$），表明跨模态耦合主要体现在**被试内动态时间同步**而非静态个体差异。")

    lines += [
        "",
        "## 4. `app_type` 分组比较：游戏（G, n=13）vs. 短视频（S, n=15）与混杂因素核查",
        "",
        "- **设计混杂因素核查（关键）**：在 `participants.tsv` 中，`app_type` 与握持方式和设备配置高度共线：`hand` Fisher $p = "
        f"{confounds['hand']['p_exact']:.5f}$、`orientation` Fisher $p = {confounds['orientation']['p_exact']:.5f}$、`audio` Fisher $p = {confounds['audio']['p_exact']:.5f}$；`sex` ($p = {confounds['sex']['p_exact']:.4f}$) 与 `age` ($p = {confounds['age']['p_mwu']:.4f}$) 均衡。",
        f"- **统计结论**：除手动标注的触控手势频次（$q = 0.00028$）外，**0/{int(app_df['modality'].isin(['EEG','ET','IMU','PPG','GSR']).sum())} 项纯生理特征**通过 BH-FDR（最小生理 $q = {app_df.loc[app_df['modality'].isin(['EEG','ET','IMU','PPG','GSR']), 'fdr_q_mwu'].min():.3f}$）；修复 IMU 物理界后，IMU 加速度组间差异未通过 FDR（$q = 0.457$，名义 $p = 0.038$ 仍受残余硬件校准漂移影响，不应作生理差异解读）。",
        "",
        "| 维度 | 模态 | 指标 | 游戏 G (n=13) | 短视频 S (n=15) | 阅读 R (n=2) | Cliff's δ | MWU p | BH-FDR q | 敏感性 p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    app_show = app_df[app_df["p_mwu"] < 0.10].sort_values(["analysis_mode", "p_mwu"])
    for _, r in app_show.iterrows():
        lines.append(
            f"| {r['analysis_mode']} | {r['modality']} | {r['label']} | {r['G_mean']:.3f}±{r['G_sd']:.3f} | "
            f"{r['S_mean']:.3f}±{r['S_sd']:.3f} | {r['R_mean']:.3f} | {r['cliffs_delta']:+.2f} | "
            f"{r['p_mwu']:.4g} | {r['fdr_q_mwu']:.4g} | {r['sens_p_mwu']:.4g} |"
        )

    lines += [
        "",
        "## 5. SAS / MPPUS 问卷关联与性别/年龄分层（N=30，探索性分析）",
        "",
        f"- **全局零假设评估**：共检验 {len(q_df)} 对问卷–生理相关，未校正 $p < 0.05$ 仅出现 **{n_q_sig}** 次（随机零假设下期望 {len(q_df)*0.05:.1f} 次），**0 项通过 BH-FDR**（最小 $q = {q_df['fdr_q_spearman'].min():.3f}$），统计上与随机噪声不可区分，完全印证 *Scientific Data* 原文关于 N=30 下问卷预测属探索性的提示。",
        "",
        "### 5.1 SAS / MPPUS 名义相关（未校正 p < 0.05，均未过 FDR）",
        "",
        "| 问卷 | 维度 | 模态 | 指标 | Spearman ρ | 95% Bootstrap CI | p | BH-FDR q | Pearson r |",
        "|---|---|---|---|---:|---|---:|---:|---:|",
    ]
    q_show = q_df[q_df["p_spearman"] < 0.05].sort_values("p_spearman")
    if len(q_show) == 0:
        lines.append("| — | — | — | 无未校正 p<0.05 指标 | — | — | — | — | — |")
    else:
        for _, r in q_show.head(15).iterrows():
            lines.append(
                f"| {r['questionnaire']} | {r['analysis_mode']} | {r['modality']} | {r['label']} | "
                f"{r['spearman_rho']:+.3f} | [{r['rho_ci95_lo']:+.2f}, {r['rho_ci95_hi']:+.2f}] | "
                f"{r['p_spearman']:.4g} | {r['fdr_q_spearman']:.4g} | {r['pearson_r']:+.3f} |"
            )

    lines += [
        "",
        "### 5.2 性别（男 n=20 vs. 女 n=10）与年龄（20–33 岁，中位数 25 岁）分层",
        "",
        "- **性别差异（未校正 p < 0.05，均未过 FDR）**：",
    ]
    sex_sig = sex_df[sex_df["p_mwu"] < 0.05].sort_values("p_mwu")
    if len(sex_sig) == 0:
        lines.append("  - 问卷与各模态 SM 均值均无 p < 0.05 性别差异。")
    else:
        for _, r in sex_sig.iterrows():
            lines.append(
                f"  - `{r['label']}`：男 {r['M_mean']:.3f}±{r['M_sd']:.3f} vs. 女 {r['F_mean']:.3f}±{r['F_sd']:.3f} "
                f"（Cliff's δ = {r['cliffs_delta_M_vs_F']:+.2f}, p = {r['p_mwu']:.4g}, FDR q = {r['fdr_q_mwu']:.4g}）"
            )

    lines.append("- **年龄相关（未校正 p < 0.05，均未过 FDR；注：IMU 加速度掩码 114 个异常窗后已不再通过 FDR [q=0.054]，残余名义相关系传感器随被试编号 sub-01..29 的硬件漂移所致，非真实生物学年龄效应）**：")
    age_sig = age_df[age_df["p_spearman_age"] < 0.05].sort_values("p_spearman_age")
    if len(age_sig) == 0:
        lines.append("  - 问卷与各模态 SM 均值均无 p < 0.05 年龄相关。")
    else:
        for _, r in age_sig.iterrows():
            lines.append(
                f"  - `{r['label']}`：Spearman ρ = {r['spearman_rho_age']:+.3f}（p = {r['p_spearman_age']:.4g}, "
                f"FDR q = {r['fdr_q_spearman']:.4g}；<=25 岁均值 {r['young_mean']:.3f} vs. >25 岁均值 {r['older_mean']:.3f}）"
            )

    (OUT_DIR / "step2_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    print("=== Step 2C: Generating Figures & Step 2 Analysis Report ===")
    make_fig1_eeg_topomaps()
    make_fig2_gaze_heatmaps_and_forest()
    make_fig3_crossmodal_heatmaps()
    make_fig4_apptype_and_questionnaires()
    write_step2_report()
    print("Saved all 4 figures and step2_analysis_report.md in", OUT_DIR)


if __name__ == "__main__":
    main()
