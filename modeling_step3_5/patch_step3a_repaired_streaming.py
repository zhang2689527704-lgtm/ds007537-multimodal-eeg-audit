"""Surgically update ONLY the 2 Streaming rows in loso_classification_summary.csv and
loso_paired_model_comparisons.csv using the REPAIRED continuous-state causal streaming dataset
(90.8% clean <=300 uV, drift-immune GSR, beat-to-beat IBI-QC PPG), keeping all 19 unchanged
offline rows byte-identical while recomputing exact paired Wilcoxon & K=12 BH-FDR against Primary.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(r"f:\A multimodal dataset of EEG")
STEP2_OUT = ROOT / "analysis_step2" / "outputs"
OUT_DIR = ROOT / "modeling_step3_5" / "outputs"
sys.path.insert(0, str(ROOT / "modeling_step3_5"))

from features_and_models import prepare_dataframe
from run_loso_classification import (
    bh_fdr,
    bootstrap_ci_mean,
    eval_neural_loso_multiseed,
)


def main():
    t0 = time.time()
    print("=== Surgical Step 3A Update: Repaired Causal Streaming Rows & K=12 Paired Wilcoxon ===")
    df_off = prepare_dataframe(pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv"))
    t_off = np.load(STEP2_OUT / "windows_20s_eeg_64ch_and_hists.npz", allow_pickle=False)["eeg_64x5"]
    df_str = prepare_dataframe(pd.read_csv(OUT_DIR / "windows_20s_streaming.csv"))
    t_str = np.load(OUT_DIR / "windows_20s_streaming_eeg_64x5.npz", allow_pickle=False)["eeg_64x5"]

    cls_df = pd.read_csv(OUT_DIR / "loso_classification_summary.csv")
    comp_df = pd.read_csv(OUT_DIR / "loso_paired_model_comparisons.csv")

    y_bin = (df_off["session"] == "SM").astype(int).to_numpy()
    m3 = (df_off["app_type"] != "R").to_numpy()
    df3_off = df_off.loc[m3].reset_index(drop=True)
    df3_str = df_str.loc[m3].reset_index(drop=True)
    y3 = np.where(df3_off["session"] == "PV", 0, np.where(df3_off["app_type"] == "S", 1, 2))

    for task_name, d_o, t_o, d_s, t_s, y_u, n_cls in [
        ("Binary_SM_vs_PV", df_off.reset_index(drop=True), t_off, df_str.reset_index(drop=True), t_str, y_bin, 2),
        ("ThreeClass_PV_SV_Game", df3_off, t_off[m3], df3_str, t_str[m3], y3, 3),
    ]:
        # Re-obtain Primary 3-seed per-subject accuracy vector (deterministic seeds 42-44)
        _, _, m_prim, s_prim, _ = eval_neural_loso_multiseed(d_o, t_o, y_u, ("eeg", "et", "auto"), "mid_concat", n_cls, eval_int8_oof=False)
        print(f"  [{task_name}] Primary check: F1={m_prim['oof_macro_f1']:.4f} Acc={m_prim['oof_acc']:.4f}")

        for cfg_label, mods in [
            ("Streaming Causal Full Physio (Mid-Concat)", ("eeg", "et_stream", "auto")),
            ("Streaming Causal GeoFree Physio (Mid-Concat)", ("eeg", "et_stream_nogeom", "auto")),
        ]:
            _, _, m_st, s_st, _ = eval_neural_loso_multiseed(d_s, t_s, y_u, mods, "mid_concat", n_cls, eval_int8_oof=False)
            print(f"  [{task_name}] REPAIRED {cfg_label}: Acc={m_st['oof_acc']:.4f} F1={m_st['oof_macro_f1']:.4f}+/-{m_st['oof_f1_seed_sd']:.3f} AUC={m_st['oof_auc']:.4f}")

            # Update row in cls_df
            m_row = (cls_df["task"] == task_name) & (cls_df["config"] == cfg_label)
            for k, v in m_st.items():
                if k in cls_df.columns:
                    cls_df.loc[m_row, k] = v

            # Update paired Wilcoxon row in comp_df
            a = s_prim.to_numpy()
            b = s_st.loc[s_prim.index].to_numpy()
            diff = a - b
            try:
                _, pw = stats.wilcoxon(a, b)
            except ValueError:
                pw = 1.0
            ci_lo, ci_hi = bootstrap_ci_mean(diff, n_boot=2000, seed=42)
            m_cmp = (comp_df["task"] == task_name) & (comp_df["comparator"] == cfg_label)
            comp_df.loc[m_cmp, "primary_mean_acc"] = round(float(a.mean()), 4)
            comp_df.loc[m_cmp, "comparator_mean_acc"] = round(float(b.mean()), 4)
            comp_df.loc[m_cmp, "diff_primary_minus_comp"] = round(float(diff.mean()), 4)
            comp_df.loc[m_cmp, "diff_ci95_lo"] = round(ci_lo, 4)
            comp_df.loc[m_cmp, "diff_ci95_hi"] = round(ci_hi, 4)
            comp_df.loc[m_cmp, "wilcoxon_p"] = float(pw)

        # Recompute K=12 BH-FDR for this task
        m_tsk = comp_df["task"] == task_name
        comp_df.loc[m_tsk, "fdr_q"] = bh_fdr(comp_df.loc[m_tsk, "wilcoxon_p"].to_numpy())

    cls_df.to_csv(OUT_DIR / "loso_classification_summary.csv", index=False)
    comp_df.to_csv(OUT_DIR / "loso_paired_model_comparisons.csv", index=False)
    print("\nUpdated K=12 Paired Comparisons:")
    print(comp_df[["task", "comparator", "primary_mean_acc", "comparator_mean_acc", "diff_primary_minus_comp", "wilcoxon_p", "fdr_q"]].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
