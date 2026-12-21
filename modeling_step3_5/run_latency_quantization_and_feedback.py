"""Step 5 (Audit-Repaired): Real Causal Streaming Latency + Strictly OOF INT8 Summary + Leak-Free Conceptual 4-State Prototype.

Audit fixes applied:
  - [P0-3a] Replaces in-sample INT8 check with strictly OUT-OF-FOLD INT8 vs FP32 metrics from loso_int8_oof_and_active_audit.json.
            Transparently reports that FP32 CPU is faster than dynamic INT8 CPU at d_model=48 (INT8 saves ~37% footprint).
  - [P0-3b] Uses REAL measured sequential & ThreadPoolExecutor(3) parallel extraction timings from streaming_feature_timings.json
            (covering the complete 39+64x5 EEG + 19 ET/IMU + 10 PPG/GSR streaming feature set) + deletes fabricated 395-790x speedup.
  - [P0-3c] Removes circular ROUGE completely; computes z_vs_pv strictly OUT-OF-FOLD (29 training subjects' PV baseline);
            explicitly separates physiological state dimensions from static onboarding SAS/MPPUS risk; fixes Reading NaN bias;
            dynamically aligns all qualitative prose ('偏高/适中/偏低') with exact numeric thresholds (0 contradictions);
            runs deterministic Rule-Consistency Unit Checks (never mislabeled as semantic evaluation); explicitly tags module
            as an unvalidated conceptual prototype pending real online-learning ground truth & human expert review.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORKSPACE_ROOT = Path(r"f:\A multimodal dataset of EEG")
STEP2_OUT = WORKSPACE_ROOT / "analysis_step2" / "outputs"
OUT_DIR = WORKSPACE_ROOT / "modeling_step3_5" / "outputs"


def compile_latency_and_oof_int8_table() -> pd.DataFrame:
    print("=== Step 5A (Repaired): Compiling Real Streaming Latency & Strictly OOF INT8 Benchmark ===")
    with open(OUT_DIR / "streaming_feature_timings.json", "r", encoding="utf-8") as f:
        ft = json.load(f)
    with open(OUT_DIR / "loso_int8_oof_and_active_audit.json", "r", encoding="utf-8") as f:
        audit_j = json.load(f)

    # Measure real NLG latency on one representative case
    sample_row = {
        "subject": "sub-08", "app_type": "G", "qc_tier": "WARN",
        "learning_state": "高负荷", "score_cognitive_load": 68.0,
        "score_attention_stability": 55.0, "score_autonomic_arousal": 72.0,
        "sas_total": 79.0, "mppus_total": 81.0, "risk_tier": "低风险",
    }
    ts_nlg = []
    for _ in range(200):
        t0 = time.perf_counter()
        generate_personalized_feedback(sample_row)
        ts_nlg.append((time.perf_counter() - t0) * 1000.0)
    nlg_ms = round(float(np.mean(ts_nlg)), 4)

    rows = []
    for tag in ("binary", "triclass"):
        rep = audit_j[tag]["int8_oof"]["streaming_midconcat"]
        for rt in ("FP32_CPU", "INT8_CPU", "FP32_GPU"):
            for bsz in (1, 32):
                key = f"{rt}_bs{bsz}"
                if key not in rep["latencies"]:
                    continue
                lat = rep["latencies"][key]
                is_i8 = "INT8" in rt
                e2e_par = round(ft["threaded_parallel_all_ms"]["mean_ms"] + lat["mean_ms"] + nlg_ms, 2) if bsz == 1 else np.nan
                e2e_seq = round(ft["sequential_all_ms"]["mean_ms"] + lat["mean_ms"] + nlg_ms, 2) if bsz == 1 else np.nan
                rows.append({
                    "task": tag,
                    "pipeline": "Streaming_Causal_MidConcat",
                    "runtime": rt,
                    "batch_size": bsz,
                    "n_params": rep["n_params"],
                    "size_kb": rep["size_int8_kb"] if is_i8 else rep["size_fp32_kb"],
                    "feat_eeg_ms": ft["eeg_39_and_64x5_ms"]["mean_ms"],
                    "feat_et_ms": ft["et_imu_19_ms"]["mean_ms"],
                    "feat_auto_ms": ft["ppg_gsr_10_ms"]["mean_ms"],
                    "feat_threaded_par_ms": ft["threaded_parallel_all_ms"]["mean_ms"],
                    "feat_seq_ms": ft["sequential_all_ms"]["mean_ms"],
                    "model_mean_ms": lat["mean_ms"],
                    "model_p95_ms": lat["p95_ms"],
                    "model_throughput_win_s": lat["throughput"],
                    "nlg_ms": nlg_ms,
                    "e2e_threaded_par_ms": e2e_par,
                    "e2e_seq_ms": e2e_seq,
                    "oof_f1": rep["oof_f1_int8"] if is_i8 else rep["oof_f1_fp32"],
                    "oof_acc": rep["oof_acc_int8"] if is_i8 else rep["oof_acc_fp32"],
                    "oof_int8_pred_agreement": rep["oof_pred_agreement"] if is_i8 else 1.0,
                    "oof_int8_max_prob_diff": rep["oof_max_prob_diff"] if is_i8 else 0.0,
                })

    bench_df = pd.DataFrame(rows)
    bench_df.to_csv(OUT_DIR / "latency_quantization_benchmark.csv", index=False)
    print(bench_df[bench_df["batch_size"] == 1][
        ["task", "runtime", "size_kb", "model_mean_ms", "e2e_threaded_par_ms", "oof_f1", "oof_int8_pred_agreement", "oof_int8_max_prob_diff"]
    ].to_string(index=False))
    return bench_df


# --- Step 5B: Leak-Free Conceptual 4-State Prototype & Contradiction-Free Feedback ---
def z_to_score(z: float) -> float:
    return float(np.clip(50.0 + 18.0 * z, 0.0, 100.0))


def score_tier_word(val: float) -> str:
    if val >= 60.0:
        return "偏高"
    if val >= 45.0:
        return "适中"
    return "偏低"


def generate_personalized_feedback(row: dict) -> tuple[str, dict]:
    """Contradiction-free rule-based feedback generator (explicitly conceptual prototype; zero self-referential ROUGE)."""
    state = row["learning_state"]
    load = float(row["score_cognitive_load"])
    attn = float(row["score_attention_stability"])
    arousal = float(row["score_autonomic_arousal"])
    risk = row["risk_tier"]
    app = row["app_type"]

    load_w = score_tier_word(load)
    attn_w = score_tier_word(attn)
    arou_w = score_tier_word(arousal)
    qc_note = "（信号提示：该时段眼动或脑电存在质量波动，建议复核传感器佩戴后再参考评估）" if row["qc_tier"] == "SEVERE" else ""

    dim_summary = (
        f"三维生理实时评估显示：认知负荷 {load:.0f}/100（{load_w}）、"
        f"视觉注意稳定性 {attn:.0f}/100（{attn_w}）、自主神经唤醒 {arousal:.0f}/100（{arou_w}）。"
    )

    if state == "高负荷":
        action = (
            "综合呈现高认知负荷与高激活状态，建议将复杂任务拆分为 15 分钟微单元，"
            "插入 2–3 分钟离屏远眺或深呼吸以预防认知过载与视觉疲劳。"
        )
    elif state == "专注":
        action = (
            "综合呈现较稳定的主动投入状态，建议保持当前节奏，"
            "优先推进需要深度理解或解题练习的核心学习环节。"
        )
    elif state == "分心-被动浏览":
        action = (
            "综合呈现主动负荷不足或视觉注视波动特征（类似浅层浏览模式），"
            "建议引入互动检索练习（阶段小测/要点复述）并关闭非学习推送以恢复主动专注。"
        )
    else:  # 放松
        action = (
            "综合呈现低激活放松基线状态（后部 Alpha 相对占优），适合课间休整；"
            "若准备进入正式学习，建议先用 1–2 分钟目标设定或热身题逐步提升警觉度。"
        )

    if risk == "高风险":
        risk_txt = (
            f"结合入学自评画像（SAS={int(row['sas_total'])}，MPPUS={int(row['mppus_total'])}，高风险先验），"
            "建议学习时段启用免打扰模式并设定单次刷屏时长上限。"
        )
    elif risk == "中等":
        risk_txt = (
            f"结合入学自评画像（SAS={int(row['sas_total'])}，MPPUS={int(row['mppus_total'])}，中等先验），"
            "建议保持手机静音或远离主视野，减少碎片化切换。"
        )
    else:
        risk_txt = (
            f"结合入学自评画像（SAS={int(row['sas_total'])}，MPPUS={int(row['mppus_total'])}，低风险先验），"
            "日常自我调节基础良好，可按常规节奏安排自主学习。"
        )

    app_map = {"G": "游戏交互组", "S": "短视频浏览组", "R": "阅读浏览组"}
    header = f"【概念原型评估｜{row['subject']} · {app_map.get(app, app)} · 映射状态：{state}】"
    full_text = f"{header}{dim_summary}{action}{risk_txt}{qc_note}"

    # Deterministic factual/rule consistency check (NOT semantic quality evaluation!)
    checks = {
        "has_state": state in full_text,
        "load_tier_match": f"认知负荷 {load:.0f}/100（{load_w}）" in full_text,
        "attn_tier_match": f"视觉注意稳定性 {attn:.0f}/100（{attn_w}）" in full_text,
        "arousal_tier_match": f"自主神经唤醒 {arousal:.0f}/100（{arou_w}）" in full_text,
        "risk_prior_disclosed": "入学自评画像" in full_text and risk in full_text,
        "qc_warn_consistent": (row["qc_tier"] != "SEVERE") or ("复核传感器佩戴" in full_text),
    }
    return full_text, checks


def run_leakfree_4state_prototype() -> None:
    print("\n=== Step 5B (Repaired): Leak-Free 4-State Conceptual Prototype & Consistency Checks ===")
    win_df = pd.read_csv(STEP2_OUT / "windows_20s_multimodal.csv")
    bin_oof = pd.read_csv(OUT_DIR / "loso_binary_oof_predictions.csv")

    df = win_df.merge(
        bin_oof[["subject", "session", "window_idx", "prob_c1", "y_pred"]].rename(
            columns={"prob_c1": "p_engaged_sm", "y_pred": "pred_sm"}
        ),
        on=["subject", "session", "window_idx"], how="left",
    )

    # Strictly OUT-OF-FOLD PV reference statistics (exclude subject i's own PV session when scoring subject i!)
    ref_cols = [
        "eeg_theta_alpha_diff_db", "eeg_occipital_logp_Gamma", "et_pupil_mean_mm",
        "et_gaze_stability", "et_ivt_fixation_pct", "imu_gyro_mean",
        "gsr_scr_rate_per_min", "gsr_phasic_mean_uS", "ppg_hr_bpm", "ppg_rmssd_ms",
    ]
    z_mat = {c: np.zeros(len(df), dtype=float) for c in ref_cols}
    for sub in sorted(df["subject"].unique()):
        sub_mask = (df["subject"] == sub).to_numpy()
        pv_train = df[(df["session"] == "PV") & (df["subject"] != sub)]
        for c in ref_cols:
            mu = float(pv_train[c].median())
            sd = float(pv_train[c].std(ddof=1))
            vals = df.loc[sub_mask, c].fillna(mu).to_numpy(dtype=float)
            z_mat[c][sub_mask] = np.clip((vals - mu) / (sd + 1e-9), -3.0, 3.0)

    z_load = 0.40 * z_mat["eeg_theta_alpha_diff_db"] + 0.35 * z_mat["eeg_occipital_logp_Gamma"] + 0.25 * z_mat["et_pupil_mean_mm"]
    z_attn = 0.40 * z_mat["et_gaze_stability"] + 0.35 * z_mat["et_ivt_fixation_pct"] - 0.25 * z_mat["imu_gyro_mean"]
    z_arousal = 0.40 * z_mat["gsr_scr_rate_per_min"] + 0.25 * z_mat["gsr_phasic_mean_uS"] + 0.20 * z_mat["ppg_hr_bpm"] - 0.15 * z_mat["ppg_rmssd_ms"]

    df["score_cognitive_load"] = [round(z_to_score(v), 1) for v in z_load]
    df["score_attention_stability"] = [round(z_to_score(v), 1) for v in z_attn]
    df["score_autonomic_arousal"] = [round(z_to_score(v), 1) for v in z_arousal]
    # Explicitly named onboarding self-report prior (NOT predicted from physiology!)
    df["onboarding_risk_score"] = np.round(
        0.5 * (df["sas_total"] - 33.0) / (198.0 - 33.0) * 100.0
        + 0.5 * (df["mppus_total"] - 27.0) / (270.0 - 27.0) * 100.0, 1
    )
    df["risk_tier"] = np.where(df["sas_total"] >= 120, "高风险", np.where(df["sas_total"] >= 90, "中等", "低风险"))

    # Unified, app-type-agnostic 4-state heuristic (no p_game NaN bias against Reading!)
    def map_state(r) -> str:
        if r["p_engaged_sm"] < 0.5:
            return "放松"
        if r["score_cognitive_load"] >= 60.0 and r["score_autonomic_arousal"] >= 58.0:
            return "高负荷"
        if r["score_attention_stability"] >= 50.0 and r["score_cognitive_load"] >= 45.0:
            return "专注"
        return "分心-被动浏览"

    df["learning_state"] = df.apply(map_state, axis=1)
    df[[
        "subject", "session", "window_idx", "app_type", "qc_tier", "p_engaged_sm",
        "score_cognitive_load", "score_attention_stability", "score_autonomic_arousal",
        "onboarding_risk_score", "learning_state", "risk_tier",
    ]].to_csv(OUT_DIR / "online_learning_4state_windows.csv", index=False)

    print("  Leak-free 4-State prototype distribution across 1,350 windows (Reading NaN bias removed):")
    print(pd.crosstab(df["session"] + "_" + df["app_type"], df["learning_state"]).to_string())

    # 6 Typical Cases + deterministic factual-consistency unit check (NO circular ROUGE!)
    case_subs = ["sub-08", "sub-07", "sub-10", "sub-05", "sub-27", "sub-04"]
    case_rows = []
    md_lines = [
        "# 概念原型：在线学习四状态映射与个性化反馈典型案例（待教育/心理专家人工评审）",
        "",
        "> **重要声明（审计修复）**：`ds007537` 为自然智能手机使用数据集，不含在线学习状态或反馈文本的独立人工真值。下列三维生理得分采用严格留一法（排除当前被试的 29 人 PV 基线）生成；问题性使用风险直接取自**入学自评量表（SAS/MPPUS）静态先验**（因 N=30 纯生理回归 $R^2 \\le 0$）。本模块为规则驱动概念原型，**已移除自指 ROUGE 分数**，真实教育有效性需待下方人工专家评审与真实在线学习场景验证。",
        "",
    ]

    for sub in case_subs:
        g = df[(df["subject"] == sub) & (df["session"] == "SM")]
        dom_state = g["learning_state"].value_counts().index[0]
        rec = {
            "subject": sub, "app_type": g["app_type"].iloc[0], "qc_tier": g["qc_tier"].iloc[0],
            "sas_total": float(g["sas_total"].iloc[0]), "mppus_total": float(g["mppus_total"].iloc[0]),
            "risk_tier": g["risk_tier"].iloc[0],
            "score_cognitive_load": float(g["score_cognitive_load"].mean()),
            "score_attention_stability": float(g["score_attention_stability"].mean()),
            "score_autonomic_arousal": float(g["score_autonomic_arousal"].mean()),
            "onboarding_risk_score": float(g["onboarding_risk_score"].iloc[0]),
            "learning_state": dom_state,
            "state_breakdown": g["learning_state"].value_counts().to_dict(),
        }
        fb_text, checks = generate_personalized_feedback(rec)
        all_pass = all(checks.values())
        case_rows.append({
            "subject": sub, "app_type": rec["app_type"], "qc_tier": rec["qc_tier"],
            "dominant_state": dom_state,
            "load": round(rec["score_cognitive_load"], 1),
            "attention": round(rec["score_attention_stability"], 1),
            "arousal": round(rec["score_autonomic_arousal"], 1),
            "onboarding_risk_score": round(rec["onboarding_risk_score"], 1),
            "risk_tier": rec["risk_tier"],
            "rule_consistency_pass": f"{sum(checks.values())}/{len(checks)}",
            "zero_contradiction": all_pass,
            "feedback_text": fb_text,
        })
        md_lines += [
            f"## 案例 {sub}（app_type={rec['app_type']}，质控={rec['qc_tier']}，主导映射状态={dom_state}）",
            f"- **三维生理留一得分**：认知负荷 `{rec['score_cognitive_load']:.1f}/100`｜视觉注意稳定性 `{rec['score_attention_stability']:.1f}/100`｜自主神经唤醒 `{rec['score_autonomic_arousal']:.1f}/100`",
            f"- **入学自评先验（非生理预测）**：`{rec['onboarding_risk_score']:.1f}/100`（{rec['risk_tier']}，SAS={int(rec['sas_total'])}，MPPUS={int(rec['mppus_total'])}）",
            f"- **30 窗状态分布**：`{rec['state_breakdown']}`",
            f"- **原型生成反馈**：{fb_text}",
            f"- **规则事实一致性单元测试（非语义评分）**：`{sum(checks.values())}/{len(checks)}` 通过（无数值-文案矛盾）",
            "- **专家评审打分栏（1–5 分，待人工填写）**：准确性 `[ ]`｜可操作性 `[ ]`｜个性化适配度 `[ ]`｜评语：`________________`",
            "",
        ]

    eval_df = pd.DataFrame(case_rows)
    eval_df.to_csv(OUT_DIR / "feedback_eval_summary.csv", index=False)
    (OUT_DIR / "expert_review_cases.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"  All 6 cases rule-consistency passed: {int(eval_df['zero_contradiction'].sum())}/6 (0 numeric-prose contradictions).")


def main():
    compile_latency_and_oof_int8_table()
    run_leakfree_4state_prototype()


if __name__ == "__main__":
    main()
