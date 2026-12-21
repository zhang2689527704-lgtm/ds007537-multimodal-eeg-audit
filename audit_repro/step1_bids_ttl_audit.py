"""Step 1: BIDS directory structure, questionnaire integrity, and EEG-ET TTL alignment audit (N=30)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import BIDS_ROOT, OUTPUT_DIR, PAPER_REF, SUBJECTS


def cronbach_alpha(df_items: pd.DataFrame) -> float:
    x = df_items.to_numpy(dtype=float)
    k = x.shape[1]
    item_vars = x.var(axis=0, ddof=1)
    total_var = x.sum(axis=1).var(ddof=1)
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def split_consecutive(indices: np.ndarray) -> list[list[int]]:
    if len(indices) == 0:
        return []
    groups, cur = [], [int(indices[0])]
    for i in range(1, len(indices)):
        if int(indices[i]) == int(indices[i - 1]) + 1:
            cur.append(int(indices[i]))
        else:
            groups.append(cur)
            cur = [int(indices[i])]
    groups.append(cur)
    return groups


def read_bids_tsv_gz(tsv_path: Path) -> pd.DataFrame:
    json_path = Path(str(tsv_path).replace(".tsv.gz", ".json"))
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pd.read_csv(
        tsv_path, sep="\t", header=None, names=meta["Columns"],
        na_values="n/a", keep_default_na=True,
    )


def parse_vmrk(vmrk_path: Path) -> list[dict]:
    """Parse BrainVision .vmrk file directly to inspect original hardware markers."""
    rows = []
    pat = re.compile(r"^Mk(\d+)=([^,]*),([^,]*),(\d+),(\d+),(\d+)")
    with open(vmrk_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                rows.append({
                    "mk_idx": int(m.group(1)),
                    "mk_type": m.group(2),
                    "description": m.group(3),
                    "sample_1based": int(m.group(4)),
                    "size": int(m.group(5)),
                    "channel": int(m.group(6)),
                })
    return rows


def audit_top_level_and_questionnaires() -> tuple[dict, pd.DataFrame]:
    top_expected = [
        "dataset_description.json",
        "README",
        "participants.tsv",
        "participants.json",
        "LICENSE.txt",
        "CHANGES",
        "phenotype/sas.tsv",
        "phenotype/sas.json",
        "phenotype/mppus.tsv",
        "phenotype/mppus.json",
        "derivatives/et_annotation/dataset_description.json",
    ]
    top_check = {rel: (BIDS_ROOT / rel).exists() for rel in top_expected}
    top_check["README.md_exists"] = (BIDS_ROOT / "README.md").exists()

    part = pd.read_csv(BIDS_ROOT / "participants.tsv", sep="\t")
    sas = pd.read_csv(BIDS_ROOT / "phenotype" / "sas.tsv", sep="\t")
    mppus = pd.read_csv(BIDS_ROOT / "phenotype" / "mppus.tsv", sep="\t")

    sas_items = [c for c in sas.columns if c.startswith("Q")]
    mppus_items = [c for c in mppus.columns if c.startswith("Q")]

    sas["sas_total"] = sas[sas_items].sum(axis=1)
    mppus["mppus_total"] = mppus[mppus_items].sum(axis=1)

    enriched = part.merge(sas[["participant_id", "sas_total"]], on="participant_id", how="left")
    enriched = enriched.merge(mppus[["participant_id", "mppus_total"]], on="participant_id", how="left")

    summary = {
        "top_level_files": top_check,
        "n_participants": int(len(part)),
        "age_mean": round(float(part["age"].mean()), 2),
        "age_sd": round(float(part["age"].std(ddof=1)), 2),
        "age_min": int(part["age"].min()),
        "age_max": int(part["age"].max()),
        "sex_counts": part["sex"].value_counts().to_dict(),
        "app_type_counts": part["app_type"].value_counts().to_dict(),
        "hand_counts": part["hand"].value_counts().to_dict(),
        "audio_counts": part["audio"].value_counts().to_dict(),
        "orientation_counts": part["orientation"].value_counts().to_dict(),
        "participants_missing_cells": int(part.isna().sum().sum()),
        "sas": {
            "n_rows": int(len(sas)),
            "n_items": len(sas_items),
            "missing_cells": int(sas[sas_items].isna().sum().sum()),
            "cronbach_alpha": round(cronbach_alpha(sas[sas_items]), 4),
            "mean": round(float(sas["sas_total"].mean()), 2),
            "sd": round(float(sas["sas_total"].std(ddof=1)), 2),
            "min": int(sas["sas_total"].min()),
            "max": int(sas["sas_total"].max()),
            "paper_ref": PAPER_REF["sas"],
        },
        "mppus": {
            "n_rows": int(len(mppus)),
            "n_items": len(mppus_items),
            "missing_cells": int(mppus[mppus_items].isna().sum().sum()),
            "cronbach_alpha": round(cronbach_alpha(mppus[mppus_items]), 4),
            "mean": round(float(mppus["mppus_total"].mean()), 2),
            "sd": round(float(mppus["mppus_total"].std(ddof=1)), 2),
            "min": int(mppus["mppus_total"].min()),
            "max": int(mppus["mppus_total"].max()),
            "paper_ref": PAPER_REF["mppus"],
        },
        "sas_mppus_pearson_r": round(float(enriched["sas_total"].corr(enriched["mppus_total"])), 4),
    }
    return summary, enriched


def audit_subject_files_and_ttl(sub: str) -> tuple[dict, dict]:
    eeg_dir = BIDS_ROOT / sub / "eeg"
    beh_dir = BIDS_ROOT / sub / "beh"
    annot_file = BIDS_ROOT / "derivatives" / "et_annotation" / f"{sub}_event_annotated_physio.tsv"

    expected_eeg = [
        f"{sub}_task-phoneuse_eeg.eeg",
        f"{sub}_task-phoneuse_eeg.vhdr",
        f"{sub}_task-phoneuse_eeg.vmrk",
        f"{sub}_task-phoneuse_eeg.json",
        f"{sub}_task-phoneuse_channels.tsv",
        f"{sub}_space-CapTrak_electrodes.tsv",
        f"{sub}_space-CapTrak_coordsystem.json",
        f"{sub}_task-phoneuse_events.tsv",
        f"{sub}_task-phoneuse_events.json",
    ]
    expected_beh = [
        f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz",
        f"{sub}_task-phoneuse_recording-cyclopean_physio.json",
        f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz",
        f"{sub}_task-phoneuse_recording-cyclopean_physioevents.json",
        f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz",
        f"{sub}_task-phoneuse_recording-imu_physio.json",
    ]

    missing_files = [f for f in expected_eeg if not (eeg_dir / f).exists()]
    missing_files += [f for f in expected_beh if not (beh_dir / f).exists()]
    if not annot_file.exists():
        missing_files.append(annot_file.name)

    # Channel & EEG JSON metadata
    ch_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_channels.tsv", sep="\t")
    with open(eeg_dir / f"{sub}_task-phoneuse_eeg.json", "r", encoding="utf-8") as f:
        eeg_meta = json.load(f)

    manifest_row = {
        "subject": sub,
        "all_files_present": len(missing_files) == 0,
        "n_missing_files": len(missing_files),
        "missing_files": ";".join(missing_files),
        "eeg_sfreq": eeg_meta.get("SamplingFrequency"),
        "eeg_duration_s": eeg_meta.get("RecordingDuration"),
        "n_channels_tsv": len(ch_df),
        "n_eeg_ch": int((ch_df["type"] == "EEG").sum()),
        "has_ppg": bool("PPG" in ch_df["name"].values),
        "has_gsr": bool("GSR" in ch_df["name"].values),
        "annot_size_mb": round(annot_file.stat().st_size / 1e6, 2) if annot_file.exists() else 0.0,
    }

    # --- EEG Events (.vmrk vs BIDS events.tsv) ---
    ev_tsv = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_events.tsv", sep="\t")
    vmrk_rows = parse_vmrk(eeg_dir / f"{sub}_task-phoneuse_eeg.vmrk")
    sfreq = float(eeg_meta["SamplingFrequency"])

    def norm_stim(s: str) -> str:
        s = str(s).strip()
        m = re.search(r"S\s*(\d+)", s)
        return f"S {m.group(1)}" if m else s

    ev_tsv["stim_norm"] = ev_tsv["trial_type"].map(norm_stim)
    vmrk_df = pd.DataFrame(vmrk_rows)
    vmrk_df["stim_norm"] = vmrk_df["description"].map(norm_stim)
    vmrk_df["onset_s"] = (vmrk_df["sample_1based"] - 1) / sfreq

    # Unique vs raw counts in BIDS events.tsv
    s12_tsv_raw = ev_tsv[ev_tsv["stim_norm"] == "S 12"]
    s22_tsv_raw = ev_tsv[ev_tsv["stim_norm"] == "S 22"]
    s12_tsv_uniq = s12_tsv_raw.drop_duplicates(subset=["sample"])
    s22_tsv_uniq = s22_tsv_raw.drop_duplicates(subset=["sample"])

    # Also inspect S 11, S 13, S 21, S 23 in vmrk
    vmrk_counts = vmrk_df["stim_norm"].value_counts().to_dict()
    s11_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 11", "onset_s"].values)
    s12_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 12", "onset_s"].values)
    s13_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 13", "onset_s"].values)
    s21_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 21", "onset_s"].values)
    s22_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 22", "onset_s"].values)
    s23_t = np.sort(vmrk_df.loc[vmrk_df["stim_norm"] == "S 23", "onset_s"].values)

    # Full EEG TTL pulses (all S 11, S 12, S 13, S 21, S 22, S 23)
    eeg_sm_start_burst = s11_t[0] if len(s11_t) else np.nan
    eeg_sm_end_burst = s13_t[-1] if len(s13_t) else np.nan
    eeg_pv_start_burst = s21_t[0] if len(s21_t) else np.nan
    eeg_pv_end_burst = s23_t[-1] if len(s23_t) else np.nan

    eeg_sm_dur_burst = float(eeg_sm_end_burst - eeg_sm_start_burst) if np.isfinite(eeg_sm_start_burst) and np.isfinite(eeg_sm_end_burst) else np.nan
    eeg_pv_dur_burst = float(eeg_pv_end_burst - eeg_pv_start_burst) if np.isfinite(eeg_pv_start_burst) and np.isfinite(eeg_pv_end_burst) else np.nan
    eeg_sm_dur_s12_s13 = float(s13_t[0] - s12_t[0]) if len(s12_t) and len(s13_t) else np.nan
    eeg_pv_dur_s22_s23 = float(s23_t[0] - s22_t[0]) if len(s22_t) and len(s23_t) else np.nan

    eeg_s12_ipi = np.diff(s12_t) if len(s12_t) > 1 else np.array([])
    eeg_s22_ipi = np.diff(s22_t) if len(s22_t) > 1 else np.array([])

    # --- ET TTL Events + timestamp monotonicity ---
    et_df = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-cyclopean_physio.tsv.gz")
    imu_df = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
    ev_et = read_bids_tsv_gz(beh_dir / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")

    et_ts = pd.to_numeric(et_df["timestamp"], errors="coerce")
    imu_ts = pd.to_numeric(imu_df["timestamp"], errors="coerce")
    et_non_mono = int((np.diff(et_ts.dropna().values) < 0).sum())
    imu_non_mono = int((np.diff(imu_ts.dropna().values) < 0).sum())
    et_t0_us = float(np.nanmin([et_ts.min(), imu_ts.min(), pd.to_numeric(ev_et["onset"], errors="coerce").min()]))

    ttl_in = ev_et[
        (ev_et["direction"].astype(str) == "in")
        & (pd.to_numeric(ev_et["value"], errors="coerce") == 1.0)
    ].copy()
    ttl_in["t_s"] = (pd.to_numeric(ttl_in["onset"], errors="coerce") - et_t0_us) / 1e6
    ttl_times = np.sort(ttl_in["t_s"].dropna().values)
    ttl_times_clean = ttl_times[ttl_times > 1.0]

    ttl_diff = np.diff(ttl_times_clean)
    one_sec_idx = np.where((ttl_diff >= 0.95) & (ttl_diff <= 1.05))[0]
    clusters = split_consecutive(one_sec_idx)

    et_sm_dur = et_pv_dur = np.nan
    et_sm_20s_ipi_mean = et_pv_20s_ipi_mean = np.nan
    et_sm_20s_n = et_pv_20s_n = 0
    burst_lengths = [len(c) + 1 for c in clusters]
    if len(clusters) >= 4:
        et_sm_start = ttl_times_clean[clusters[0][0]]
        et_sm_end = ttl_times_clean[clusters[1][-1] + 1]
        et_pv_start = ttl_times_clean[clusters[2][0]]
        et_pv_end = ttl_times_clean[clusters[3][-1] + 1]
        et_sm_dur = float(et_sm_end - et_sm_start)
        et_pv_dur = float(et_pv_end - et_pv_start)

        # Periodic 20s pulses strictly inside SM and PV
        sm_mid = ttl_times_clean[(ttl_times_clean > ttl_times_clean[clusters[0][-1] + 1] + 0.5)
                                 & (ttl_times_clean < ttl_times_clean[clusters[1][0]] - 0.5)]
        pv_mid = ttl_times_clean[(ttl_times_clean > ttl_times_clean[clusters[2][-1] + 1] + 0.5)
                                 & (ttl_times_clean < ttl_times_clean[clusters[3][0]] - 0.5)]
        et_sm_20s_n = int(len(sm_mid))
        et_pv_20s_n = int(len(pv_mid))
        if len(sm_mid) > 1:
            et_sm_20s_ipi_mean = float(np.mean(np.diff(sm_mid)))
        if len(pv_mid) > 1:
            et_pv_20s_ipi_mean = float(np.mean(np.diff(pv_mid)))

    # Clock drift: compare EEG burst-to-burst duration vs ET burst-to-burst duration
    sm_drift_s = (et_sm_dur - eeg_sm_dur_burst) if np.isfinite(et_sm_dur) and np.isfinite(eeg_sm_dur_burst) else np.nan
    pv_drift_s = (et_pv_dur - eeg_pv_dur_burst) if np.isfinite(et_pv_dur) and np.isfinite(eeg_pv_dur_burst) else np.nan

    ttl_row = {
        "subject": sub,
        "vmrk_S11_n": int(vmrk_counts.get("S 11", 0)),
        "vmrk_S12_n": int(vmrk_counts.get("S 12", 0)),
        "vmrk_S13_n": int(vmrk_counts.get("S 13", 0)),
        "vmrk_S21_n": int(vmrk_counts.get("S 21", 0)),
        "vmrk_S22_n": int(vmrk_counts.get("S 22", 0)),
        "vmrk_S23_n": int(vmrk_counts.get("S 23", 0)),
        "bids_events_S12_raw_n": int(len(s12_tsv_raw)),
        "bids_events_S12_uniq_n": int(len(s12_tsv_uniq)),
        "bids_events_S22_raw_n": int(len(s22_tsv_raw)),
        "bids_events_S22_uniq_n": int(len(s22_tsv_uniq)),
        "bids_events_duplicated": bool(len(s12_tsv_raw) > len(s12_tsv_uniq)),
        "eeg_sm_dur_burst_s": round(eeg_sm_dur_burst, 4),
        "eeg_pv_dur_burst_s": round(eeg_pv_dur_burst, 4),
        "eeg_sm_dur_s12_s13_s": round(eeg_sm_dur_s12_s13, 4),
        "eeg_pv_dur_s22_s23_s": round(eeg_pv_dur_s22_s23, 4),
        "eeg_s12_ipi_mean_s": round(float(eeg_s12_ipi.mean()), 4) if len(eeg_s12_ipi) else np.nan,
        "eeg_s22_ipi_mean_s": round(float(eeg_s22_ipi.mean()), 4) if len(eeg_s22_ipi) else np.nan,
        "et_ttl_in_n": int(len(ttl_times_clean)),
        "et_n_clusters": int(len(clusters)),
        "et_cluster_pulse_counts": ",".join(str(x) for x in burst_lengths),
        "et_sm_dur_s": round(et_sm_dur, 4) if np.isfinite(et_sm_dur) else np.nan,
        "et_pv_dur_s": round(et_pv_dur, 4) if np.isfinite(et_pv_dur) else np.nan,
        "et_sm_20s_n": et_sm_20s_n,
        "et_pv_20s_n": et_pv_20s_n,
        "et_sm_20s_ipi_mean_s": round(et_sm_20s_ipi_mean, 4) if np.isfinite(et_sm_20s_ipi_mean) else np.nan,
        "et_pv_20s_ipi_mean_s": round(et_pv_20s_ipi_mean, 4) if np.isfinite(et_pv_20s_ipi_mean) else np.nan,
        "sm_et_minus_eeg_dur_s": round(sm_drift_s, 4) if np.isfinite(sm_drift_s) else np.nan,
        "pv_et_minus_eeg_dur_s": round(pv_drift_s, 4) if np.isfinite(pv_drift_s) else np.nan,
        "et_gaze_non_mono_n": et_non_mono,
        "et_imu_non_mono_n": imu_non_mono,
        "et_gaze_rows": int(len(et_df)),
        "et_imu_rows": int(len(imu_df)),
    }
    return manifest_row, ttl_row


def main():
    print("=== Step 1: BIDS Structure, Questionnaire & TTL Alignment Audit ===")
    q_summary, enriched_part = audit_top_level_and_questionnaires()
    enriched_part.to_csv(OUTPUT_DIR / "step1_participants_enriched.csv", index=False)
    with open(OUTPUT_DIR / "step1_questionnaire_summary.json", "w", encoding="utf-8") as f:
        json.dump(q_summary, f, indent=2, ensure_ascii=False)

    print(f"Participants: N={q_summary['n_participants']}, sex={q_summary['sex_counts']}, "
          f"app_type={q_summary['app_type_counts']}, age={q_summary['age_mean']}±{q_summary['age_sd']} "
          f"[{q_summary['age_min']}-{q_summary['age_max']}]")
    print(f"SAS: alpha={q_summary['sas']['cronbach_alpha']} (ref {PAPER_REF['sas']['cronbach_alpha']}), "
          f"mean={q_summary['sas']['mean']}±{q_summary['sas']['sd']} [{q_summary['sas']['min']}-{q_summary['sas']['max']}]")
    print(f"MPPUS: alpha={q_summary['mppus']['cronbach_alpha']} (ref {PAPER_REF['mppus']['cronbach_alpha']}), "
          f"mean={q_summary['mppus']['mean']}±{q_summary['mppus']['sd']} [{q_summary['mppus']['min']}-{q_summary['mppus']['max']}]")

    manifest_rows, ttl_rows = [], []
    for sub in SUBJECTS:
        m_row, t_row = audit_subject_files_and_ttl(sub)
        manifest_rows.append(m_row)
        ttl_rows.append(t_row)

    manifest_df = pd.DataFrame(manifest_rows)
    ttl_df = pd.DataFrame(ttl_rows)
    manifest_df.to_csv(OUTPUT_DIR / "step1_bids_manifest.csv", index=False)
    ttl_df.to_csv(OUTPUT_DIR / "step1_ttl_sync_audit.csv", index=False)

    print(f"\nBIDS completeness: {manifest_df['all_files_present'].sum()}/{len(manifest_df)} subjects complete")
    print(f"BIDS events.tsv duplicated triggers: {ttl_df['bids_events_duplicated'].sum()}/{len(ttl_df)} subjects")
    print(f"  vmrk S 12 counts: {ttl_df['vmrk_S12_n'].value_counts().to_dict()} | "
          f"events.tsv raw S 12 counts: {ttl_df['bids_events_S12_raw_n'].value_counts().to_dict()}")
    print(f"  vmrk S 22 counts: {ttl_df['vmrk_S22_n'].value_counts().to_dict()} | "
          f"events.tsv raw S 22 counts: {ttl_df['bids_events_S22_raw_n'].value_counts().to_dict()}")
    print(f"ET TTL clusters == 4: {(ttl_df['et_n_clusters'] == 4).sum()}/{len(ttl_df)}")
    print(f"ET SM duration: {ttl_df['et_sm_dur_s'].mean():.2f}±{ttl_df['et_sm_dur_s'].std(ddof=1):.2f} s "
          f"[{ttl_df['et_sm_dur_s'].min():.2f}-{ttl_df['et_sm_dur_s'].max():.2f}] (ref 609.90±0.01)")
    print(f"ET PV duration: {ttl_df['et_pv_dur_s'].mean():.2f}±{ttl_df['et_pv_dur_s'].std(ddof=1):.2f} s "
          f"[{ttl_df['et_pv_dur_s'].min():.2f}-{ttl_df['et_pv_dur_s'].max():.2f}] (ref 309.90±0.18)")
    print(f"EEG-ET SM dur diff (ET-EEG): mean={ttl_df['sm_et_minus_eeg_dur_s'].mean():.4f} s, "
          f"max|diff|={ttl_df['sm_et_minus_eeg_dur_s'].abs().max():.4f} s")
    print(f"EEG-ET PV dur diff (ET-EEG): mean={ttl_df['pv_et_minus_eeg_dur_s'].mean():.4f} s, "
          f"max|diff|={ttl_df['pv_et_minus_eeg_dur_s'].abs().max():.4f} s")
    print(f"ET non-monotonic timestamps: gaze>0 in {(ttl_df['et_gaze_non_mono_n'] > 0).sum()}/30, "
          f"imu>0 in {(ttl_df['et_imu_non_mono_n'] > 0).sum()}/30")


if __name__ == "__main__":
    main()
