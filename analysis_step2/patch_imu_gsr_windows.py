"""Fast patch: apply tightened IMU gravity validity [7.0, 13.0] m/s^2 and GSR SCR NaN-on-zero-count
directly to windows_20s_multimodal.csv (matching updated build_20s_dataset.py without re-running ICA)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BIDS_ROOT = Path(r"f:\A multimodal dataset of EEG\ds007537")
OUT_DIR = Path(r"f:\A multimodal dataset of EEG\analysis_step2\outputs")
ONE_SEC_LO, ONE_SEC_HI = 0.95, 1.05
EPOCH_SEC = 20.0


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
    with open(str(tsv_path).replace(".tsv.gz", ".json"), "r", encoding="utf-8") as f:
        cols = json.load(f)["Columns"]
    return pd.read_csv(tsv_path, sep="\t", header=None, names=cols, na_values="n/a", keep_default_na=True)


def main():
    win_path = OUT_DIR / "windows_20s_multimodal.csv"
    df = pd.read_csv(win_path)

    # 1. Fix GSR SCR amplitude zero-inflation (NaN when gsr_scr_count == 0)
    n_zero_scr = int((df["gsr_scr_count"] == 0).sum())
    df.loc[df["gsr_scr_count"] == 0, "gsr_scr_amp_uS"] = np.nan
    print(f"Patched GSR SCR amp -> NaN for {n_zero_scr}/{len(df)} zero-SCR windows.")

    # 2. Recompute IMU accel with physical gravity bounds [7.0, 13.0] m/s^2
    n_corrupt_wins = 0
    for sub in sorted(df["subject"].unique()):
        beh = BIDS_ROOT / sub / "beh"
        imu = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-imu_physio.tsv.gz")
        ev = read_bids_tsv_gz(beh / f"{sub}_task-phoneuse_recording-cyclopean_physioevents.tsv.gz")
        for c in ["timestamp", "accel_x", "accel_y", "accel_z"]:
            imu[c] = pd.to_numeric(imu[c], errors="coerce")
        ttl_in = ev[(ev["direction"].astype(str) == "in") & (pd.to_numeric(ev["value"], errors="coerce") == 1.0)]
        ts_us = np.sort(pd.to_numeric(ttl_in["onset"], errors="coerce").dropna().values)
        t0_us = float(np.nanmin([imu["timestamp"].min(), ts_us.min()]))
        t_s = (ts_us - t0_us) / 1e6
        ts_us = ts_us[t_s > 1.0]
        t_s = t_s[t_s > 1.0]
        clusters = split_consecutive(np.where((np.diff(t_s) >= ONE_SEC_LO) & (np.diff(t_s) <= ONE_SEC_HI))[0])

        sm_t0 = float(ts_us[clusters[0][-1] + 1])
        pv_mid = ts_us[(ts_us > ts_us[clusters[2][-1] + 1] + 0.5e6) & (ts_us < ts_us[clusters[3][0]] - 0.5e6)]
        pv_t0 = float(pv_mid[0] - 20.0e6) if len(pv_mid) == 14 else float(ts_us[clusters[2][-1] + 1])

        sub_idx = df.index[df["subject"] == sub]
        for idx in sub_idx:
            sess = df.at[idx, "session"]
            rel0 = float(df.at[idx, "rel_start_s"])
            t0 = sm_t0 if sess == "SM" else pv_t0
            a_us, b_us = t0 + rel0 * 1e6, t0 + (rel0 + EPOCH_SEC) * 1e6
            iw = imu[(imu["timestamp"] >= a_us) & (imu["timestamp"] < b_us)]
            ac = iw[["accel_x", "accel_y", "accel_z"]].dropna().to_numpy()
            if len(ac) >= 5:
                mag = np.sqrt((ac ** 2).sum(axis=1))
                valid = (mag >= 7.0) & (mag <= 13.0)
                drop_pct = float((~valid).mean() * 100.0)
                clean = mag[valid]
                if len(clean) >= max(5, int(0.5 * len(mag))):
                    df.at[idx, "imu_accel_clean_mean"] = round(float(clean.mean()), 4)
                    df.at[idx, "imu_accel_clean_sd"] = round(float(clean.std()), 4)
                else:
                    df.at[idx, "imu_accel_clean_mean"] = np.nan
                    df.at[idx, "imu_accel_clean_sd"] = np.nan
                    n_corrupt_wins += 1
                df.at[idx, "imu_accel_drop_pct"] = round(drop_pct, 2)
            else:
                df.at[idx, "imu_accel_clean_mean"] = np.nan
                df.at[idx, "imu_accel_clean_sd"] = np.nan
                df.at[idx, "imu_accel_drop_pct"] = 100.0
                n_corrupt_wins += 1

    df.to_csv(win_path, index=False)
    cache_dir = OUT_DIR / "subject_cache"
    if cache_dir.exists():
        n_cache = 0
        for sub, g_sub in df.groupby("subject"):
            cp = cache_dir / f"{sub}_windows.csv"
            if cp.exists():
                g_sub.to_csv(cp, index=False)
                n_cache += 1
        print(f"Synchronized {n_cache} subject_cache CSVs with patched IMU/GSR bounds.")
    print(f"Patched IMU [7.0, 13.0] m/s^2 across 1,350 windows; masked {n_corrupt_wins} corrupt windows to NaN.")
    print(f"Remaining IMU accel range: {df['imu_accel_clean_mean'].min():.3f} - {df['imu_accel_clean_mean'].max():.3f} m/s^2")
    print(f"GSR SCR amp non-zero mean: SM={df.loc[df.session=='SM','gsr_scr_amp_uS'].mean():.3f}, PV={df.loc[df.session=='PV','gsr_scr_amp_uS'].mean():.3f} uS")


if __name__ == "__main__":
    main()
