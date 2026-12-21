"""Step 3: Reproduce Scientific Data EEG Technical Validation (Table 1) across all N=30 subjects.

Runs the exact MNE preprocessing pipeline from the paper (50 Hz notch, 0.5-95 Hz 2nd-order
Butterworth zero-phase, ICA find_bads_eog z>3.0 up to 5 components, bad channels var |z|>3
or 6-NN corr <0.35, spherical-spline interpolation, common average reference, 20 s epoch
±300 uV rejection, Welch 4 s PSD SNR).

Evaluates BOTH:
  - Mode A (dedup_30_15): true unique 30 SM / 15 PV 20-s segments (fixing the duplicate trigger bug)
  - Mode B (paper_dup_60_30): raw duplicated 60 SM / 30 PV markers matching official script & Table 1
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import warnings

# Prevent BLAS oversubscription inside multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from scipy.signal import welch
from scipy.stats import trim_mean

from config import BIDS_ROOT, OFFICIAL_REPO, OUTPUT_DIR, PAPER_REF, SUBJECTS

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

SEED = 97
BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}
NOISE_BAND = (45.0, 95.0)
LINE_NOISE = 50.0
SNR_LINE_EXCL = 2.0
EPOCH_SEC = 20.0
AMP_REJECT_V = 300e-6
BAD_CH_Z_THRESH = 3.0
BAD_CH_CORR_THRESH = 0.35
N_NEIGHBOUR_CH = 6
EOG_CHANNELS = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8"]
N_EOG_EXCLUDE_MAX = 5
WELCH_WINDOW_S = 4.0


def load_bids_eeg_raw(sub: str) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """Load BrainVision EEG + BIDS channels.tsv + CapTrak electrodes.tsv + events.tsv."""
    eeg_dir = BIDS_ROOT / sub / "eeg"
    vhdr = eeg_dir / f"{sub}_task-phoneuse_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)

    ch_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_channels.tsv", sep="\t")
    type_map = {}
    for _, r in ch_df.iterrows():
        name = str(r["name"])
        t = str(r["type"]).upper()
        if name in raw.ch_names:
            type_map[name] = "eeg" if t == "EEG" else "misc"
    raw.set_channel_types(type_map, verbose=False)

    # Apply CapTrak montage (meters, head frame)
    elec_df = pd.read_csv(eeg_dir / f"{sub}_space-CapTrak_electrodes.tsv", sep="\t")
    with open(eeg_dir / f"{sub}_space-CapTrak_coordsystem.json", "r", encoding="utf-8") as f:
        coord_meta = json.load(f)
    ch_pos = {}
    for _, r in elec_df.iterrows():
        name = str(r["name"])
        if name in raw.ch_names and type_map.get(name) == "eeg":
            try:
                x, y, z = float(r["x"]), float(r["y"]), float(r["z"])
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                    ch_pos[name] = np.array([x, y, z], dtype=float)
            except (ValueError, TypeError):
                pass
    lm = coord_meta.get("AnatomicalLandmarkCoordinates", {})
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.array(lm["NAS"], dtype=float) if "NAS" in lm else None,
        lpa=np.array(lm["LPA"], dtype=float) if "LPA" in lm else None,
        rpa=np.array(lm["RPA"], dtype=float) if "RPA" in lm else None,
        coord_frame="head",
    )
    raw.set_montage(montage, on_missing="warn", verbose=False)

    ev_df = pd.read_csv(eeg_dir / f"{sub}_task-phoneuse_events.tsv", sep="\t")
    return raw, ev_df


def compute_line_noise_ratio(raw: mne.io.BaseRaw) -> float:
    """Pre-notch 50 Hz power ratio vs flanking 45-47 & 53-55 Hz bands across EEG channels."""
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    sfreq = raw.info["sfreq"]
    # Sample first 120 s to keep diagnostic fast
    n_samp = min(int(120 * sfreq), raw.n_times)
    data = raw.get_data(picks=picks, start=0, stop=n_samp)
    freqs, psd = welch(data, fs=sfreq, nperseg=int(4 * sfreq), axis=-1)
    p50 = psd[:, (freqs >= 49.0) & (freqs <= 51.0)].mean()
    pflank = psd[:, ((freqs >= 45.0) & (freqs <= 47.0)) | ((freqs >= 53.0) & (freqs <= 55.0))].mean()
    return float(p50 / (pflank + 1e-30))


def detect_bad_channels(raw: mne.io.BaseRaw) -> tuple[list[str], list[str], list[str]]:
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    raw_bad = raw.copy().filter(0.5, 45.0, verbose=False)
    data = raw_bad.get_data(picks=picks)

    var = np.var(data, axis=1)
    z_var = (var - np.mean(var)) / (np.std(var) + 1e-12)
    var_bads = [raw_bad.ch_names[picks[i]] for i in np.where(np.abs(z_var) > BAD_CH_Z_THRESH)[0]]

    corr_bads = []
    pos = np.array([raw_bad.info["chs"][p]["loc"][:3] for p in picks])
    # Fast correlation matrix across all 64 channels
    corr_mat = np.corrcoef(data)
    for i in range(len(picks)):
        dists = np.linalg.norm(pos - pos[i], axis=1)
        dists[i] = np.inf
        nn_idx = np.argsort(dists)[:N_NEIGHBOUR_CH]
        if float(np.nanmean(corr_mat[i, nn_idx])) < BAD_CH_CORR_THRESH:
            corr_bads.append(raw_bad.ch_names[picks[i]])

    all_bads = sorted(set(var_bads) | set(corr_bads))
    return all_bads, sorted(var_bads), sorted(corr_bads)


def compute_spectral_snr(data: np.ndarray, sfreq: float) -> dict:
    """Compute Welch 4-s PSD SNR across channels (data shape: n_ch x n_times)."""
    nperseg = int(sfreq * WELCH_WINDOW_S)
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)

    noise_mask = (freqs >= NOISE_BAND[0]) & (freqs <= NOISE_BAND[1])
    line_mask = (freqs >= LINE_NOISE - SNR_LINE_EXCL) & (freqs <= LINE_NOISE + SNR_LINE_EXCL)
    valid_noise = noise_mask & ~line_mask
    noise_power = psd[:, valid_noise].mean(axis=-1)

    out = {}
    for band_name, (flo, fhi) in BANDS.items():
        bmask = (freqs >= flo) & (freqs <= fhi)
        bpow = psd[:, bmask].mean(axis=-1)
        snr_db = 10.0 * np.log10((bpow + 1e-30) / (noise_power + 1e-30))
        out[f"snr_{band_name}_mean"] = float(snr_db.mean())
        out[f"snr_{band_name}_sd"] = float(snr_db.std())
        out[f"snr_{band_name}_median"] = float(np.median(snr_db))
        out[f"logpower_{band_name}"] = 10.0 * np.log10(bpow + 1e-30)
    return out


def extract_segments_and_snr(raw: mne.io.BaseRaw, onsets_s: np.ndarray) -> tuple[dict, dict | None]:
    sfreq = raw.info["sfreq"]
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    full_data = raw.get_data(picks=picks)
    n_times = full_data.shape[1]
    win_samp = int(round(EPOCH_SEC * sfreq))

    n_total = len(onsets_s)
    n_rej = 0
    clean_chunks = []
    clean_dur = 0.0

    for onset in onsets_s:
        i0 = int(round(onset * sfreq))
        i1 = min(i0 + win_samp + 1, n_times)  # MNE crop(tmin, tmax) is inclusive
        if (i1 - i0) < int(sfreq):
            n_rej += 1
            continue
        seg = full_data[:, i0:i1]
        if np.max(np.abs(seg)) > AMP_REJECT_V:
            n_rej += 1
            continue
        clean_chunks.append(seg)
        clean_dur += (i1 - i0 - 1) / sfreq

    qc = {
        "n_total": n_total,
        "n_rejected": n_rej,
        "n_accepted": len(clean_chunks),
        "clean_dur_s": round(clean_dur, 1),
        "rej_pct": round(n_rej / n_total * 100.0, 2) if n_total > 0 else 0.0,
    }
    if not clean_chunks:
        return qc, None
    concat = np.concatenate(clean_chunks, axis=1)
    snr_res = compute_spectral_snr(concat, sfreq)
    return qc, snr_res


def process_subject(sub: str) -> tuple[dict, dict]:
    t0 = time.time()
    np.random.seed(SEED)
    random.seed(SEED)

    raw, ev_df = load_bids_eeg_raw(sub)
    raw.pick_types(eeg=True, eog=False, ecg=False, misc=False, stim=False, exclude="bads")
    pre_line_ratio = compute_line_noise_ratio(raw)

    # 1. Notch 50 Hz (spectrum_fit)
    raw.notch_filter(freqs=[LINE_NOISE], method="spectrum_fit", verbose=False)
    # 2. Bandpass 0.5-95 Hz IIR Butterworth order 2 zero-phase
    raw.filter(l_freq=0.5, h_freq=95.0, method="iir",
               iir_params=dict(order=2, ftype="butter"), verbose=False)

    # 3. ICA + EOG removal
    ica = ICA(n_components=None, random_state=SEED, verbose=False)
    ica.fit(raw, verbose=False)
    eog_idx, _ = ica.find_bads_eog(raw, ch_name=EOG_CHANNELS, verbose=False)
    excluded = [int(i) for i in eog_idx[:N_EOG_EXCLUDE_MAX]]
    ica.exclude = excluded
    ica.apply(raw, verbose=False)

    # 4. Bad channel detection + spherical-spline interpolation
    all_bads, var_bads, corr_bads = detect_bad_channels(raw)
    interp_ok = 1
    if all_bads:
        raw.info["bads"] = all_bads
        try:
            raw.interpolate_bads(reset_bads=True, verbose=False)
        except Exception:
            interp_ok = 0

    # 5. Common average reference
    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj()

    # Extract marker onsets for Mode A (dedup 30/15) and Mode B (paper dup 60/30)
    def get_onsets(code_num: str, dedup: bool) -> np.ndarray:
        pat = re.compile(rf"S\s*{code_num}$")
        m = ev_df["trial_type"].astype(str).str.strip().apply(lambda s: bool(pat.search(s)))
        sub_ev = ev_df[m]
        if dedup:
            sub_ev = sub_ev.drop_duplicates(subset=["sample"])
        return np.sort(sub_ev["onset"].to_numpy(dtype=float))

    row = {
        "subject": sub,
        "n_eeg_ch": len(raw.ch_names),
        "pre_notch_50hz_ratio": round(pre_line_ratio, 2),
        "n_ica_total": int(ica.n_components_),
        "n_ica_eog_excluded": len(excluded),
        "ica_eog_ids": ",".join(str(i) for i in excluded),
        "n_bad_channels": len(all_bads),
        "n_bad_var": len(var_bads),
        "n_bad_corr": len(corr_bads),
        "bad_channels": ",".join(all_bads),
        "interp_ok": interp_ok,
    }
    topomap_entry = {"ch_names": list(raw.ch_names)}

    for mode_tag, dedup in [("dedup", True), ("dup", False)]:
        for cond_tag, code_num in [("sm", "12"), ("pv", "22")]:
            onsets = get_onsets(code_num, dedup=dedup)
            qc, snr = extract_segments_and_snr(raw, onsets)
            prefix = f"{mode_tag}_{cond_tag}"
            row[f"{prefix}_n_total"] = qc["n_total"]
            row[f"{prefix}_n_rejected"] = qc["n_rejected"]
            row[f"{prefix}_n_accepted"] = qc["n_accepted"]
            row[f"{prefix}_rej_pct"] = qc["rej_pct"]
            for band in BANDS:
                row[f"{prefix}_snr_{band}"] = round(snr[f"snr_{band}_mean"], 4) if snr else np.nan
            if mode_tag == "dedup" and snr is not None:
                for band in BANDS:
                    topomap_entry[f"{cond_tag}_{band}"] = snr[f"logpower_{band}"]

    elapsed = time.time() - t0
    print(f"  [{sub}] {elapsed:5.1f}s | 50Hz={pre_line_ratio:6.1f} | ICA={ica.n_components_}(-{len(excluded)}) "
          f"| bads={len(all_bads):2d} | SM_rej={row['dedup_sm_n_rejected']}/{row['dedup_sm_n_total']} "
          f"| SM_Alpha={row['dedup_sm_snr_Alpha']:.2f} PV_Alpha={row['dedup_pv_snr_Alpha']:.2f}", flush=True)
    return row, topomap_entry


def process_subject_cached(sub: str, force: bool = False) -> tuple[dict, dict]:
    cache_dir = OUTPUT_DIR / "eeg_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jpath = cache_dir / f"{sub}.json"
    npath = cache_dir / f"{sub}_topomap.npz"
    if not force and jpath.exists() and npath.exists():
        with open(jpath, "r", encoding="utf-8") as f:
            row = json.load(f)
        npz = np.load(npath, allow_pickle=False)
        tmap = {"ch_names": list(npz["ch_names"])}
        for k in npz.files:
            if k != "ch_names":
                tmap[k] = npz[k]
        print(f"  [{sub}] cached | bads={row['n_bad_channels']:2d} | SM_Alpha={row['dedup_sm_snr_Alpha']:.2f} PV_Alpha={row['dedup_pv_snr_Alpha']:.2f}", flush=True)
        return row, tmap

    row, tmap = process_subject(sub)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    npz_out = {"ch_names": np.array(tmap["ch_names"])}
    for k, v in tmap.items():
        if k != "ch_names":
            npz_out[k] = v
    np.savez_compressed(npath, **npz_out)
    return row, tmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print(f"=== Step 3: EEG Technical Validation (Table 1) Reproduction (N=30, workers={args.workers}) ===", flush=True)
    t_all = time.time()
    results_map: dict[str, tuple[dict, dict]] = {}

    if args.workers <= 1:
        for sub in SUBJECTS:
            results_map[sub] = process_subject_cached(sub, force=args.force)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut_to_sub = {ex.submit(process_subject_cached, sub, args.force): sub for sub in SUBJECTS}
            for fut in concurrent.futures.as_completed(fut_to_sub):
                sub = fut_to_sub[fut]
                results_map[sub] = fut.result()

    rows = []
    topomaps = {f"{c}_{b}": [] for c in ("sm", "pv") for b in BANDS}
    ref_ch_names = None

    for sub in SUBJECTS:
        row, tmap = results_map[sub]
        rows.append(row)
        if ref_ch_names is None:
            ref_ch_names = tmap["ch_names"]
        for c in ("sm", "pv"):
            for b in BANDS:
                key = f"{c}_{b}"
                if key in tmap:
                    idx_map = {ch: i for i, ch in enumerate(tmap["ch_names"])}
                    aligned = np.array([tmap[key][idx_map[ch]] for ch in ref_ch_names])
                    topomaps[key].append(aligned)

    print(f"\nCompleted N=30 EEG reproduction in {(time.time() - t_all)/60:.2f} min.", flush=True)

    qc_df = pd.DataFrame(rows)
    qc_df.to_csv(OUTPUT_DIR / "step3_eeg_qc_repro.csv", index=False)

    # Save grand topomap data (both full per-subject arrays and 20% trimmed mean)
    npz_payload = {"ch_names": np.array(ref_ch_names), "subjects": np.array(SUBJECTS)}
    for k, arr_list in topomaps.items():
        mat = np.vstack(arr_list)
        npz_payload[f"{k}_all"] = mat
        npz_payload[f"{k}_trim20"] = trim_mean(mat, proportiontocut=0.20, axis=0)
    np.savez_compressed(OUTPUT_DIR / "step3_grand_topomap_repro.npz", **npz_payload)

    # Compare against official subject_qc_metrics.csv & published Table 1
    off_df = pd.read_csv(OFFICIAL_REPO / "eeg_results" / "subject_qc_metrics.csv")
    comp_rows = []
    for cond_label, cond_tag, off_prefix in [("SM", "sm", "sm"), ("PV", "pv", "ve")]:
        for band in BANDS:
            ref = PAPER_REF["eeg_table1"][(cond_label, band)]
            off_vals = off_df[f"{off_prefix}_snr_{band}_mean_db"]
            dedup_vals = qc_df[f"dedup_{cond_tag}_snr_{band}"]
            dup_vals = qc_df[f"dup_{cond_tag}_snr_{band}"]
            comp_rows.append({
                "condition": cond_label,
                "band": band,
                "paper_mean": ref["mean"],
                "paper_sd": ref["sd"],
                "paper_median": ref["median"],
                "official_csv_mean": round(float(off_vals.mean()), 3),
                "repro_dup_mean": round(float(dup_vals.mean()), 3),
                "repro_dup_sd": round(float(dup_vals.std(ddof=1)), 3),
                "repro_dedup_mean": round(float(dedup_vals.mean()), 3),
                "repro_dedup_sd": round(float(dedup_vals.std(ddof=1)), 3),
                "repro_dedup_median": round(float(dedup_vals.median()), 3),
                "repro_dedup_min": round(float(dedup_vals.min()), 2),
                "repro_dedup_max": round(float(dedup_vals.max()), 2),
                "diff_dedup_vs_paper": round(float(dedup_vals.mean() - ref["mean"]), 3),
                "diff_dedup_vs_dup": round(float(dedup_vals.mean() - dup_vals.mean()), 4),
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUTPUT_DIR / "step3_eeg_table1_comparison.csv", index=False)

    print("\n=== Table 1 Comparison (dB) ===")
    print(comp_df[["condition", "band", "paper_mean", "repro_dup_mean", "repro_dedup_mean",
                   "diff_dedup_vs_paper", "diff_dedup_vs_dup"]].to_string(index=False))
    print(f"\nQC summary (reproduced): bad_ch mean={qc_df['n_bad_channels'].mean():.2f}±{qc_df['n_bad_channels'].std(ddof=1):.2f} "
          f"[{qc_df['n_bad_channels'].min()}-{qc_df['n_bad_channels'].max()}] (paper 9.60±4.98 [2-20])")
    print(f"ICA EOG excluded: mean={qc_df['n_ica_eog_excluded'].mean():.2f} "
          f"[{qc_df['n_ica_eog_excluded'].min()}-{qc_df['n_ica_eog_excluded'].max()}] (paper 4.57 [2-5])")
    print(f"Epoch rejection (dedup 30/15): SM mean={qc_df['dedup_sm_n_rejected'].mean():.2f}/30 ({qc_df['dedup_sm_rej_pct'].mean():.1f}%), "
          f"PV mean={qc_df['dedup_pv_n_rejected'].mean():.2f}/15 ({qc_df['dedup_pv_rej_pct'].mean():.1f}%)")
    print(f"Epoch rejection (dup 60/30):   SM mean={qc_df['dup_sm_n_rejected'].mean():.2f}/60 ({qc_df['dup_sm_rej_pct'].mean():.1f}%), "
          f"PV mean={qc_df['dup_pv_n_rejected'].mean():.2f}/30 ({qc_df['dup_pv_rej_pct'].mean():.1f}%)")


if __name__ == "__main__":
    main()
