# Methodological Audit, Biophysical Artifact Decoupling, and Repaired Causal Streaming Benchmark on OpenNeuro `ds007537`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset: OpenNeuro ds007537 v2.0.2](https://img.shields.io/badge/Dataset-OpenNeuro%20ds007537%20v2.0.2-teal.svg)](https://doi.org/10.18112/openneuro.ds007537.v2.0.2)

End-to-end reproducible codebase and CSV/JSON summary outputs for a comprehensive methodological audit of naturalistic smartphone-use multimodal neurophysiology (**64-ch 1000 Hz EEG**, **Tobii ~100.1 Hz Eye-Tracking**, **~196–201 Hz 6-axis IMU**, **1000 Hz AUX PPG/GSR**, touch gestures, and **SAS/MPPUS** questionnaires; $N=30$, 1,350 synchronized 20-s TTL windows).

## Key Scientific & Methodological Findings

1. **Data Provenance Audit & Table 1 Reproduction**
   - Reproduces all 10 EEG band SNRs in *Scientific Data* Table 1 ($\max |\Delta| \le 0.029\text{ dB}$).
   - Identifies four recording/metadata anomalies: duplicate TTL trigger rows across all 30 subjects, IMU accelerometer drop-zero/partial-axis failure in 6 subjects (114 masked windows) plus monotonic cross-subject calibration drift ($\rho = -0.811$), `mppus.tsv` direct-sum discrepancy (with `mppus.json` verified to contain no reverse-coding flags), and `tab/tap` gesture label typo.
2. **Biophysical Artifact Dissociation & Non-Motor, Pupil-Free Cortical Lower Bound**
   - Offline Occipital Gamma surge is tightly locked to the posterior-inferior rim (`+5.37 dB` vs. central `+0.71 dB`, frontal `+0.03 dB`) and vanishes in `SNR_Gamma` ($q=0.497$), reflecting unremoved neck-flexor EMG during downward gaze.
   - Offline central Alpha drop is contralateral sensorimotor Rolandic Mu-ERD (`C3` vs. `C4` $p = 7.27 \times 10^{-6}$, unilateral in right-handed vs. bilateral in two-handed users, correlated with touch gesture rate $\rho = -0.538, p = 0.0022$).
   - After removing all 6 geometry columns, all near-triad/luminance-modulated pupil columns, 19 peripheral EOG/EMG electrodes, and 8 sensorimotor Rolandic electrodes (`Core37_NoMotor + Auto`), Binary SM vs. PV decoding remains significantly above chance (`Nested LogReg` F1 = `0.735`, AUC = `0.825`, $B=200$ in-fold retrained subject-level permutation two-sided $p = 0.005, q = 0.023$), whereas active `SV vs. Game` drops to chance (`AUC = 0.550`, Fisher $p = 1.00$).
3. **Causal Streaming DSP Repair & Offline–Streaming Statistical Parity**
   - Fixing cold-start 0.5 Hz `sosfilt` DC-step ringing with continuous-state `zi` streaming + causal bad-channel-masked CAR restores $\le 300\,\mu\text{V}$ EEG cleanliness from `0.0%` (`5,439 µV` median) to **`90.81%`** (`152.6 µV` median).
   - Replacing lagging 0.05 Hz GSR lowpass with a causal 8-s rolling-minimum trough baseline (`0.02 µS` criterion) raises PV SCR retention from `40.7%` to **`67.8%`**; beat-to-beat PPG IBI QC resolves extreme ultra-short-term RMSSD outliers (`sub-10`: `172.6 → 114.8 ms`).
   - Once repaired, causal streaming achieves **statistical parity** with offline ICA across all 3 model families (`Nested LogReg`, `Compact TabMLP-24`, `FastMMNet-48`) and regimes (`0/12` paired Wilcoxon significant, all $q \ge 0.722$), and within the modal-specific `Strict EEG-Clean` cohort ($N=17/16$, all $q \ge 0.163$).
4. **Nested Multi-Model Benchmarks, Protocol Alignment, & Edge Efficiency**
   - Under strict outer LOSO + inner `GroupKFold-4`, regularized `Nested LogReg` outperforms over-parameterized `FastMMNet` (~36k params) on clean GeoFree 3-class (`0.624` vs. `0.518`), and occupies only **`0.81 KB`** (`0.07 ms` CPU inference, 3-class streaming F1 = `0.683` vs. `FastMMNet` `0.668` at `155.5 KB`).
   - Clarifies that the BB-STT preprint already employed subject-wise 5-fold CV, while random window 5-fold leaks `+26–35 pp` relative to strict LOSO under matched no-PPG 1-s and 20-s protocols (3 seeds).
   - `PV-Only` negative control confirms post-task PV windows alone cannot decode prior active app type (`AUC = 0.454–0.508`, Fisher $p \ge 0.276$); post-hoc 5-min PV calibration (`Drop-7` carryover: `22/28`, Fisher $q = 0.023$) shows non-significant paired gain over zero-shot (`p = 0.670–0.726`) and should be viewed strictly as motivation for future *pre-task* resting-baseline protocols.
   - Within-SM cross-modal coupling strengthens after time-on-task detrending (`15 → 17/77`) and first-differencing (`20/77` passing BH-FDR $q < 0.05$).

## Repository Structure

```text
├── audit_repro/                  # Step 1 & 4: BIDS/TTL sync audit, Table 1 EEG/ET/PPG-GSR repro, anomaly registry
├── analysis_step2/               # Step 2: 20-s TTL multimodal alignment, paired tests & cross-modal coupling
├── modeling_step3_5/             # Step 3–5: Repaired causal streaming DSP, EMG/Mu-ERD controls, nested LOSO,
│   ├── build_streaming_dataset_and_timing.py          # Continuous-state causal EEG/GSR/PPG extractor
│   ├── run_revision_neurophys_and_qc_controls.py      # Neck EMG, Mu-ERD, Core37_NoMotor, Strict EEG-Clean, detrending
│   ├── run_revision_step4_nested_and_controls.py      # Nested multi-model LOSO, B=200 retrained perms, PV-Only, BB-STT
│   ├── run_revision_step5_unified_timing_and_edge.py  # Uncontended 150-win timing, 3-seed OOF INT8 & LogReg edge bench
│   └── outputs/                                       # Reproducible CSV/JSON results (incl. revision_v2/ & path1_ablations/)
├── docs/
│   └── FEATURE_SCHEMA_71D.md                          # Complete 71-feature schema, 64-ch partitions & DSP specs
├── requirements.txt
└── LICENSE                                            # MIT License
```

## Quick Reproduction Guide

1. **Download OpenNeuro `ds007537` (v2.0.2)** into `./ds007537/` (excluded from Git via `.gitignore` due to multi-GB raw BrainVision files):
   - Dataset DOI: https://doi.org/10.18112/openneuro.ds007537.v2.0.2
2. **Install Python dependencies** (verified on Python 3.11, Intel Core i7-14650HX, 32 GB RAM, NVIDIA RTX 5060 Laptop GPU, PyTorch `2.10.0+cu128`):
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the end-to-end pipeline**:
   ```bash
   python audit_repro/run_all.py
   python analysis_step2/run_step2_all.py
   python modeling_step3_5/build_streaming_dataset_and_timing.py
   python modeling_step3_5/run_revision_neurophys_and_qc_controls.py
   python modeling_step3_5/run_loso_classification.py
   python modeling_step3_5/run_regression_fairness_sensitivity.py
   python modeling_step3_5/run_revision_step4_nested_and_controls.py
   python modeling_step3_5/run_revision_step5_unified_timing_and_edge.py
   python modeling_step3_5/make_step3_5_figures_and_report.py
   python modeling_step3_5/make_path1_ablation_figures.py
   ```

## Hardware & Software Provenance

- **Host CPU**: Intel(R) Core(TM) i7-14650HX (16 physical cores / 24 threads, 2.20 GHz base), `OMP_NUM_THREADS=1`
- **Memory & GPU**: 31.7 GiB RAM, NVIDIA GeForce RTX 5060 Laptop GPU
- **Software**: Python `3.11.13`, PyTorch `2.10.0+cu128`, NumPy `2.1.3`, SciPy `1.15.3`, scikit-learn `1.6.1`, MNE-Python, NeuroKit2

## License & Ethics

- Code and analysis artifacts are released under the [MIT License](LICENSE).
- Original physiological recordings (`ds007537`) remain governed by their CC0 OpenNeuro release and TU Berlin ethics approval.
