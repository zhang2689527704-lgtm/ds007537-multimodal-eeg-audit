# Complete 71-Feature Schema, Electrode Partitions, and Preprocessing Specification (`ds007537`)

This document provides the complete, auditable specification of all 71 tabular features, the 64-channel EEG electrode partitions (`Core45`, `19 Peripheral EOG/EMG`, `8 Sensorimotor Rolandic`, `Core37_NoMotor`), and the exact offline vs. strictly causal streaming signal-processing parameters.

## 1. EEG Preprocessing Specification

### 1.1 Offline Reference Pipeline (1,350 synchronized 20-s windows)
- **Notch filter**: Zero-phase FIR 50 Hz notch (`mne.io.Raw.notch_filter(freqs=[50.0], method="fir")`, default Hamming-windowed overlap-add FIR).
- **Bandpass filter**: 2nd-order Butterworth IIR bandpass `0.5–95.0 Hz` (`raw.filter(0.5, 95.0, method="iir", iir_params={"order": 2, "ftype": "butter"})`, forward-backward `sosfiltfilt`).
- **Fast EOG ICA**: Fitted on a `1–45 Hz`, `250 Hz` downsampled copy using `FastICA(n_components=None, max_iter=300, random_state=97)`; EOG components identified via correlation against `["Fp1", "Fp2", "AF7", "AF8", "F7", "F8"]` (`ica.find_bads_eog`), capped at `<= 5` components per subject, then applied to the 1000 Hz recording. **Note**: No EMG ICA component rejection was applied in the offline baseline (explicitly audited in Section 5.2 / `R1-M1`).
- **Bad-channel detection & interpolation**: On a `0.5–45 Hz` copy, flag channels with `|z(var)| > 3.0` OR mean correlation with 6 nearest spatial neighbors `< 0.35`, then spherically interpolate (`raw.interpolate_bads`) and re-reference to full 64-channel Common Average Reference (CAR).
- **Clean-window flag**: `eeg_clean_flag = 1` iff peak absolute amplitude within the 20-s window `<= 300 uV` (`1,266 / 1,350 = 93.78%` pass).

### 1.2 Repaired Strictly Causal Continuous-State Streaming Pipeline (Zero Future Lookahead)
- **Continuous-state causal IIR**: Subtract strictly causal recording-start sample anchor `x0 = eeg_all[:, 0:1]`, then pass continuously forward from `t = 0` with persistent filter states `zi` through 2nd-order Butterworth `48.5–51.5 Hz` bandstop (`SOS_NOTCH_EEG`) and `0.5–95.0 Hz` bandpass (`SOS_BP_EEG`) via `scipy.signal.sosfilt`.
- **Causal bad-channel-masked CAR**: Within each 20-s window, exclude channels with `peak > 500 uV`, `var <= 1e-15`, or `var > 10 * median(var)` from the CAR mean (fallback: lowest-variance 75% channels). Clean pass rate (`<= 300 uV` on valid reference channels): **`1,226 / 1,350 (90.81%)`**, median peak **`152.6 uV`**, 50 Hz residual ratio median **`0.0628`**.
- **Independent Core45 masked CAR**: For `Pure Core45`, apply causal masked CAR strictly within the 45 non-peripheral channels (preventing any peripheral EOG/EMG bleed through CAR).

## 2. 64-Channel Electrode Partitions (Extended 10-20 CapTrak)

- **19 Excluded Peripheral EOG/EMG Electrodes**:
  `AF3, AF4, AF7, AF8, AFz, F7, F8, FT7, FT8, FT9, FT10, Fp1, Fp2, T7, T8, TP7, TP8, TP9, TP10`
- **45 Retained Cortical-Core Electrodes (`Pure Core45`)**:
  `C1, C2, C3, C4, C5, C6, CP1, CP2, CP3, CP4, CP5, CP6, CPz, Cz, F1, F2, F3, F4, F5, F6, FC1, FC2, FC3, FC4, FC5, FC6, FCz, Fz, O1, O2, Oz, P1, P2, P3, P4, P5, P6, P7, P8, PO3, PO4, PO7, PO8, POz, Pz`
- **8 Sensorimotor Rolandic Electrodes Excluded in `Core37_NoMotor` (Mu-ERD Control)**:
  `C1, C2, C3, C4, CP1, CP2, CP3, CP4`
- **37 Non-Motor, Non-Peripheral Cortical Electrodes (`Core37_NoMotor`)**:
  `C5, C6, CP5, CP6, CPz, Cz, F1, F2, F3, F4, F5, F6, FC1, FC2, FC3, FC4, FC5, FC6, FCz, Fz, O1, O2, Oz, P1, P2, P3, P4, P5, P6, P7, P8, PO3, PO4, PO7, PO8, POz, Pz`

## 3. Complete 71-Feature Definition Table

### 3.1 EEG Tabular Features (39 dimensions)
| # | Feature Name | Unit | Definition | Offline vs. Streaming |
|---|---|---|---|---|
| 1–5 | `eeg_snr_{Delta,Theta,Alpha,Beta,Gamma}` | dB | Channel-averaged `10*log10(P_band / P_noise)`, `P_noise = [45,95]\[48,52] Hz`, Welch 4-s Hann | Offline 64-ch CAR; Streaming masked CAR |
| 6–10 | `eeg_logp_{Delta,Theta,Alpha,Beta,Gamma}` | dB re V²/Hz | Channel-averaged `10*log10(P_band + 1e-30)` | Same |
| 11–15 | `eeg_relp_{Delta,Theta,Alpha,Beta,Gamma}` | ratio [0,1] | `P_band / P_[0.5,45 Hz]` averaged across channels | Same |
| 16–20 | `eeg_frontal_mid_logp_{Delta,Theta,Alpha,Beta,Gamma}` | dB re V²/Hz | Mean log power over `AFz, Fz, FCz, F1, F2, FC1, FC2` | Same |
| 21–24 | `eeg_central_logp_{Theta,Alpha,Beta,Gamma}` | dB re V²/Hz | Mean log power over 17 central channels (`FC3..CP4`) | Same |
| 25–27 | `eeg_parietal_logp_{Theta,Alpha,Beta}` | dB re V²/Hz | Mean log power over 14 parietal channels (`P7..CP4`) | Same |
| 28–31 | `eeg_occipital_logp_{Theta,Alpha,Beta,Gamma}` | dB re V²/Hz | Mean log power over `PO7, PO3, POz, PO4, PO8, O1, Oz, O2` | Same |
| 32–35 | `eeg_temporal_logp_{Theta,Alpha,Beta,Gamma}` | dB re V²/Hz | Mean log power over 10 temporal channels (`FT9..TP10`) | Same |
| 36 | `eeg_theta_alpha_diff_db` | dB | `eeg_frontal_mid_logp_Theta - eeg_occipital_logp_Alpha` | Same |
| 37 | `eeg_global_alpha_minus_theta_snr` | dB | `eeg_snr_Alpha - eeg_snr_Theta` | Same |
| 38 | `eeg_engagement_beta_at` | ratio | Mean across channels of `relp_Beta / (relp_Alpha + relp_Theta)` | Same |
| 39 | `eeg_faa_f4_f3` | dB | `L_{F4,Alpha} - L_{F3,Alpha}` | Same |

### 3.2 Eye-Tracking & IMU Features (22 offline / 19 streaming; 16 offline GeoFree / 13 streaming GeoFree)
| # | Feature Name | Unit | GeoFree? | Streaming? | Definition |
|---|---|---|---|---|---|
| 40 | `et_valid_pct` | % | Yes | Yes | Fraction of ET samples with `gaze_status == 0` |
| 41–43 | `et_pupil_{left,right,mean}_mm` | mm | Yes (optical*) | Yes | Mean pupil diameter in `[1.5, 9.0] mm` (*excluded in strict pupil-free `EEG+Auto`) |
| 44–45 | `et_pupil_{sd,diff}_mm` | mm | Yes (optical*) | Yes | Within-window pupil SD and `|left - right|` |
| 46 | `et_gaze_x_mean` | norm [0,1] | **Excluded** | Yes | Mean horizontal gaze coordinate |
| 47 | `et_gaze_x_sd` | norm | Yes | Yes | SD of horizontal gaze coordinate |
| 48 | `et_gaze_y_mean` | norm [0,1] | **Excluded** | Yes | Mean vertical gaze coordinate (primary posture shortcut) |
| 49 | `et_gaze_y_sd` | norm | Yes | Yes | SD of vertical gaze coordinate |
| 50 | `et_gaze_dispersion` | norm | Yes | Yes | `sqrt(gaze_x_sd^2 + gaze_y_sd^2)` |
| 51 | `et_gaze_stability` | [0,1] | Yes | Yes | `1 / (1 + 10 * gaze_dispersion)` |
| 52 | `et_gaze_vel_med` | norm/s | Yes | Yes | Median 2D gaze speed `sqrt(dx^2+dy^2)/dt` |
| 53–54 | `et_gaze3d_z_{med,sd}_mm` | mm | **Excluded** | Yes | Median & SD of 3D viewing depth `Z` in `(50, 10000) mm` |
| 55–57 | `et_ivt_{fixation,saccade,eyesnotfound}_pct` | % | Yes | **Excluded** | Offline Tobii Pro Lab I-VT event proportions |
| 58–59 | `imu_accel_clean_{mean,sd}` | m/s² | **Excluded** | Yes | Masked 3-axis accel magnitude in `[7.0, 13.0] m/s²` (`>=50%` valid) |
| 60–61 | `imu_gyro_{mean,sd}` | deg/s | Yes | Yes | Mean & SD of 3-axis angular velocity magnitude |

### 3.3 Autonomic PPG & GSR Features (10 dimensions)
| # | Feature Name | Unit | Definition | Offline vs. Repaired Streaming |
|---|---|---|---|---|
| 62 | `ppg_n_beats` | count | Detected systolic peaks in 20-s window | Offline `filtfilt` 0.5–5 Hz; Streaming continuous `sosfilt` |
| 63 | `ppg_hr_bpm` | bpm | `60 / mean(valid_IBI)` | Streaming requires `ppg_sqi >= 0.60` & beat-to-beat IBI QC |
| 64–65 | `ppg_{rmssd,sdnn}_ms` | ms | Ultra-short-term (20-s, exploratory) RMSSD & SDNN | Streaming enforces `|IBI-med|/med <= 0.25`, `|dIBI| <= 0.25 s`, `ppg_sqi >= 0.70` |
| 66–67 | `gsr_scl_{mean_uS,slope_uS_s}` | µS, µS/s | Mean & OLS slope of 10 Hz tonic SCL | Offline `cvxEDA`; Streaming continuous 0.05 Hz `sosfilt` |
| 68 | `gsr_phasic_mean_uS` | µS | Mean nonnegative phasic conductance | Offline `cvxEDA`; Streaming causal 1 Hz smooth + 8-s rolling-min trough |
| 69–70 | `gsr_scr_{count,rate_per_min}` | count, /min | Detected SCR peaks & rate (`count * 3`) | Offline NeuroKit `eda_peaks`; Streaming `height >= 0.02 uS, prom >= 0.015 uS, dist >= 1.5 s` |
| 71 | `gsr_scr_amp_uS` | µS | Mean peak amplitude (`NaN` when `count == 0`) | Same |
