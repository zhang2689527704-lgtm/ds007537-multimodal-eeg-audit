"""Feature definitions, leakage-free per-fold preprocessing, and lightweight multimodal fusion models."""
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Clean Feature Group Definitions (no target leakage) ---
EEG_TAB_COLS = [
    "eeg_snr_Delta", "eeg_snr_Theta", "eeg_snr_Alpha", "eeg_snr_Beta", "eeg_snr_Gamma",
    "eeg_logp_Delta", "eeg_logp_Theta", "eeg_logp_Alpha", "eeg_logp_Beta", "eeg_logp_Gamma",
    "eeg_relp_Delta", "eeg_relp_Theta", "eeg_relp_Alpha", "eeg_relp_Beta", "eeg_relp_Gamma",
    "eeg_frontal_mid_logp_Delta", "eeg_frontal_mid_logp_Theta", "eeg_frontal_mid_logp_Alpha",
    "eeg_frontal_mid_logp_Beta", "eeg_frontal_mid_logp_Gamma",
    "eeg_central_logp_Theta", "eeg_central_logp_Alpha", "eeg_central_logp_Beta", "eeg_central_logp_Gamma",
    "eeg_parietal_logp_Theta", "eeg_parietal_logp_Alpha", "eeg_parietal_logp_Beta",
    "eeg_occipital_logp_Theta", "eeg_occipital_logp_Alpha", "eeg_occipital_logp_Beta", "eeg_occipital_logp_Gamma",
    "eeg_temporal_logp_Theta", "eeg_temporal_logp_Alpha", "eeg_temporal_logp_Beta", "eeg_temporal_logp_Gamma",
    "eeg_theta_alpha_diff_db", "eeg_global_alpha_minus_theta_snr", "eeg_engagement_beta_at", "eeg_faa_f4_f3",
]

ET_IMU_COLS = [
    "et_valid_pct", "et_pupil_left_mm", "et_pupil_right_mm", "et_pupil_mean_mm",
    "et_pupil_sd_mm", "et_pupil_diff_mm",
    "et_gaze_x_mean", "et_gaze_x_sd", "et_gaze_y_mean", "et_gaze_y_sd",
    "et_gaze_dispersion", "et_gaze_stability", "et_gaze_vel_med",
    "et_gaze3d_z_med_mm", "et_gaze3d_z_sd_mm",
    "et_ivt_fixation_pct", "et_ivt_saccade_pct", "et_ivt_eyesnotfound_pct",
    "imu_accel_clean_mean", "imu_accel_clean_sd", "imu_gyro_mean", "imu_gyro_sd",
]

# Strictly Geometry-Free ET+IMU (removes viewing distance/pitch & gravity accel to test fixed-screen transfer)
ET_NOGEOM_COLS = [
    "et_valid_pct", "et_pupil_left_mm", "et_pupil_right_mm", "et_pupil_mean_mm",
    "et_pupil_sd_mm", "et_pupil_diff_mm",
    "et_gaze_x_sd", "et_gaze_y_sd", "et_gaze_dispersion", "et_gaze_stability", "et_gaze_vel_med",
    "et_ivt_fixation_pct", "et_ivt_saccade_pct", "et_ivt_eyesnotfound_pct",
    "imu_gyro_mean", "imu_gyro_sd",
]

# Streaming raw ET+IMU (no offline Tobii Pro Lab I-VT)
ET_STREAM_COLS = [c for c in ET_IMU_COLS if not c.startswith("et_ivt_")]
ET_STREAM_NOGEOM_COLS = [c for c in ET_NOGEOM_COLS if not c.startswith("et_ivt_")]

# 2-coordinate physical screen geometry diagnostic & BB-STT DepthZ-only diagnostic
GEOM_ONLY_COLS = ["et_gaze_y_mean", "et_gaze3d_z_med_mm"]
DEPTHZ_ONLY_COLS = ["et_gaze3d_z_med_mm", "et_gaze3d_z_sd_mm"]
ET_PUPIL_ONLY_COLS = [
    "et_pupil_left_mm", "et_pupil_right_mm", "et_pupil_mean_mm",
    "et_pupil_sd_mm", "et_pupil_diff_mm",
]

# Artifact-masked EEG tabular feature subsets (for A2 causal streaming artifact attribution)
EEG_NO_EOG_EMG_COLS = [
    c for c in EEG_TAB_COLS
    if not c.startswith("eeg_frontal_mid_") and not c.startswith("eeg_temporal_") and c != "eeg_faa_f4_f3"
]
EEG_NO_DELTA_GAMMA_COLS = [
    c for c in EEG_TAB_COLS
    if ("Delta" not in c) and ("Gamma" not in c)
]
EEG_CORTICAL_CORE_COLS = [
    c for c in EEG_NO_EOG_EMG_COLS
    if ("Delta" not in c) and ("Gamma" not in c)
]

AUTO_COLS = [
    "ppg_n_beats", "ppg_hr_bpm", "ppg_rmssd_ms", "ppg_sdnn_ms",
    "gsr_scl_mean_uS", "gsr_scl_slope_uS_s", "gsr_phasic_mean_uS",
    "gsr_scr_count", "gsr_scr_rate_per_min", "gsr_scr_amp_uS",
]

# Static user profile (only non-task-leaking demographics + questionnaires)
PROFILE_COLS = ["age", "sex_male", "sas_total", "mppus_total"]

# Behavioral touch gestures (manual Tobii Pro Lab annotations; auxiliary ablation only)
GESTURE_COLS = ["beh_n_tap", "beh_n_swipe", "beh_n_drag", "beh_n_gestures"]

MODALITY_COLS = {
    "eeg": EEG_TAB_COLS,
    "eeg_no_eog_emg": EEG_NO_EOG_EMG_COLS,
    "eeg_no_delta_gamma": EEG_NO_DELTA_GAMMA_COLS,
    "eeg_cortical_core": EEG_CORTICAL_CORE_COLS,
    "et": ET_IMU_COLS,
    "et_nogeom": ET_NOGEOM_COLS,
    "et_stream": ET_STREAM_COLS,
    "et_stream_nogeom": ET_STREAM_NOGEOM_COLS,
    "et_pupil_only": ET_PUPIL_ONLY_COLS,
    "geom_only": GEOM_ONLY_COLS,
    "depthz_only": DEPTHZ_ONLY_COLS,
    "auto": AUTO_COLS,
    "profile": PROFILE_COLS,
    "gesture": GESTURE_COLS,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_male"] = (out["sex"] == "M").astype(float)
    return out


@dataclass
class FoldStats:
    tab_medians: dict[str, np.ndarray]
    tab_means: dict[str, np.ndarray]
    tab_stds: dict[str, np.ndarray]
    eeg_t_mean: np.ndarray
    eeg_t_std: np.ndarray


class FoldPreprocessor:
    """Strictly fit imputer & StandardScaler on training subjects only, then transform train/test."""

    def __init__(self, modalities: tuple[str, ...]):
        self.modalities = modalities
        self.stats: FoldStats | None = None

    def fit(self, df_train: pd.DataFrame, eeg_tensor_train: np.ndarray) -> "FoldPreprocessor":
        meds, means, stds = {}, {}, {}
        for m in self.modalities:
            arr = df_train[MODALITY_COLS[m]].to_numpy(dtype=np.float32)
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            arr_imp = np.where(np.isfinite(arr), arr, med[None, :])
            mu = arr_imp.mean(axis=0)
            sd = arr_imp.std(axis=0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            meds[m] = med.astype(np.float32)
            means[m] = mu.astype(np.float32)
            stds[m] = sd.astype(np.float32)

        t_clean = np.nan_to_num(eeg_tensor_train.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        t_mu = t_clean.mean(axis=0, keepdims=True)
        t_sd = t_clean.std(axis=0, keepdims=True)
        t_sd = np.where(t_sd < 1e-6, 1.0, t_sd)
        self.stats = FoldStats(meds, means, stds, t_mu.astype(np.float32), t_sd.astype(np.float32))
        return self

    def transform(self, df: pd.DataFrame, eeg_tensor: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        assert self.stats is not None
        out = {}
        for m in self.modalities:
            arr = df[MODALITY_COLS[m]].to_numpy(dtype=np.float32)
            arr = np.where(np.isfinite(arr), arr, self.stats.tab_medians[m][None, :])
            arr = (arr - self.stats.tab_means[m][None, :]) / self.stats.tab_stds[m][None, :]
            out[m] = np.clip(arr, -8.0, 8.0).astype(np.float32)

        t_clean = np.nan_to_num(eeg_tensor.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        t_norm = np.clip((t_clean - self.stats.eeg_t_mean) / self.stats.eeg_t_std, -8.0, 8.0).astype(np.float32)
        return out, t_norm


class EEGSpatialBranch(nn.Module):
    """Lightweight 64-channel spatial attention over (64, 5) band tensor fused with regional EEG features."""

    def __init__(self, n_tab: int, d_model: int = 48, n_heads: int = 2, dropout: float = 0.25):
        super().__init__()
        self.ch_proj = nn.Sequential(
            nn.Linear(5, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 65, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.tab_mlp = nn.Sequential(
            nn.LayerNorm(n_tab),
            nn.Linear(n_tab, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, eeg_tab: torch.Tensor, eeg_64x5: torch.Tensor) -> torch.Tensor:
        bsz = eeg_64x5.shape[0]
        h_ch = self.ch_proj(eeg_64x5)  # (B, 64, d)
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, h_ch], dim=1) + self.pos_emb  # (B, 65, d)
        attn_out, _ = self.attn(seq[:, :1, :], seq, seq, need_weights=False)  # CLS queries all 64 electrodes!
        z_spatial = self.norm1(seq[:, 0, :] + attn_out[:, 0, :])
        z_tab = self.tab_mlp(eeg_tab)
        return self.fuse(torch.cat([z_spatial, z_tab], dim=-1))


class ModalityMLP(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 48, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FastMMNet(nn.Module):
    """Unified lightweight multimodal classifier supporting early, mid_concat, cross_attn, and bbstt_cross_attn fusion."""

    def __init__(
        self,
        modalities: tuple[str, ...],
        n_classes: int,
        fusion_mode: str = "cross_attn",
        d_model: int = 48,
        dropout: float = 0.30,
        use_eeg_spatial: bool = True,
        use_eeg_tab: bool = True,
    ):
        super().__init__()
        self.modalities = tuple(modalities)
        self.fusion_mode = fusion_mode
        self.n_classes = n_classes
        self.d_model = d_model
        self.use_eeg_spatial = use_eeg_spatial
        self.use_eeg_tab = use_eeg_tab
        self.eeg_keys = {"eeg", "eeg_no_eog_emg", "eeg_no_delta_gamma", "eeg_cortical_core", "eeg_pure_core45"}

        if fusion_mode == "early":
            total_dim = sum(len(MODALITY_COLS[m]) for m in self.modalities)
            self.early_net = nn.Sequential(
                nn.LayerNorm(total_dim),
                nn.Linear(total_dim, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(d_model, n_classes)
        else:
            self.encoders = nn.ModuleDict()
            for m in self.modalities:
                if m in self.eeg_keys and self.use_eeg_spatial:
                    self.encoders[m] = EEGSpatialBranch(len(MODALITY_COLS[m]), d_model=d_model, dropout=dropout)
                else:
                    self.encoders[m] = ModalityMLP(len(MODALITY_COLS[m]), d_model=d_model, dropout=dropout)

            n_mod = len(self.modalities)
            if fusion_mode == "mid_concat" or n_mod == 1:
                self.fusion_proj = nn.Sequential(
                    nn.LayerNorm(d_model * n_mod),
                    nn.Linear(d_model * n_mod, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            elif fusion_mode == "cross_attn":
                # Bidirectional cross-modal self-attention across modality tokens + learnable gated pooling
                self.mod_emb = nn.Parameter(torch.randn(1, n_mod, d_model) * 0.02)
                self.cross_attn = nn.MultiheadAttention(d_model, num_heads=2, dropout=dropout, batch_first=True)
                self.norm_ca = nn.LayerNorm(d_model)
                self.ffn = nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                )
                self.norm_ffn = nn.LayerNorm(d_model)
                self.gate_score = nn.Linear(d_model, 1)
                self.fusion_proj = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Dropout(dropout),
                )
            elif fusion_mode == "bbstt_cross_attn":
                # BB-STT-style EEG-queried cross-modal attention: Q=EEG, K/V=non-EEG peripheral tokens
                self.mod_emb = nn.Parameter(torch.randn(1, n_mod, d_model) * 0.02)
                self.cross_attn = nn.MultiheadAttention(d_model, num_heads=2, dropout=dropout, batch_first=True)
                self.norm_ca = nn.LayerNorm(d_model)
                self.ffn = nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                )
                self.norm_ffn = nn.LayerNorm(d_model)
                self.fusion_proj = nn.Sequential(
                    nn.LayerNorm(d_model * 2),
                    nn.Linear(d_model * 2, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            else:
                raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

            self.head = nn.Linear(d_model, n_classes)

    def forward(
        self,
        mod_inputs: dict[str, torch.Tensor],
        eeg_64x5: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.fusion_mode == "early":
            x_cat = torch.cat([mod_inputs[m] for m in self.modalities], dim=-1)
            z = self.early_net(x_cat)
            logits = self.head(z)
            if return_weights:
                bsz = logits.shape[0]
                w = torch.full((bsz, len(self.modalities)), 1.0 / len(self.modalities), device=logits.device)
                return logits, w
            return logits

        tokens = []
        eeg_idx = 0
        for idx, m in enumerate(self.modalities):
            if m in self.eeg_keys and self.use_eeg_spatial:
                assert eeg_64x5 is not None
                x_tab_m = mod_inputs[m] if self.use_eeg_tab else torch.zeros_like(mod_inputs[m])
                tokens.append(self.encoders[m](x_tab_m, eeg_64x5))
                eeg_idx = idx
            else:
                tokens.append(self.encoders[m](mod_inputs[m]))

        if self.fusion_mode == "mid_concat" or len(tokens) == 1:
            z = self.fusion_proj(torch.cat(tokens, dim=-1))
            logits = self.head(z)
            if return_weights:
                bsz = logits.shape[0]
                w = torch.full((bsz, len(tokens)), 1.0 / len(tokens), device=logits.device)
                return logits, w
            return logits

        if self.fusion_mode == "bbstt_cross_attn":
            seq = torch.stack(tokens, dim=1) + self.mod_emb
            q = seq[:, eeg_idx:eeg_idx + 1, :]
            kv_idx = [j for j in range(len(tokens)) if j != eeg_idx]
            kv = seq[:, kv_idx, :]
            ca_out, attn_w = self.cross_attn(q, kv, kv, need_weights=True)
            q_up = self.norm_ca(q + ca_out)
            q_up = self.norm_ffn(q_up + self.ffn(q_up)).squeeze(1)
            kv_pool = kv.mean(dim=1)
            z = self.fusion_proj(torch.cat([q_up, kv_pool], dim=-1))
            logits = self.head(z)
            if return_weights:
                return logits, attn_w.squeeze(1)
            return logits

        # Cross-modal attention across modality tokens: (B, M, d)
        seq = torch.stack(tokens, dim=1) + self.mod_emb
        ca_out, _ = self.cross_attn(seq, seq, seq, need_weights=False)
        seq = self.norm_ca(seq + ca_out)
        seq = self.norm_ffn(seq + self.ffn(seq))

        # Softmax modality-importance gates (B, M, 1)
        gate_logits = self.gate_score(seq)
        weights = F.softmax(gate_logits, dim=1)  # (B, M, 1)
        z = (seq * weights).sum(dim=1)
        z = self.fusion_proj(z)
        logits = self.head(z)
        if return_weights:
            return logits, weights.squeeze(-1)
        return logits
