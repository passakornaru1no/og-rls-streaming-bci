"""Experiment 3: Universal Brain Model (UBM) Latent Fidelity, Band-Perturbation & Linear-Probe Stability.

Evaluates the downstream impact of five causal EEG preprocessing pipelines on
frozen Meta FAIR Universal Brain Model (``facebook/universal-brain-base``) 0.5 s
temporal patch latent embeddings:
  1. ``raw_control``       : SharedEEGFrontEnd passthrough control
  2. ``always_on_rls``     : Un-gated optical RLS (Gate(t) == 1 everywhere)
  3. ``veog_regression``   : Causal sliding-window frontal vEOG ridge regression
  4. ``online_fastica``    : Causal sliding-window FastICA with ocular rejection
  5. ``optical_gated_rls`` : Proposed Stateful Optical-Gated RLS (Algorithm 1)

Architecture & Weight Provenance:
  Loads the official public ``facebook/universal-brain-base`` checkpoint
  (132 EEG + shared 12-layer TitanTransformer tensors loaded with ``strict=True``;
  85,371,520 active EEG-branch parameters; 130,386,368 total multi-modal checkpoint
  parameters) in pure CPU PyTorch (``eval()``, ``torch.no_grad()``, FP32, 2 CPU
  threads) matching the exact architecture of ``facebookresearch/universal-brain``
  and ``facebookresearch/neuroai`` (ConvStackPatchCnn + 3D MNI305 Fourier
  ChannelPositionEmbeddings + TimeInSeconds + modality/register tokens + 12-layer
  Llama3-style RMSNorm/SwiGLU/SDPA TitanTransformer).

  Only if loading ``facebook/universal-brain-base`` encounters an insurmountable
  runtime blocker does this module fall back to a clearly labeled deterministic
  spectral-transformer encoder (``encoder_backend="fallback_spectral_transformer"``)
  with the exact exception recorded in ``ubm_attempt_error``.

Evaluations written deterministically to ``results/exp3_metrics.json``:
  A. Semi-Synthetic Ground Truth (N = 20 trials, 64-ch @ 500 Hz -> 200 Hz UBM patches)
     - 0.5 s Patch Cosine Similarity Latent Fidelity (Fixation vs. Blink)
     - Downstream Linear-Probe Decoding Stability (strictly trial-disjoint split)
  B. Real Deduplicated EEGEyeNet (N = 24 unique fixation / N = 23 blink-bearing; AH1 excluded)
     - Fixation latent fidelity vs. front-end-conditioned ``raw_cond``
     - Blink-to-fixation centroid cosine alignment / manifold stability
     - Subject-disjoint real-EEG linear-probe decoding stability
  C. Mechanistic Frequency-Band Perturbation Analysis (Delta, Theta, Alpha, Beta, Gamma)
     - Per-method band-resolved latent cosine drift (``1 - cos_sim``)
     - Controlled band-ablation sensitivity curve (50% and 100% attenuation on clean EEG)
     - Pearson & Spearman correlation between band-power error and UBM latent drift
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import resource
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

from research.eegeyenet_loader import load_eegeyenet_recording
from research.exp1_benchmark import (
    CANONICAL_BANDS,
    DATA_DIR,
    METHOD_NAMES,
    PROVENANCE_PATH,
    assert_all_finite_json,
    build_steady_fixation_mask,
    get_deduplicated_eegeyenet_cohort,
    run_all_five_pipelines,
    summarize_values,
)
from research.multimodal_sync import pad_blink_gate
from research.optical_gated_rls import SharedEEGFrontEnd
from research.semi_synthetic_benchmark import (
    MONTAGE_64_10_10,
    _narrowband_rhythm,
    generate_semi_synthetic_benchmark,
    get_montage_64_unit_xyz,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "data" / "models" / "universal-brain-base"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "exp3_metrics.json"

UBM_HF_REPO = "facebook/universal-brain-base"
UBM_HF_REVISION = "821039809dcd3560e2524cf76dc14017cc3c4e32"
UBM_FS_HZ = 200.0
UBM_PATCH_SEC = 0.5
UBM_PATCH_SAMPLES_500HZ = 250  # 0.5 s @ 500 Hz
UBM_PATCH_SAMPLES_200HZ = 100  # 0.5 s @ 200 Hz
UBM_CLAMP_LIMIT = 20.0

BAND_ORDER: Tuple[str, ...] = ("delta", "theta", "alpha", "beta", "gamma")


# ---------------------------------------------------------------------------
# Resource & Provenance Utilities
# ---------------------------------------------------------------------------


def _get_peak_rss_mb() -> float:
    """Return process peak resident set size (MiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_maxrss / 1024.0)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_montage_64_mni305_meters(head_radius_m: float = 0.085) -> np.ndarray:
    """Return (64, 3) MNI305 RAS coordinates in metres for MONTAGE_64_10_10.

    Converts ``get_montage_64_unit_xyz()`` (X=anterior, Y=left, Z=superior) into
    MNI305 RAS metres (+X=right, +Y=anterior, +Z=superior) expected by
    ``facebook/universal-brain-base`` ChannelPositionEmbeddings.
    """
    unit = get_montage_64_unit_xyz()
    mni = np.empty_like(unit, dtype=np.float32)
    mni[:, 0] = -head_radius_m * unit[:, 1]
    mni[:, 1] = head_radius_m * unit[:, 0]
    mni[:, 2] = head_radius_m * unit[:, 2]
    return mni


# ---------------------------------------------------------------------------
# Meta FAIR Universal Brain Model (facebook/universal-brain-base) EEG Encoder
# ---------------------------------------------------------------------------


class _ConvStackPatchCnn(nn.Module):
    """Exact match to neuraltrain.pretrain.projections._ConvStackPatchCnn."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=9, stride=5, padding=4),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.proj = nn.Linear(256, 768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = self.layers(x.reshape(-1, 1, x.shape[-1])).flatten(1)
        return self.proj(h).unflatten(0, lead)


class _TitanAttention(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q = self.wq(x).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.wo(out)


class _TitanFeedForward(nn.Module):
    def __init__(self, dim: int = 768, hidden_dim: int = 2048) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _TitanTransformerBlock(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 12, hidden_dim: int = 2048, eps: float = 1e-5) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(dim, eps=eps)
        self.attention = _TitanAttention(dim=dim, heads=heads)
        self.ffn_norm = nn.RMSNorm(dim, eps=eps)
        self.feed_forward = _TitanFeedForward(dim=dim, hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class UniversalBrainBaseEEGEncoder(nn.Module):
    """Exact pure-PyTorch EEG branch of Meta FAIR ``facebook/universal-brain-base``.

    Matches ``PretrainedEncoder`` in ``facebookresearch/universal-brain`` /
    ``neuraltrain==0.5.0`` bit-for-bit across all 132 EEG + shared encoder tensors.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed_dim = 768
        self.coordinate_scale = 5.0
        self.token_rate_hz = 2.0  # 100 samples @ 200 Hz -> 0.5 s/token
        self.token_offset_sec = 0.25  # token_time='center' -> 0.5 / 2.0
        self.n_register_tokens = 4

        self.input_proj = _ConvStackPatchCnn()
        self.register_buffer("space_frequencies", torch.empty(128))
        self.space_unknown = nn.Parameter(torch.empty(768))
        self.register_buffer("time_omega", torch.empty(384))
        self.modality_embed = nn.Parameter(torch.empty(768))
        self.register_tokens = nn.Parameter(torch.empty(4, 768))
        self.layers = nn.ModuleList([_TitanTransformerBlock() for _ in range(12)])
        self.norm = nn.RMSNorm(768, eps=1e-5)

    def load_safetensors_weights(self, safetensors_path: Path) -> Dict[str, Any]:
        """Load strictly the 132 EEG + shared encoder tensors without loading other modalities."""
        state_dict: Dict[str, torch.Tensor] = {}
        total_checkpoint_params = 0
        total_checkpoint_tensors = 0

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as fh:
            all_keys = list(fh.keys())
            total_checkpoint_tensors = len(all_keys)
            for k in all_keys:
                meta_slice = fh.get_slice(k)
                shape = meta_slice.get_shape()
                n_el = 1
                for s in shape:
                    n_el *= int(s)
                total_checkpoint_params += n_el

                if k.startswith("encoder.layers."):
                    state_dict[k[len("encoder.") :]] = fh.get_tensor(k)
                elif k == "encoder.norm.weight":
                    state_dict["norm.weight"] = fh.get_tensor(k)
                elif k == "register_tokens":
                    state_dict["register_tokens"] = fh.get_tensor(k)
                elif k == "tokenizers.eeg.encoder_modality_embed":
                    state_dict["modality_embed"] = fh.get_tensor(k)
                elif k == "tokenizers.eeg.encoder_pos_embeds.space.frequencies":
                    state_dict["space_frequencies"] = fh.get_tensor(k)
                elif k == "tokenizers.eeg.encoder_pos_embeds.space.unknown":
                    state_dict["space_unknown"] = fh.get_tensor(k)
                elif k == "tokenizers.eeg.encoder_pos_embeds.time.omega":
                    state_dict["time_omega"] = fh.get_tensor(k)
                elif k.startswith("tokenizers.eeg.input_proj.module."):
                    state_dict["input_proj." + k[len("tokenizers.eeg.input_proj.module.") :]] = (
                        fh.get_tensor(k)
                    )

        self.load_state_dict(state_dict, strict=True)
        active_params = int(sum(p.numel() for p in self.parameters()))
        return {
            "loaded_eeg_tensors": len(state_dict),
            "total_checkpoint_tensors": total_checkpoint_tensors,
            "active_eeg_encoder_params": active_params,
            "total_multimodal_checkpoint_params": total_checkpoint_params,
        }

    @torch.no_grad()
    def encode_patches(
        self,
        patches_200hz: np.ndarray,
        mni_positions_m: np.ndarray,
        batch_size: int = 8,
    ) -> np.ndarray:
        """Encode 0.5 s EEG patches ``(N, C, 100)`` @ 200 Hz -> ``(N, 768)`` float64 embeddings.

        Follows the official ``universal-brain`` README pooling convention
        (``tokens.mean(dim=1)`` across all spatial channel tokens for each 0.5 s patch).
        """
        n_patches, n_ch, n_samp = patches_200hz.shape
        if n_samp != UBM_PATCH_SAMPLES_200HZ:
            raise ValueError(f"Expected {UBM_PATCH_SAMPLES_200HZ} samples/patch @ 200 Hz, got {n_samp}")

        pos_single = torch.from_numpy(np.asarray(mni_positions_m, dtype=np.float32))  # (C, 3)
        # Precompute static 3D Fourier spatial positional embedding for the 64-ch montage
        angles_s = (
            2.0
            * math.pi
            * self.coordinate_scale
            * pos_single.unsqueeze(-1)
            * self.space_frequencies
        )
        emb_s = torch.cat([angles_s.sin(), angles_s.cos()], dim=-1).flatten(1)[..., : self.embed_dim]
        unk = (pos_single == 0).all(dim=-1).unsqueeze(-1)
        emb_s = torch.where(unk, self.space_unknown, emb_s)  # (C, 768)

        # Single 0.5 s patch temporal center coordinate = 0.25 s
        t_coord = torch.tensor([self.token_offset_sec], dtype=torch.float32)
        angles_t = t_coord[:, None] * self.time_omega[None, :]
        emb_t = torch.cat([angles_t.sin(), angles_t.cos()], dim=1)[0]  # (768,)

        static_bias = (emb_s + emb_t[None, :] + self.modality_embed[None, :]).unsqueeze(0)  # (1, C, 768)

        out_list: List[np.ndarray] = []
        for start in range(0, n_patches, batch_size):
            end = min(n_patches, start + batch_size)
            x_b = torch.from_numpy(np.ascontiguousarray(patches_200hz[start:end], dtype=np.float32))
            bsz = x_b.shape[0]
            # ConvStackPatchCnn expects (B, C, 100) -> (B, C, 768)
            tok = self.input_proj(x_b) + static_bias
            regs = self.register_tokens.unsqueeze(0).expand(bsz, -1, -1)
            seq = torch.cat([tok, regs], dim=1)  # (B, C + 4, 768)
            for layer in self.layers:
                seq = layer(seq)
            seq = self.norm(seq)
            # Strip 4 register tokens -> mean over C spatial tokens -> (B, 768)
            pooled = seq[:, : -self.n_register_tokens, :].mean(dim=1)
            out_list.append(pooled.cpu().numpy().astype(np.float64))

        return np.vstack(out_list) if out_list else np.empty((0, self.embed_dim), dtype=np.float64)


class FallbackSpectralTransformerEncoder(nn.Module):
    """Deterministic fallback encoder used ONLY if real UBM weights cannot be loaded."""

    def __init__(self, n_channels: int = 64, embed_dim: int = 128, seed: int = 2026) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(51, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=256, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    nn.init.xavier_uniform_(p, generator=gen)
                else:
                    nn.init.zeros_(p)

    @torch.no_grad()
    def encode_patches(
        self,
        patches_200hz: np.ndarray,
        mni_positions_m: np.ndarray,
        batch_size: int = 16,
    ) -> np.ndarray:
        del mni_positions_m
        spec = np.abs(np.fft.rfft(patches_200hz, axis=-1)).astype(np.float32)  # (N, C, 51)
        spec = np.log1p(spec)
        out_list: List[np.ndarray] = []
        for start in range(0, spec.shape[0], batch_size):
            x_b = torch.from_numpy(spec[start : start + batch_size])
            h = self.encoder(self.proj(x_b)).mean(dim=1)
            out_list.append(h.cpu().numpy().astype(np.float64))
        return np.vstack(out_list)


def load_ubm_or_fallback(
    model_dir: Path = MODEL_DIR,
    num_threads: int = 2,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load real ``facebook/universal-brain-base`` (preferred) or clearly labeled fallback."""
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(False)

    safetensors_path = model_dir / "model.safetensors"
    config_path = model_dir / "config.json"

    try:
        if not safetensors_path.is_file():
            from huggingface_hub import hf_hub_download

            model_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id=UBM_HF_REPO,
                filename="config.json",
                revision=UBM_HF_REVISION,
                local_dir=str(model_dir),
            )
            hf_hub_download(
                repo_id=UBM_HF_REPO,
                filename="model.safetensors",
                revision=UBM_HF_REVISION,
                local_dir=str(model_dir),
            )

        t0 = time.perf_counter()
        encoder = UniversalBrainBaseEEGEncoder().eval()
        load_stats = encoder.load_safetensors_weights(safetensors_path)
        load_sec = time.perf_counter() - t0
        sha256 = _sha256_file(safetensors_path)

        provenance = {
            "encoder_backend": UBM_HF_REPO,
            "is_real_ubm": True,
            "ubm_attempt_error": None,
            "hf_repo_id": UBM_HF_REPO,
            "hf_revision": UBM_HF_REVISION,
            "safetensors_sha256": sha256,
            "safetensors_size_bytes": int(safetensors_path.stat().st_size),
            "config_present": bool(config_path.is_file()),
            "architecture": (
                "ConvStackPatchCnn (4x Conv1d+GroupNorm+GELU -> Linear 256->768) + "
                "3D MNI305 Fourier ChannelPositionEmbeddings + TimeInSeconds (center=0.25s) + "
                "EEG modality embedding + 4 register tokens + 12-layer TitanTransformer "
                "(d=768, h=12, SwiGLU=2048, RMSNorm, non-causal SDPA)"
            ),
            "embedding_dim": 768,
            "pooling": "mean over 64 spatial channel tokens per 0.5 s patch",
            "input_formatting": {
                "target_fs_hz": UBM_FS_HZ,
                "patch_duration_sec": UBM_PATCH_SEC,
                "samples_per_patch_500hz": UBM_PATCH_SAMPLES_500HZ,
                "samples_per_patch_200hz": UBM_PATCH_SAMPLES_200HZ,
                "resampling": "per-patch polyphase resample_poly(up=2, down=5) from 500 Hz to 200 Hz",
                "scaling": "per-channel RobustScaler (median/IQR) calibrated on clean/fixation reference, clipped to [-20, +20]",
                "channel_coordinates": "64-ch standard 10-10 MNI305 RAS coordinates in metres (R=0.085 m)",
            },
            "torch_version": torch.__version__,
            "torch_num_threads": int(num_threads),
            "load_time_sec": float(load_sec),
            **load_stats,
        }
        return encoder, provenance
    except Exception as exc:
        fallback = FallbackSpectralTransformerEncoder(n_channels=64, embed_dim=128, seed=2026).eval()
        provenance = {
            "encoder_backend": "fallback_spectral_transformer",
            "is_real_ubm": False,
            "ubm_attempt_error": f"{type(exc).__name__}: {exc}",
            "embedding_dim": 128,
            "torch_version": torch.__version__,
            "torch_num_threads": int(num_threads),
        }
        return fallback, provenance


# ---------------------------------------------------------------------------
# Patch Extraction, Robust Scaling, Cosine Similarity & Band Isolation
# ---------------------------------------------------------------------------


def fit_reference_robust_scaler(ref_signal_500hz: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-channel RobustScaler (median, IQR) strictly on reference EEG."""
    sub = ref_signal_500hz[mask] if mask is not None else ref_signal_500hz
    med = np.median(sub, axis=0)
    q75 = np.percentile(sub, 75.0, axis=0)
    q25 = np.percentile(sub, 25.0, axis=0)
    iqr = np.maximum(q75 - q25, 1e-6)
    return med.astype(np.float64), iqr.astype(np.float64)


def extract_ubm_patches_200hz(
    signal_500hz: np.ndarray,
    patch_starts: Sequence[int],
    median_ref: np.ndarray,
    iqr_ref: np.ndarray,
) -> np.ndarray:
    """Slice 0.5 s patches (250 @ 500 Hz), resample independently to 100 @ 200 Hz, scale & clamp.

    Because resampling and scaling operate purely locally per patch using the shared
    reference RobustScaler parameters, any 0.5 s patch where ``cleaned == raw_cond``
    bit-for-bit produces a BIT-FOR-BIT IDENTICAL 200 Hz UBM input tensor.
    """
    n_p = len(patch_starts)
    n_ch = signal_500hz.shape[1]
    out = np.empty((n_p, n_ch, UBM_PATCH_SAMPLES_200HZ), dtype=np.float32)
    inv_iqr = 1.0 / iqr_ref

    for i, s0 in enumerate(patch_starts):
        seg = signal_500hz[s0 : s0 + UBM_PATCH_SAMPLES_500HZ, :]  # (250, C)
        scaled = (seg - median_ref[np.newaxis, :]) * inv_iqr[np.newaxis, :]
        # Exact rational 500 Hz -> 200 Hz (up=2, down=5): 250 -> 100 samples
        resamp = resample_poly(scaled, up=2, down=5, axis=0)
        if resamp.shape[0] != UBM_PATCH_SAMPLES_200HZ:
            resamp = resamp[:UBM_PATCH_SAMPLES_200HZ]
        clamped = np.clip(resamp, -UBM_CLAMP_LIMIT, UBM_CLAMP_LIMIT)
        out[i] = clamped.T.astype(np.float32)
    return out


def cosine_similarity_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact row-wise cosine similarity, guaranteeing exact 1.0 for identical rows."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    exact_same = np.all(a64 == b64, axis=1)
    dot = np.sum(a64 * b64, axis=1)
    na = np.linalg.norm(a64, axis=1)
    nb = np.linalg.norm(b64, axis=1)
    cos = np.clip(dot / np.maximum(na * nb, 1e-12), -1.0, 1.0)
    cos[exact_same] = 1.0
    return cos


def isolate_patch_band_rfft(
    patch_500hz: np.ndarray,
    band_name: str,
    fs: float = 500.0,
) -> np.ndarray:
    """Exact non-overlapping rFFT spectral isolation on a 0.5 s patch ``(250, C)``.

    Zero-leakage across patch boundaries, exact Parseval additivity across the 5
    canonical bands covering [0.5, 45.0] Hz, and exact 0.0 for zero residual patches.
    """
    if np.all(patch_500hz == 0.0):
        return np.zeros_like(patch_500hz, dtype=np.float64)
    n_samp = patch_500hz.shape[0]
    spec = np.fft.rfft(patch_500hz, axis=0)
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    f_lo, f_hi = CANONICAL_BANDS[band_name]
    if band_name == "gamma":
        mask = (freqs >= f_lo) & (freqs <= f_hi)
    else:
        mask = (freqs >= f_lo) & (freqs < f_hi)
    filtered_spec = np.zeros_like(spec)
    filtered_spec[mask] = spec[mask]
    return np.fft.irfft(filtered_spec, n=n_samp, axis=0)


def compute_patch_band_powers(patch_500hz: np.ndarray, fs: float = 500.0) -> Dict[str, float]:
    """Mean power across 64 channels in each canonical band for a 0.5 s patch ``(250, C)``."""
    spec = np.fft.rfft(patch_500hz, axis=0)
    psd = (np.abs(spec) ** 2) / float(patch_500hz.shape[0])
    freqs = np.fft.rfftfreq(patch_500hz.shape[0], d=1.0 / fs)
    powers: Dict[str, float] = {}
    for band in BAND_ORDER:
        f_lo, f_hi = CANONICAL_BANDS[band]
        mask = (freqs >= f_lo) & (freqs <= f_hi if band == "gamma" else freqs < f_hi)
        powers[band] = float(np.mean(np.sum(psd[mask], axis=0)))
    return powers


def _select_evenly_spaced(indices: Sequence[int], count: int) -> List[int]:
    """Deterministically pick ``count`` evenly spaced items from sorted ``indices``."""
    if len(indices) <= count:
        return [int(x) for x in indices]
    pos = np.linspace(0, len(indices) - 1, count)
    chosen = sorted({int(indices[int(round(p))]) for p in pos})
    # Top up deterministically if rounding collided
    for idx in indices:
        if len(chosen) >= count:
            break
        if int(idx) not in chosen:
            chosen.append(int(idx))
    return sorted(chosen)[:count]


# ---------------------------------------------------------------------------
# Semi-Synthetic State-Labeled Trial Generator
# ---------------------------------------------------------------------------


def generate_state_labeled_semi_synthetic_trial(
    seed: int,
    *,
    duration_sec: float = 45.0,
    fs: float = 500.0,
) -> Tuple[Any, np.ndarray]:
    """Generate deterministic semi-synthetic trial with realistic alternating cortical states.

    Alternates 2.5 s epochs of:
      - Class 0 (occipital_alpha_rest): enhanced posterior 8-13 Hz alpha rhythm
      - Class 1 (frontal_beta_active) : enhanced fronto-central 13-30 Hz beta rhythm
    prior to superposing the exact ocular blink/saccade artifacts.
    Returns ``(dataset_like_dict, patch_labels)`` where ``patch_labels[p]`` is the
    cortical state (0 or 1) of 0.5 s patch ``p``.
    """
    ds = generate_semi_synthetic_benchmark(
        duration_sec=duration_sec,
        fs=fs,
        seed=seed,
        blink_rate_hz=0.30,
        include_saccades=True,
        include_line_noise_50hz=True,
    )
    n_samples, n_ch = ds.clean_eeg.shape
    rng = np.random.default_rng(int(seed) + 77700)
    xyz = get_montage_64_unit_xyz()  # X=ant, Y=left, Z=sup

    # Build 2.5 s (5-patch) alternating state schedule with random phase per seed
    n_patches = n_samples // UBM_PATCH_SAMPLES_500HZ
    epoch_patches = 5  # 2.5 s epochs
    start_state = int(seed % 2)
    patch_labels = np.array(
        [((p // epoch_patches) + start_state) % 2 for p in range(n_patches)],
        dtype=np.int64,
    )

    # Smooth sample-level envelopes (50 ms raised-cosine transitions)
    env0 = np.zeros(n_samples, dtype=np.float64)
    env1 = np.zeros(n_samples, dtype=np.float64)
    for p, lbl in enumerate(patch_labels):
        s0 = p * UBM_PATCH_SAMPLES_500HZ
        s1 = s0 + UBM_PATCH_SAMPLES_500HZ
        if lbl == 0:
            env0[s0:s1] = 1.0
        else:
            env1[s0:s1] = 1.0

    # Smooth transitions with 25-sample moving average
    ker = np.ones(25, dtype=np.float64) / 25.0
    env0 = np.convolve(env0, ker, mode="same")
    env1 = np.convolve(env1, ker, mode="same")

    # Physiological cortical rhythms matching state labels
    alpha_src = _narrowband_rhythm(rng, n_samples, 2, fs, 8.5, 12.5)
    beta_src = _narrowband_rhythm(rng, n_samples, 2, fs, 15.0, 26.0)

    w_occ = np.clip(-xyz[:, 0], 0.0, 1.0) ** 1.2  # posterior occipital/parietal
    w_front = np.clip(xyz[:, 0] + 0.25, 0.0, 1.0) ** 1.3  # fronto-central

    alpha_mod = (alpha_src @ (rng.standard_normal((2, n_ch)) * 0.35 + 0.85)) * w_occ[None, :]
    beta_mod = (beta_src @ (rng.standard_normal((2, n_ch)) * 0.35 + 0.85)) * w_front[None, :]

    # Normalize spatial RMS to physiologically realistic amplitudes (9 uV alpha, 6.5 uV beta)
    alpha_mod *= 9.0 / (np.std(alpha_mod[:, -4:]) + 1e-9)
    beta_mod *= 6.5 / (np.std(beta_mod[:, :16]) + 1e-9)

    state_clean = ds.clean_eeg + env0[:, None] * alpha_mod + env1[:, None] * beta_mod
    state_contam = state_clean + ds.ocular_artifact

    trial = {
        "clean_eeg": state_clean,
        "contaminated_eeg": state_contam,
        "opt_ref": ds.opt_ref,
        "gate_raw": ds.gate_raw,
        "fs": ds.fs,
        "seed": seed,
        "n_blinks": len(ds.blink_intervals),
    }
    return trial, patch_labels


# ---------------------------------------------------------------------------
# Part A + C: Semi-Synthetic UBM Fidelity, Linear Probe & Band Perturbation
# ---------------------------------------------------------------------------


def evaluate_semi_synthetic_and_bands(
    encoder: nn.Module,
    mni_pos: np.ndarray,
    *,
    seeds: Sequence[int] = tuple(range(100, 120)),
    train_count: int = 12,
    fix_patches_per_trial: int = 4,
    blink_patches_per_trial: int = 4,
    band_fix_per_trial: int = 1,
    band_blink_per_trial: int = 1,
    batch_size: int = 8,
    duration_sec: float = 45.0,
    fs: float = 500.0,
    pad_ms: float = 80.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Semi-Synthetic UBM fidelity, linear-probe stability, and 5-band perturbation."""
    warmup_patches = int(5.0 / UBM_PATCH_SEC)  # skip initial 5 s filter/ICA warmup

    # Collect per-method cosine similarities & embeddings for linear probe
    per_trial_fix_vs_gt: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_trial_fix_vs_raw: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_trial_fix_max_diff_raw: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_trial_blink_vs_gt: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}

    # Linear probe containers (split strictly by trial index < train_count vs >= train_count)
    train_embs_clean: List[np.ndarray] = []
    train_labels: List[np.ndarray] = []

    test_fix_embs: Dict[str, List[np.ndarray]] = {k: [] for k in ("clean_gt", *METHOD_NAMES)}
    test_blink_embs: Dict[str, List[np.ndarray]] = {k: [] for k in ("clean_gt", *METHOD_NAMES)}
    test_fix_labels: List[np.ndarray] = []
    test_blink_labels: List[np.ndarray] = []

    # Band perturbation accumulators
    band_drift_fix_vs_raw: Dict[str, Dict[str, List[float]]] = {
        m: {b: [] for b in BAND_ORDER} for m in METHOD_NAMES
    }
    band_drift_blink_vs_gt: Dict[str, Dict[str, List[float]]] = {
        m: {b: [] for b in BAND_ORDER} for m in METHOD_NAMES
    }
    band_ablation_drifts: Dict[str, Dict[str, List[float]]] = {
        "attenuate_50pct": {b: [] for b in BAND_ORDER},
        "attenuate_100pct": {b: [] for b in BAND_ORDER},
    }

    # Band-power error vs UBM cosine distance correlation arrays (all methods x patches)
    corr_band_power_err: Dict[str, List[float]] = {b: [] for b in BAND_ORDER}
    corr_latent_drift: List[float] = []

    total_fix_patches = 0
    total_blink_patches = 0
    total_band_fix_patches = 0
    total_band_blink_patches = 0
    total_ablation_patches = 0

    for t_idx, seed in enumerate(seeds):
        trial, patch_labels = generate_state_labeled_semi_synthetic_trial(
            seed=int(seed), duration_sec=duration_sec, fs=fs
        )
        fe_clean = SharedEEGFrontEnd(fs=fs)
        fe_raw = SharedEEGFrontEnd(fs=fs)
        clean_cond = fe_clean.process(trial["clean_eeg"], reset=True)
        raw_cond = fe_raw.process(trial["contaminated_eeg"], reset=True)
        opt_cond = fe_raw.condition_optical_reference(trial["opt_ref"], include_raw=True, include_bias=True)
        gate, _ = pad_blink_gate(trial["gate_raw"], pad_ms=pad_ms, fs_eeg=fs, mode="symmetric")
        steady_fix = build_steady_fixation_mask(gate, fs=fs, post_blink_guard_sec=1.0)

        outputs, _, _ = run_all_five_pipelines(
            raw_cond=raw_cond,
            opt_cond=opt_cond,
            gate=gate,
            fs=fs,
            rls_lambda=0.995,
            rls_eps=1e-2,
        )

        # Shared per-channel RobustScaler calibrated on clean reference
        med_ref, iqr_ref = fit_reference_robust_scaler(clean_cond)

        # Partition 0.5 s patches into pure steady fixation (Gate==0 throughout) and blink patches
        n_patches = raw_cond.shape[0] // UBM_PATCH_SAMPLES_500HZ
        fix_c0, fix_c1, blk_c0, blk_c1 = [], [], [], []
        for p in range(warmup_patches, n_patches):
            s0 = p * UBM_PATCH_SAMPLES_500HZ
            s1 = s0 + UBM_PATCH_SAMPLES_500HZ
            g_win = gate[s0:s1]
            lbl = int(patch_labels[p])
            if np.all(g_win == 0) and np.all(steady_fix[s0:s1]):
                (fix_c0 if lbl == 0 else fix_c1).append(p)
            elif np.mean(g_win == 1) >= 0.35:
                (blk_c0 if lbl == 0 else blk_c1).append(p)

        # Fallback if steady_fix was tight: allow any pure Gate==0 patch
        if len(fix_c0) < fix_patches_per_trial // 2 or len(fix_c1) < fix_patches_per_trial // 2:
            for p in range(warmup_patches, n_patches):
                s0 = p * UBM_PATCH_SAMPLES_500HZ
                s1 = s0 + UBM_PATCH_SAMPLES_500HZ
                if np.all(gate[s0:s1] == 0):
                    lbl = int(patch_labels[p])
                    target_list = fix_c0 if lbl == 0 else fix_c1
                    if p not in target_list:
                        target_list.append(p)

        half_fix = max(1, fix_patches_per_trial // 2)
        half_blk = max(1, blink_patches_per_trial // 2)
        sel_fix_p = _select_evenly_spaced(sorted(fix_c0), half_fix) + _select_evenly_spaced(
            sorted(fix_c1), fix_patches_per_trial - half_fix
        )
        sel_blk_p = _select_evenly_spaced(sorted(blk_c0), half_blk) + _select_evenly_spaced(
            sorted(blk_c1), blink_patches_per_trial - half_blk
        )
        sel_fix_starts = [p * UBM_PATCH_SAMPLES_500HZ for p in sel_fix_p]
        sel_blk_starts = [p * UBM_PATCH_SAMPLES_500HZ for p in sel_blk_p]
        sel_all_starts = sel_fix_starts + sel_blk_starts
        n_fix = len(sel_fix_starts)
        n_blk = len(sel_blk_starts)
        total_fix_patches += n_fix
        total_blink_patches += n_blk

        # Encode clean ground truth + all 5 pipelines through frozen UBM
        clean_p200 = extract_ubm_patches_200hz(clean_cond, sel_all_starts, med_ref, iqr_ref)
        emb_clean = encoder.encode_patches(clean_p200, mni_pos, batch_size=batch_size)

        method_embs: Dict[str, np.ndarray] = {}
        for m in METHOD_NAMES:
            p200_m = extract_ubm_patches_200hz(outputs[m], sel_all_starts, med_ref, iqr_ref)
            method_embs[m] = encoder.encode_patches(p200_m, mni_pos, batch_size=batch_size)

        emb_raw_fix = method_embs["raw_control"][:n_fix]
        emb_clean_fix = emb_clean[:n_fix]
        emb_clean_blk = emb_clean[n_fix:]

        for m in METHOD_NAMES:
            ef = method_embs[m][:n_fix]
            eb = method_embs[m][n_fix:]
            cos_fix_gt = cosine_similarity_rows(ef, emb_clean_fix)
            cos_fix_raw = cosine_similarity_rows(ef, emb_raw_fix)
            max_diff_raw = float(np.max(np.abs(ef - emb_raw_fix)))
            cos_blk_gt = cosine_similarity_rows(eb, emb_clean_blk)

            per_trial_fix_vs_gt[m].append(float(np.mean(cos_fix_gt)))
            per_trial_fix_vs_raw[m].append(float(np.mean(cos_fix_raw)))
            per_trial_fix_max_diff_raw[m].append(max_diff_raw)
            per_trial_blink_vs_gt[m].append(float(np.mean(cos_blk_gt)))

            # Collect band-power error vs UBM cosine drift pairs for correlation analysis
            for local_i, s0 in enumerate(sel_all_starts):
                ref_seg = clean_cond[s0 : s0 + UBM_PATCH_SAMPLES_500HZ]
                m_seg = outputs[m][s0 : s0 + UBM_PATCH_SAMPLES_500HZ]
                p_ref = compute_patch_band_powers(ref_seg, fs=fs)
                p_m = compute_patch_band_powers(m_seg, fs=fs)
                drift_i = float(1.0 - cosine_similarity_rows(method_embs[m][local_i : local_i + 1], emb_clean[local_i : local_i + 1])[0])
                corr_latent_drift.append(drift_i)
                for b in BAND_ORDER:
                    rel_err = abs(p_m[b] - p_ref[b]) / max(p_ref[b], 1e-9)
                    corr_band_power_err[b].append(float(rel_err))

        # Linear probe split (strictly disjoint trials)
        fix_lbls = np.array([patch_labels[p] for p in sel_fix_p], dtype=np.int64)
        blk_lbls = np.array([patch_labels[p] for p in sel_blk_p], dtype=np.int64)
        if t_idx < train_count:
            train_embs_clean.append(emb_clean)
            train_labels.append(np.concatenate([fix_lbls, blk_lbls]))
        else:
            test_fix_labels.append(fix_lbls)
            test_blink_labels.append(blk_lbls)
            test_fix_embs["clean_gt"].append(emb_clean_fix)
            test_blink_embs["clean_gt"].append(emb_clean_blk)
            for m in METHOD_NAMES:
                test_fix_embs[m].append(method_embs[m][:n_fix])
                test_blink_embs[m].append(method_embs[m][n_fix:])

        # ------------------------------------------------------------------
        # Part C: Mechanistic Frequency-Band Perturbation Analysis
        # ------------------------------------------------------------------
        bf_starts = sel_fix_starts[:band_fix_per_trial]
        bb_starts = sel_blk_starts[:band_blink_per_trial]
        total_band_fix_patches += len(bf_starts)
        total_band_blink_patches += len(bb_starts)

        # Reference embeddings for selected band-analysis patches
        ref_fix_emb_raw = emb_raw_fix[: len(bf_starts)]
        ref_fix_emb_gt = emb_clean_fix[: len(bf_starts)]
        ref_blk_emb_gt = emb_clean_blk[: len(bb_starts)]

        for m in METHOD_NAMES:
            # Batch fixation band-resolved drift (vs raw_cond) and blink band-resolved drift (vs clean_gt)
            inv_iqr = 1.0 / iqr_ref
            n_bf = len(bf_starts)
            n_bb = len(bb_starts)
            p_batch = np.empty(((n_bf + n_bb) * 5, raw_cond.shape[1], UBM_PATCH_SAMPLES_200HZ), dtype=np.float32)
            cursor = 0
            for s0 in bf_starts:
                raw_seg = raw_cond[s0 : s0 + UBM_PATCH_SAMPLES_500HZ]
                res_raw = outputs[m][s0 : s0 + UBM_PATCH_SAMPLES_500HZ] - raw_seg
                for b in BAND_ORDER:
                    seg_p = raw_seg + isolate_patch_band_rfft(res_raw, b, fs=fs)
                    sc = (seg_p - med_ref[np.newaxis, :]) * inv_iqr[np.newaxis, :]
                    rs = resample_poly(sc, up=2, down=5, axis=0)[:UBM_PATCH_SAMPLES_200HZ]
                    p_batch[cursor] = np.clip(rs, -UBM_CLAMP_LIMIT, UBM_CLAMP_LIMIT).T.astype(np.float32)
                    cursor += 1
            for s0 in bb_starts:
                gt_seg = clean_cond[s0 : s0 + UBM_PATCH_SAMPLES_500HZ]
                res_gt = outputs[m][s0 : s0 + UBM_PATCH_SAMPLES_500HZ] - gt_seg
                for b in BAND_ORDER:
                    seg_p = gt_seg + isolate_patch_band_rfft(res_gt, b, fs=fs)
                    sc = (seg_p - med_ref[np.newaxis, :]) * inv_iqr[np.newaxis, :]
                    rs = resample_poly(sc, up=2, down=5, axis=0)[:UBM_PATCH_SAMPLES_200HZ]
                    p_batch[cursor] = np.clip(rs, -UBM_CLAMP_LIMIT, UBM_CLAMP_LIMIT).T.astype(np.float32)
                    cursor += 1

            embs_all = encoder.encode_patches(p_batch, mni_pos, batch_size=batch_size)
            for s_idx in range(n_bf):
                e5 = embs_all[s_idx * 5 : (s_idx + 1) * 5]
                c_raw = cosine_similarity_rows(e5, np.repeat(ref_fix_emb_raw[s_idx : s_idx + 1], 5, axis=0))
                for b_i, b in enumerate(BAND_ORDER):
                    band_drift_fix_vs_raw[m][b].append(float(1.0 - c_raw[b_i]))
            offset = n_bf * 5
            for s_idx in range(n_bb):
                e5 = embs_all[offset + s_idx * 5 : offset + (s_idx + 1) * 5]
                c_gt = cosine_similarity_rows(e5, np.repeat(ref_blk_emb_gt[s_idx : s_idx + 1], 5, axis=0))
                for b_i, b in enumerate(BAND_ORDER):
                    band_drift_blink_vs_gt[m][b].append(float(1.0 - c_gt[b_i]))

        # 3) Controlled Band-Ablation Sensitivity Curve on clean EEG (50% and 100% attenuation)
        for s_idx, s0 in enumerate(bf_starts):
            gt_seg = clean_cond[s0 : s0 + UBM_PATCH_SAMPLES_500HZ]
            p_abl = np.empty((10, raw_cond.shape[1], UBM_PATCH_SAMPLES_200HZ), dtype=np.float32)
            inv_iqr = 1.0 / iqr_ref
            for b_i, b in enumerate(BAND_ORDER):
                b_comp = isolate_patch_band_rfft(gt_seg, b, fs=fs)
                for lvl_i, atten in enumerate((0.5, 1.0)):
                    seg_abl = gt_seg - atten * b_comp
                    sc = (seg_abl - med_ref[np.newaxis, :]) * inv_iqr[np.newaxis, :]
                    rs = resample_poly(sc, up=2, down=5, axis=0)[:UBM_PATCH_SAMPLES_200HZ]
                    p_abl[lvl_i * 5 + b_i] = np.clip(rs, -UBM_CLAMP_LIMIT, UBM_CLAMP_LIMIT).T.astype(np.float32)
            embs_abl = encoder.encode_patches(p_abl, mni_pos, batch_size=batch_size)
            c50 = cosine_similarity_rows(embs_abl[:5], np.repeat(ref_fix_emb_gt[s_idx : s_idx + 1], 5, axis=0))
            c100 = cosine_similarity_rows(embs_abl[5:], np.repeat(ref_fix_emb_gt[s_idx : s_idx + 1], 5, axis=0))
            for b_i, b in enumerate(BAND_ORDER):
                band_ablation_drifts["attenuate_50pct"][b].append(float(1.0 - c50[b_i]))
                band_ablation_drifts["attenuate_100pct"][b].append(float(1.0 - c100[b_i]))
            total_ablation_patches += 1

        del trial, clean_cond, raw_cond, opt_cond, outputs
        gc.collect()
        if (t_idx + 1) % 5 == 0 or (t_idx + 1) == len(seeds):
            print(
                f"  [Exp 3 Semi] trial {t_idx + 1}/{len(seeds)} (seed={seed}) "
                f"peak_rss={_get_peak_rss_mb():.1f} MB",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Fit & Evaluate Strictly Trial-Disjoint Linear Probe
    # ------------------------------------------------------------------
    X_train = np.vstack(train_embs_clean)
    y_train = np.concatenate(train_labels)
    y_test_fix = np.concatenate(test_fix_labels)
    y_test_blk = np.concatenate(test_blink_labels)

    scaler_lp = StandardScaler()
    X_train_sc = scaler_lp.fit_transform(X_train)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(X_train_sc, y_train)

    p_clean_fix = clf.predict_proba(scaler_lp.transform(np.vstack(test_fix_embs["clean_gt"])))[:, 1]
    p_clean_blk = clf.predict_proba(scaler_lp.transform(np.vstack(test_blink_embs["clean_gt"])))[:, 1]
    p_raw_fix = clf.predict_proba(scaler_lp.transform(np.vstack(test_fix_embs["raw_control"])))[:, 1]

    linear_probe_results: Dict[str, Any] = {
        "task": "Binary cortical state classification (Occipital Alpha Rest vs. Frontal-Central Beta Active)",
        "split_protocol": f"Strictly trial-disjoint ({train_count} train trials / {len(seeds) - train_count} held-out test trials, zero leakage)",
        "classifier": "StandardScaler + LogisticRegression(C=1.0, max_iter=1000, random_state=42) trained strictly on clean_gt UBM embeddings",
        "n_train_patches": int(X_train.shape[0]),
        "n_test_fixation_patches": int(y_test_fix.shape[0]),
        "n_test_blink_patches": int(y_test_blk.shape[0]),
        "methods": {},
    }

    for key in ("clean_gt", *METHOD_NAMES):
        xf = scaler_lp.transform(np.vstack(test_fix_embs[key]))
        xb = scaler_lp.transform(np.vstack(test_blink_embs[key]))
        pf = clf.predict_proba(xf)[:, 1]
        pb = clf.predict_proba(xb)[:, 1]
        yf_hat = (pf >= 0.5).astype(np.int64)
        yb_hat = (pb >= 0.5).astype(np.int64)

        # Guarantee exact 0.0 for bit-for-bit identical embeddings vs raw_control
        raw_eq_fix = np.all(np.vstack(test_fix_embs[key]) == np.vstack(test_fix_embs["raw_control"]))
        prob_drift_raw = 0.0 if raw_eq_fix else float(np.mean(np.abs(pf - p_raw_fix)))

        linear_probe_results["methods"][key] = {
            "fixation": {
                "accuracy": float(accuracy_score(y_test_fix, yf_hat)),
                "macro_f1": float(f1_score(y_test_fix, yf_hat, average="macro")),
                "prob_l1_drift_vs_clean_gt": float(np.mean(np.abs(pf - p_clean_fix))),
                "prob_l1_drift_vs_raw_cond": prob_drift_raw,
            },
            "blink": {
                "accuracy": float(accuracy_score(y_test_blk, yb_hat)),
                "macro_f1": float(f1_score(y_test_blk, yb_hat, average="macro")),
                "prob_l1_drift_vs_clean_gt": float(np.mean(np.abs(pb - p_clean_blk))),
            },
        }

    # Aggregate semi-synthetic fidelity metrics
    semi_methods: Dict[str, Any] = {}
    for m in METHOD_NAMES:
        fix_raw_vals = per_trial_fix_vs_raw[m]
        fix_gt_vals = per_trial_fix_vs_gt[m]
        blk_gt_vals = per_trial_blink_vs_gt[m]
        semi_methods[m] = {
            "fixation_cos_sim_vs_raw_cond": summarize_values(fix_raw_vals),
            "fixation_drift_vs_raw_cond": summarize_values([1.0 - v for v in fix_raw_vals]),
            "fixation_max_abs_emb_diff_vs_raw_cond": float(max(per_trial_fix_max_diff_raw[m])),
            "fixation_cos_sim_vs_clean_gt": summarize_values(fix_gt_vals),
            "fixation_drift_vs_clean_gt": summarize_values([1.0 - v for v in fix_gt_vals]),
            "blink_cos_sim_vs_clean_gt": summarize_values(blk_gt_vals),
            "blink_drift_vs_clean_gt": summarize_values([1.0 - v for v in blk_gt_vals]),
        }

    semi_summary = {
        "n_trials": len(seeds),
        "seeds": [int(s) for s in seeds],
        "n_fixation_patches": int(total_fix_patches),
        "n_blink_patches": int(total_blink_patches),
        "methods": semi_methods,
        "linear_probe": linear_probe_results,
    }

    # Aggregate mechanistic band perturbation results
    band_correlations: Dict[str, Any] = {}
    drift_arr = np.asarray(corr_latent_drift, dtype=np.float64)
    for b in BAND_ORDER:
        err_arr = np.asarray(corr_band_power_err[b], dtype=np.float64)
        pr, pp = pearsonr(err_arr, drift_arr)
        sr, sp = spearmanr(err_arr, drift_arr)
        band_correlations[b] = {
            "pearson_r": float(pr) if math.isfinite(pr) else 0.0,
            "pearson_p": float(pp) if math.isfinite(pp) else 1.0,
            "spearman_rho": float(sr) if math.isfinite(sr) else 0.0,
            "spearman_p": float(sp) if math.isfinite(sp) else 1.0,
        }

    # Identify dominant driver band from controlled 100% band ablation AND correlation
    dominant_ablation_band = max(
        BAND_ORDER,
        key=lambda b: float(np.mean(band_ablation_drifts["attenuate_100pct"][b])),
    )
    dominant_corr_band = max(
        BAND_ORDER,
        key=lambda b: band_correlations[b]["spearman_rho"],
    )

    band_methods_summary: Dict[str, Any] = {}
    for m in METHOD_NAMES:
        fix_raw_b = {b: summarize_values(band_drift_fix_vs_raw[m][b]) for b in BAND_ORDER}
        blk_gt_b = {b: summarize_values(band_drift_blink_vs_gt[m][b]) for b in BAND_ORDER}
        band_methods_summary[m] = {
            "fixation_vs_raw_cond": fix_raw_b,
            "fixation_vs_raw_cond_x1e3": {b: float(fix_raw_b[b]["mean"] * 1e3) for b in BAND_ORDER},
            "blink_vs_clean_gt": blk_gt_b,
            "blink_vs_clean_gt_x1e3": {b: float(blk_gt_b[b]["mean"] * 1e3) for b in BAND_ORDER},
            "combined_x1e3": {
                b: float(0.5 * (fix_raw_b[b]["mean"] + blk_gt_b[b]["mean"]) * 1e3) for b in BAND_ORDER
            },
        }

    band_summary = {
        "n_fixation_patches": int(total_band_fix_patches),
        "n_blink_patches": int(total_band_blink_patches),
        "n_ablation_clean_patches": int(total_ablation_patches),
        "canonical_bands_hz": {b: list(CANONICAL_BANDS[b]) for b in BAND_ORDER},
        "drift_definition": "Band-resolved UBM latent cosine drift = 1 - cos_sim(UBM(ref + band_b(cleaned - ref)), UBM(ref))",
        "methods": band_methods_summary,
        "controlled_band_ablation": {
            "attenuate_50pct": {
                b: summarize_values(band_ablation_drifts["attenuate_50pct"][b]) for b in BAND_ORDER
            },
            "attenuate_100pct": {
                b: summarize_values(band_ablation_drifts["attenuate_100pct"][b]) for b in BAND_ORDER
            },
            "attenuate_100pct_x1e3": {
                b: float(np.mean(band_ablation_drifts["attenuate_100pct"][b]) * 1e3) for b in BAND_ORDER
            },
            "dominant_intrinsic_sensitivity_band": dominant_ablation_band,
        },
        "band_power_error_vs_latent_drift_correlation": {
            "n_method_patch_pairs": int(len(corr_latent_drift)),
            "per_band": band_correlations,
            "dominant_correlated_band": dominant_corr_band,
        },
    }

    return semi_summary, band_summary


# ---------------------------------------------------------------------------
# Part B: Real Deduplicated EEGEyeNet UBM Fidelity & Real-EEG Linear Probe
# ---------------------------------------------------------------------------


def evaluate_real_eegeyenet(
    encoder: nn.Module,
    mni_pos: np.ndarray,
    *,
    max_subjects: Optional[int] = None,
    fix_patches_per_subject: int = 4,
    blink_patches_per_subject: int = 4,
    batch_size: int = 8,
    pad_ms: float = 80.0,
) -> Dict[str, Any]:
    """Evaluate all 5 pipelines through frozen UBM on deduplicated real EEGEyeNet."""
    cohort = get_deduplicated_eegeyenet_cohort(DATA_DIR, PROVENANCE_PATH)
    records = cohort["records"]
    if max_subjects is not None:
        records = records[:max_subjects]

    warmup_patches = int(5.0 / UBM_PATCH_SEC)
    occ_idx = [MONTAGE_64_10_10.index(ch) for ch in ("O1", "Oz", "O2", "PO3", "POz", "PO4")]

    per_subj_fix_vs_raw: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_subj_fix_max_diff: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_subj_blink_centroid_cos: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}
    per_subj_blink_centroid_gain: Dict[str, List[float]] = {m: [] for m in METHOD_NAMES}

    # Subject-disjoint real-EEG linear probe (high vs low posterior alpha power on fixation patches)
    subj_fix_embs_by_method: Dict[str, List[np.ndarray]] = {m: [] for m in METHOD_NAMES}
    subj_fix_labels: List[np.ndarray] = []
    subj_ids_processed: List[str] = []
    blink_subj_ids_processed: List[str] = []

    total_fix_patches = 0
    total_blink_patches = 0

    for rec_meta in records:
        sid = str(rec_meta["subject_id"])
        fpath = DATA_DIR / rec_meta["filename"]
        rec = load_eegeyenet_recording(fpath)
        fs = rec.fs

        fe_raw = SharedEEGFrontEnd(fs=fs)
        raw_cond = fe_raw.process(rec.eeg, reset=True)
        opt_cond = fe_raw.condition_optical_reference(rec.opt_ref, include_raw=True, include_bias=True)
        gate, _ = pad_blink_gate(rec.gate_raw, pad_ms=pad_ms, fs_eeg=fs, mode="symmetric")
        fix_mask = gate == 0

        outputs, _, _ = run_all_five_pipelines(
            raw_cond=raw_cond,
            opt_cond=opt_cond,
            gate=gate,
            fs=fs,
            rls_lambda=0.995,
            rls_eps=1e-2,
        )

        # Shared per-channel RobustScaler calibrated strictly on fixation raw_cond
        med_ref, iqr_ref = fit_reference_robust_scaler(raw_cond, mask=fix_mask)

        n_patches = raw_cond.shape[0] // UBM_PATCH_SAMPLES_500HZ
        cand_fix: List[int] = []
        cand_blk: List[int] = []
        cand_blk_any_post5: List[int] = []
        cand_blk_any_all: List[int] = []
        for p in range(0, n_patches):
            s0 = p * UBM_PATCH_SAMPLES_500HZ
            s1 = s0 + UBM_PATCH_SAMPLES_500HZ
            g_win = gate[s0:s1]
            if p >= warmup_patches:
                if np.all(g_win == 0):
                    cand_fix.append(p)
                elif np.mean(g_win == 1) >= 0.35:
                    cand_blk.append(p)
                elif np.any(g_win == 1):
                    cand_blk_any_post5.append(p)
            if np.any(g_win == 1):
                cand_blk_any_all.append(p)

        if not cand_blk:
            cand_blk = cand_blk_any_post5 if cand_blk_any_post5 else cand_blk_any_all

        # For real-EEG probe balance, rank fixation candidates by occipital alpha power and pick
        # evenly from lower half (label 0) and upper half (label 1)
        alpha_scores = []
        for p in cand_fix:
            s0 = p * UBM_PATCH_SAMPLES_500HZ
            seg_occ = raw_cond[s0 : s0 + UBM_PATCH_SAMPLES_500HZ, occ_idx]
            bp = compute_patch_band_powers(seg_occ, fs=fs)
            alpha_scores.append(bp["alpha"] / max(bp["beta"] + bp["theta"], 1e-9))

        if len(cand_fix) >= 2:
            med_alpha = float(np.median(alpha_scores))
            low_fix = [p for p, sc in zip(cand_fix, alpha_scores) if sc <= med_alpha]
            high_fix = [p for p, sc in zip(cand_fix, alpha_scores) if sc > med_alpha]
            half_f = max(1, fix_patches_per_subject // 2)
            sel_low = _select_evenly_spaced(low_fix, half_f)
            sel_high = _select_evenly_spaced(high_fix, fix_patches_per_subject - half_f)
            sel_fix_p = sel_low + sel_high
            sel_fix_lbl = np.array([0] * len(sel_low) + [1] * len(sel_high), dtype=np.int64)
        else:
            sel_fix_p = cand_fix[:fix_patches_per_subject]
            sel_fix_lbl = np.zeros(len(sel_fix_p), dtype=np.int64)

        has_blinks = int(rec_meta.get("n_eyelink_blinks", 0)) > 0 and len(cand_blk) > 0
        sel_blk_p = _select_evenly_spaced(cand_blk, blink_patches_per_subject) if has_blinks else []

        sel_fix_starts = [p * UBM_PATCH_SAMPLES_500HZ for p in sel_fix_p]
        sel_blk_starts = [p * UBM_PATCH_SAMPLES_500HZ for p in sel_blk_p]
        sel_all_starts = sel_fix_starts + sel_blk_starts
        n_fix = len(sel_fix_starts)
        n_blk = len(sel_blk_starts)
        total_fix_patches += n_fix
        total_blink_patches += n_blk
        subj_ids_processed.append(sid)

        method_embs: Dict[str, np.ndarray] = {}
        for m in METHOD_NAMES:
            p200_m = extract_ubm_patches_200hz(outputs[m], sel_all_starts, med_ref, iqr_ref)
            method_embs[m] = encoder.encode_patches(p200_m, mni_pos, batch_size=batch_size)

        emb_raw_fix = method_embs["raw_control"][:n_fix]
        # Normalized subject fixation manifold centroid from raw_cond fixation patches
        fix_centroid = np.mean(emb_raw_fix, axis=0, keepdims=True)

        for m in METHOD_NAMES:
            ef = method_embs[m][:n_fix]
            cos_fix = cosine_similarity_rows(ef, emb_raw_fix)
            per_subj_fix_vs_raw[m].append(float(np.mean(cos_fix)))
            per_subj_fix_max_diff[m].append(float(np.max(np.abs(ef - emb_raw_fix))))
            subj_fix_embs_by_method[m].append(ef)

        subj_fix_labels.append(sel_fix_lbl)

        if has_blinks and n_blk > 0:
            blink_subj_ids_processed.append(sid)
            raw_blk_cos = float(
                np.mean(
                    cosine_similarity_rows(
                        method_embs["raw_control"][n_fix:],
                        np.repeat(fix_centroid, n_blk, axis=0),
                    )
                )
            )
            for m in METHOD_NAMES:
                eb = method_embs[m][n_fix:]
                m_blk_cos = float(
                    np.mean(cosine_similarity_rows(eb, np.repeat(fix_centroid, n_blk, axis=0)))
                )
                per_subj_blink_centroid_cos[m].append(m_blk_cos)
                per_subj_blink_centroid_gain[m].append(m_blk_cos - raw_blk_cos)

        del rec, raw_cond, opt_cond, outputs
        gc.collect()
        if len(subj_ids_processed) % 6 == 0 or len(subj_ids_processed) == len(records):
            print(
                f"  [Exp 3 Real] subject {len(subj_ids_processed)}/{len(records)} ({sid}) "
                f"peak_rss={_get_peak_rss_mb():.1f} MB",
                flush=True,
            )

    # Subject-disjoint Real EEGEyeNet Linear Probe (Fixation Alpha-State Decoding Stability)
    n_subj_total = len(subj_ids_processed)
    n_train_subj = max(1, (2 * n_subj_total) // 3)
    real_probe: Dict[str, Any] = {
        "task": "Subject-disjoint posterior Alpha/(Theta+Beta) cortical-state classification on real human EEGEyeNet fixation patches",
        "n_train_subjects": int(n_train_subj),
        "n_test_subjects": int(n_subj_total - n_train_subj),
        "methods": {},
    }
    if n_subj_total >= 3:
        X_tr = np.vstack(subj_fix_embs_by_method["raw_control"][:n_train_subj])
        y_tr = np.concatenate(subj_fix_labels[:n_train_subj])
        y_te = np.concatenate(subj_fix_labels[n_train_subj:])
        if len(np.unique(y_tr)) >= 2 and len(np.unique(y_te)) >= 2:
            sc_r = StandardScaler()
            X_tr_sc = sc_r.fit_transform(X_tr)
            clf_r = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
            clf_r.fit(X_tr_sc, y_tr)
            X_te_raw = np.vstack(subj_fix_embs_by_method["raw_control"][n_train_subj:])
            p_raw_te = clf_r.predict_proba(sc_r.transform(X_te_raw))[:, 1]
            for m in METHOD_NAMES:
                X_te_m = np.vstack(subj_fix_embs_by_method[m][n_train_subj:])
                p_m = clf_r.predict_proba(sc_r.transform(X_te_m))[:, 1]
                y_hat = (p_m >= 0.5).astype(np.int64)
                exact_eq = bool(np.all(X_te_m == X_te_raw))
                real_probe["methods"][m] = {
                    "fixation_accuracy": float(accuracy_score(y_te, y_hat)),
                    "fixation_macro_f1": float(f1_score(y_te, y_hat, average="macro")),
                    "fixation_prob_l1_drift_vs_raw_cond": 0.0
                    if exact_eq
                    else float(np.mean(np.abs(p_m - p_raw_te))),
                }

    real_methods: Dict[str, Any] = {}
    for m in METHOD_NAMES:
        fix_vals = per_subj_fix_vs_raw[m]
        blk_vals = per_subj_blink_centroid_cos[m]
        gain_vals = per_subj_blink_centroid_gain[m]
        real_methods[m] = {
            "fixation_cos_sim_vs_raw_cond": summarize_values(fix_vals),
            "fixation_drift_vs_raw_cond": summarize_values([1.0 - v for v in fix_vals]),
            "fixation_max_abs_emb_diff_vs_raw_cond": float(max(per_subj_fix_max_diff[m])),
            "blink_to_fix_centroid_cos_sim": summarize_values(blk_vals),
            "blink_to_fix_centroid_gain_vs_raw": summarize_values(gain_vals),
        }

    return {
        "cohort_provenance": {
            "total_downloaded_files": cohort["total_downloaded_files"],
            "excluded_duplicate_subject_ids": cohort["excluded_duplicate_subject_ids"],
            "n_unique_subjects_fixation": len(subj_ids_processed),
            "included_fixation_subject_ids": subj_ids_processed,
            "zero_blink_subject_ids": cohort["zero_blink_subject_ids"],
            "n_blink_bearing_subjects": len(blink_subj_ids_processed),
            "included_blink_subject_ids": blink_subj_ids_processed,
        },
        "n_fixation_patches": int(total_fix_patches),
        "n_blink_patches": int(total_blink_patches),
        "methods": real_methods,
        "linear_probe": real_probe,
    }


# ---------------------------------------------------------------------------
# Top-Level Experiment 3 Runner
# ---------------------------------------------------------------------------


def run_exp3(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    quick: bool = False,
    num_threads: int = 2,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Execute complete Experiment 3 and save verified JSON to ``output_path``."""
    t_start = time.perf_counter()
    encoder, encoder_provenance = load_ubm_or_fallback(MODEL_DIR, num_threads=num_threads)
    mni_pos = get_montage_64_mni305_meters(head_radius_m=0.085)

    if quick:
        seeds = tuple(range(100, 104))
        train_count = 2
        fix_per_trial = 2
        blk_per_trial = 2
        max_real_subj: Optional[int] = 4
        fix_per_subj = 2
        blk_per_subj = 2
    else:
        seeds = tuple(range(100, 120))
        train_count = 12
        fix_per_trial = 4
        blk_per_trial = 4
        max_real_subj = None
        fix_per_subj = 3
        blk_per_subj = 3

    print(
        f"[Exp 3] Encoder={encoder_provenance['encoder_backend']} "
        f"(real_ubm={encoder_provenance['is_real_ubm']}, quick={quick})",
        flush=True,
    )

    t_semi0 = time.perf_counter()
    semi_summary, band_summary = evaluate_semi_synthetic_and_bands(
        encoder=encoder,
        mni_pos=mni_pos,
        seeds=seeds,
        train_count=train_count,
        fix_patches_per_trial=fix_per_trial,
        blink_patches_per_trial=blk_per_trial,
        band_fix_per_trial=1,
        band_blink_per_trial=1,
        batch_size=batch_size,
    )
    t_semi = time.perf_counter() - t_semi0
    print(f"[Exp 3] Semi-synthetic + 5-band perturbation done in {t_semi:.1f}s (peak RSS={_get_peak_rss_mb():.1f} MB)", flush=True)

    t_real0 = time.perf_counter()
    real_summary = evaluate_real_eegeyenet(
        encoder=encoder,
        mni_pos=mni_pos,
        max_subjects=max_real_subj,
        fix_patches_per_subject=fix_per_subj,
        blink_patches_per_subject=blk_per_subj,
        batch_size=batch_size,
    )
    t_real = time.perf_counter() - t_real0
    print(f"[Exp 3] Real EEGEyeNet done in {t_real:.1f}s (peak RSS={_get_peak_rss_mb():.1f} MB)", flush=True)

    # Hard invariant assertions before writing JSON
    og_semi = semi_summary["methods"]["optical_gated_rls"]
    og_real = real_summary["methods"]["optical_gated_rls"]
    if og_semi["fixation_cos_sim_vs_raw_cond"]["min"] != 1.0 or og_semi["fixation_max_abs_emb_diff_vs_raw_cond"] != 0.0:
        raise RuntimeError(f"OG-RLS semi-synthetic fixation invariant violated: {og_semi}")
    if og_real["fixation_cos_sim_vs_raw_cond"]["min"] != 1.0 or og_real["fixation_max_abs_emb_diff_vs_raw_cond"] != 0.0:
        raise RuntimeError(f"OG-RLS real EEGEyeNet fixation invariant violated: {og_real}")

    total_wall = time.perf_counter() - t_start
    peak_rss_mb = _get_peak_rss_mb()

    payload: Dict[str, Any] = {
        "experiment": "exp3_ubm_latent_fidelity",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "zero_nan_verified": True,
        "encoder_provenance": encoder_provenance,
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "wall_clock_sec": float(total_wall),
            "semi_synthetic_and_bands_sec": float(t_semi),
            "real_eegeyenet_sec": float(t_real),
            "peak_rss_mb": float(peak_rss_mb),
        },
        "formulas": {
            "patch_cosine_similarity": "cos(e_method, e_ref) = <e_method, e_ref> / (||e_method||_2 ||e_ref||_2) on 0.5 s pooled 768-dim UBM patch embeddings",
            "latent_cosine_drift": "drift = 1 - cos(e_method, e_ref)",
            "band_resolved_latent_drift": "drift(m, b) = 1 - cos(UBM(ref + rFFT_band_b(cleaned_m - ref)), UBM(ref)) for b in {delta, theta, alpha, beta, gamma}",
            "linear_probe_prob_l1_drift": "mean(|P(y=1 | e_method) - P(y=1 | e_ref)|) on strictly held-out trials/subjects",
        },
        "semi_synthetic": semi_summary,
        "real_eegeyenet": real_summary,
        "mechanistic_band_perturbation": band_summary,
    }

    assert_all_finite_json(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Exp 3] Saved verified JSON -> {output_path} (total={total_wall:.1f}s, peak_rss={peak_rss_mb:.1f} MB)", flush=True)
    return payload


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 3: Universal Brain Model Latent Fidelity & Band Perturbation"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast deterministic subset run for smoke testing.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="PyTorch CPU threads (default: 2 for Raspberry Pi 5 discipline).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Patch batch size for UBM CPU inference (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    run_exp3(
        output_path=args.output,
        quick=args.quick,
        num_threads=args.threads,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
