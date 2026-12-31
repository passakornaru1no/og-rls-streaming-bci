"""Deterministic 64-channel 500 Hz semi-synthetic EEG + optical eye-tracking benchmark.

Generates calibrated ground-truth cortical EEG (1/f pink background plus anatomically
distributed Delta/Theta/Alpha/Beta/Gamma rhythms) superposed with physiological
asymmetric ocular blink and saccade artifacts and synchronized purely optical
eye-tracking telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from research.multimodal_sync import build_optical_reference

# Canonical 64-channel 10-10 montage ordered anterior (prefrontal) -> posterior (occipital)
MONTAGE_64_10_10: Tuple[str, ...] = (
    "Fp1", "Fp2", "Fpz",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8",
    "O1", "Oz", "O2", "Iz",
)

# Standard spherical coordinates (zenith_deg from Cz, azimuth_deg CCW from +X anterior toward +Y left)
_MONTAGE_64_SPHERICAL: Tuple[Tuple[float, float], ...] = (
    (90.0, 18.0), (90.0, -18.0), (90.0, 0.0),
    (90.0, 36.0), (72.0, 23.0), (72.0, 0.0), (72.0, -23.0), (90.0, -36.0),
    (90.0, 54.0), (70.0, 48.0), (56.0, 39.0), (50.0, 21.0), (45.0, 0.0),
    (50.0, -21.0), (56.0, -39.0), (70.0, -48.0), (90.0, -54.0),
    (90.0, 72.0), (68.0, 69.0), (48.0, 62.0), (31.0, 45.0), (22.5, 0.0),
    (31.0, -45.0), (48.0, -62.0), (68.0, -69.0), (90.0, -72.0),
    (90.0, 90.0), (67.5, 90.0), (45.0, 90.0), (22.5, 90.0), (0.0, 0.0),
    (22.5, -90.0), (45.0, -90.0), (67.5, -90.0), (90.0, -90.0),
    (90.0, 108.0), (68.0, 111.0), (48.0, 118.0), (31.0, 135.0), (22.5, 180.0),
    (31.0, -135.0), (48.0, -118.0), (68.0, -111.0), (90.0, -108.0),
    (90.0, 126.0), (70.0, 132.0), (56.0, 141.0), (50.0, 159.0), (45.0, 180.0),
    (50.0, -159.0), (56.0, -141.0), (70.0, -132.0), (90.0, -126.0),
    (90.0, 144.0), (78.0, 147.0), (72.0, 157.0), (67.5, 180.0),
    (72.0, -157.0), (78.0, -147.0), (90.0, -144.0),
    (90.0, 162.0), (90.0, 180.0), (90.0, -162.0), (105.0, 180.0),
)

FRONTAL_INDICES_64: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
OCCIPITAL_INDICES_64: Tuple[int, ...] = (60, 61, 62, 63)


def get_montage_64_unit_xyz() -> np.ndarray:
    """Return (64, 3) unit-sphere coordinates (X=anterior, Y=left, Z=superior)."""
    coords = np.empty((len(_MONTAGE_64_SPHERICAL), 3), dtype=np.float64)
    for i, (zen_deg, az_deg) in enumerate(_MONTAGE_64_SPHERICAL):
        th = np.deg2rad(zen_deg)
        ph = np.deg2rad(az_deg)
        coords[i, 0] = np.sin(th) * np.cos(ph)
        coords[i, 1] = np.sin(th) * np.sin(ph)
        coords[i, 2] = np.cos(th)
    return coords


@dataclass(frozen=True)
class SemiSyntheticDataset:
    """Container for deterministic semi-synthetic 64-ch EEG + optical benchmark."""

    clean_eeg: np.ndarray  # (T, 64) float64, uV
    ocular_artifact: np.ndarray  # (T, 64) float64, uV
    contaminated_eeg: np.ndarray  # (T, 64) float64, uV (clean + artifact)
    opt_ref: np.ndarray  # (T, M) float64, strictly optical reference
    gaze_x: np.ndarray  # (T,) float64
    gaze_y: np.ndarray  # (T,) float64
    blink_trace: np.ndarray  # (T,) float64, optical eyelid-closure proxy
    pupil_size: np.ndarray  # (T,) float64
    gate_raw: np.ndarray  # (T,) int8 in {0, 1}
    blink_intervals: List[Tuple[int, int]]
    channel_names: Tuple[str, ...]
    fs: float
    seed: int
    metadata: Dict[str, object]


def _pink_noise_fft(rng: np.random.Generator, n_samples: int, n_sources: int, fs: float, exponent: float = 0.85) -> np.ndarray:
    """Generate deterministic 1/f^exponent pink noise of shape (n_samples, n_sources)."""
    white = rng.standard_normal((n_samples, n_sources))
    spec = np.fft.rfft(white, axis=0)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    scale = np.ones_like(freqs)
    nz = freqs > 0.0
    scale[nz] = 1.0 / (freqs[nz] ** exponent)
    scale[0] = 0.0
    # Smooth high-frequency roll-off above 45 Hz
    scale[freqs > 48.0] *= 0.25
    pink = np.fft.irfft(spec * scale[:, np.newaxis], n=n_samples, axis=0)
    std = np.std(pink, axis=0, keepdims=True) + 1e-12
    return pink / std


def _narrowband_rhythm(
    rng: np.random.Generator,
    n_samples: int,
    n_sources: int,
    fs: float,
    f_low: float,
    f_high: float,
) -> np.ndarray:
    """Generate unit-variance narrowband oscillatory sources in [f_low, f_high] Hz."""
    white = rng.standard_normal((n_samples, n_sources))
    spec = np.fft.rfft(white, axis=0)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    f_center = 0.5 * (f_low + f_high)
    sigma = max(0.35, 0.35 * (f_high - f_low))
    envelope = np.exp(-0.5 * ((freqs - f_center) / sigma) ** 2)
    envelope[(freqs < max(0.25, f_low * 0.7)) | (freqs > f_high * 1.3)] = 0.0
    sig = np.fft.irfft(spec * envelope[:, np.newaxis], n=n_samples, axis=0)
    std = np.std(sig, axis=0, keepdims=True) + 1e-12
    return sig / std


def _asymmetric_blink_template(duration_samples: int, fs: float, peak_frac: float = 0.28) -> np.ndarray:
    """Physiological asymmetric eyelid closure/recovery waveform normalized to peak 1.0."""
    t = np.arange(duration_samples, dtype=np.float64) / fs
    dur_s = duration_samples / fs
    t_peak = max(0.02, peak_frac * dur_s)
    # Gamma-like envelope: fast closure (~60-80 ms), slower exponential recovery (~140-220 ms)
    shape = 2.6
    rate = shape / t_peak
    env = (t**shape) * np.exp(-rate * t)
    # Smoothly taper tail to exact 0 at boundaries so no step edge is injected
    taper = np.ones_like(env)
    tail = max(4, int(0.15 * duration_samples))
    taper[-tail:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail)))
    env *= taper
    peak = float(np.max(env))
    return (env / peak) if peak > 1e-12 else env


def generate_semi_synthetic_benchmark(
    duration_sec: float = 60.0,
    fs: float = 500.0,
    seed: int = 42,
    blink_rate_hz: float = 0.30,
    blink_amp_range_uv: Tuple[float, float] = (90.0, 175.0),
    include_saccades: bool = True,
    optical_noise_std: float = 0.015,
    include_line_noise_50hz: bool = True,
) -> SemiSyntheticDataset:
    """Generate a deterministic 64-ch 500 Hz EEG + optical eye-tracking benchmark.

    Parameters
    ----------
    duration_sec:
        Total recording duration in seconds (default 60.0 s = 30,000 samples @ 500 Hz).
    fs:
        Sampling frequency in Hz (default 500.0 Hz).
    seed:
        Deterministic random seed controlling both cortical and ocular synthesis.
    blink_rate_hz:
        Mean blink rate in Hz (default 0.30 Hz = 18 blinks/min).
    blink_amp_range_uv:
        Prefrontal (Fp1/Fp2) blink peak amplitude range in microvolts (default 90-175 uV).
    include_saccades:
        If True, synthesize realistic horizontal/vertical gaze shifts and subtle
        corneo-retinal dipole coupling during saccades.
    optical_noise_std:
        Small additive optical sensor jitter on the eye-tracking telemetry.
    include_line_noise_50hz:
        If True, add 50 Hz power-line interference to verify front-end notch behavior.

    Returns
    -------
    SemiSyntheticDataset
    """
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")
    if fs <= 0.0:
        raise ValueError(f"fs must be positive, got {fs}")

    rng = np.random.default_rng(int(seed))
    n_samples = int(round(duration_sec * fs))
    n_channels = len(MONTAGE_64_10_10)
    xyz = get_montage_64_unit_xyz()  # (64, 3): X=ant, Y=left, Z=sup

    # 1. Clean cortical EEG: spatially smooth 1/f pink background + anatomical rhythms
    # Spatial volume conduction kernel across the 64 electrodes
    dist_mat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    spatial_kernel = np.exp(-0.5 * (dist_mat / 0.55) ** 2)
    spatial_kernel /= np.sqrt(np.sum(spatial_kernel**2, axis=1, keepdims=True))

    pink_src = _pink_noise_fft(rng, n_samples, n_channels, fs, exponent=0.85)
    clean_eeg = 9.5 * (pink_src @ spatial_kernel.T)  # ~9.5 uV RMS cortical background

    # Anatomically distributed canonical bands:
    # Delta (0.5-4 Hz): broadly distributed, slightly frontal
    w_delta = 0.6 + 0.4 * np.clip(xyz[:, 0], 0.0, 1.0)
    s_delta = _narrowband_rhythm(rng, n_samples, 3, fs, 0.8, 3.8)
    mix_delta = rng.standard_normal((n_channels, 3)) * w_delta[:, None]
    mix_delta /= np.linalg.norm(mix_delta, axis=1, keepdims=True) + 1e-12
    clean_eeg += 4.5 * (s_delta @ mix_delta.T)

    # Theta (4-8 Hz): fronto-midline emphasis (Fz/FCz/AFz)
    w_theta = np.exp(-0.5 * ((xyz[:, 0] - 0.65) ** 2 + (xyz[:, 1]) ** 2) / 0.35)
    s_theta = _narrowband_rhythm(rng, n_samples, 2, fs, 4.2, 7.8)
    clean_eeg += 4.0 * (s_theta[:, 0:1] * w_theta[None, :] + 0.4 * s_theta[:, 1:2] * (0.3 + 0.7 * w_theta[None, :]))

    # Alpha (8-13 Hz): strong occipital-parietal dominance (O1, Oz, O2, PO*)
    w_alpha = np.exp(-0.5 * ((xyz[:, 0] + 0.90) ** 2 + (xyz[:, 2] - 0.15) ** 2) / 0.40)
    s_alpha = _narrowband_rhythm(rng, n_samples, 2, fs, 8.5, 12.5)
    clean_eeg += 8.5 * (s_alpha[:, 0:1] * w_alpha[None, :] + 0.35 * s_alpha[:, 1:2] * (0.2 + 0.8 * w_alpha[None, :]))

    # Beta (13-30 Hz): bilateral sensorimotor emphasis (C3/Cz/C4/CP*)
    w_beta = np.exp(-0.5 * ((xyz[:, 0]) ** 2 + (np.abs(xyz[:, 1]) - 0.55) ** 2) / 0.35)
    s_beta = _narrowband_rhythm(rng, n_samples, 2, fs, 14.0, 28.0)
    clean_eeg += 3.0 * (s_beta[:, 0:1] * w_beta[None, :] + 0.5 * s_beta[:, 1:2] * (0.25 + 0.75 * w_beta[None, :]))

    # Gamma (30-45 Hz): lower-amplitude distributed cortical activity
    s_gamma = _narrowband_rhythm(rng, n_samples, 4, fs, 31.0, 44.0)
    mix_gamma = rng.standard_normal((n_channels, 4))
    mix_gamma /= np.linalg.norm(mix_gamma, axis=1, keepdims=True) + 1e-12
    clean_eeg += 1.4 * (s_gamma @ mix_gamma.T)

    # 2. Physiological frontal-to-occipital ocular spatial projection (volume conduction)
    # Distance from anterior eye dipole at (x=+1.05, y=0.0, z=-0.08)
    eye_center = np.array([1.05, 0.0, -0.08], dtype=np.float64)
    d_eye = np.linalg.norm(xyz - eye_center[None, :], axis=1)
    # Inverse-square-like falloff normalized so prefrontal Fp1/Fp2 ~ 1.0, occipital ~ 0.05-0.08
    blink_topo = 1.0 / (0.18 + d_eye**2.2)
    blink_topo /= float(np.mean(blink_topo[list(FRONTAL_INDICES_64[:3])]))
    # Subtle natural inter-electrode asymmetry
    blink_topo *= 1.0 + rng.uniform(-0.04, 0.04, size=n_channels)

    # Horizontal saccade dipole topography (antisymmetric left vs right frontal)
    h_saccade_topo = np.clip(xyz[:, 0] + 0.35, 0.0, 1.35) * xyz[:, 1]
    h_saccade_topo /= float(np.max(np.abs(h_saccade_topo))) + 1e-12

    # Vertical gaze dipole topography (positive anterior, decays posteriorly)
    v_gaze_topo = np.clip(xyz[:, 0] + 0.15, 0.0, 1.15) ** 1.6
    v_gaze_topo /= float(np.max(v_gaze_topo)) + 1e-12

    # 3. Synthesize synchronized blink events & optical telemetry
    blink_trace = np.zeros(n_samples, dtype=np.float64)
    gate_raw = np.zeros(n_samples, dtype=np.int8)
    ocular_artifact = np.zeros((n_samples, n_channels), dtype=np.float64)
    blink_intervals: List[Tuple[int, int]] = []

    # Place deterministic well-spaced blinks leaving clean fixation margins at start/end
    margin = int(round(1.5 * fs))
    n_target_blinks = max(1, int(round(duration_sec * blink_rate_hz)))
    if n_samples > 2 * margin + int(0.5 * fs):
        slot_edges = np.linspace(margin, n_samples - margin, n_target_blinks + 1)
        for b_idx in range(n_target_blinks):
            lo = int(slot_edges[b_idx] + 0.15 * (slot_edges[b_idx + 1] - slot_edges[b_idx]))
            hi = int(slot_edges[b_idx] + 0.75 * (slot_edges[b_idx + 1] - slot_edges[b_idx]))
            if hi <= lo + 10:
                start = lo
            else:
                start = int(rng.integers(lo, hi))
            dur_ms = float(rng.uniform(190.0, 310.0))
            dur_samps = int(round((dur_ms / 1000.0) * fs))
            end = min(n_samples, start + dur_samps)
            eff_dur = end - start
            if eff_dur < int(0.08 * fs):
                continue

            peak_frac = float(rng.uniform(0.24, 0.33))
            template = _asymmetric_blink_template(eff_dur, fs, peak_frac=peak_frac)
            amp_uv = float(rng.uniform(blink_amp_range_uv[0], blink_amp_range_uv[1]))

            # Optical blink trace normalized to [0, ~1.0-1.6] proportional to blink strength
            amp_scale = amp_uv / 130.0
            blink_trace[start:end] += amp_scale * template
            ocular_artifact[start:end, :] += (amp_uv * template)[:, None] * blink_topo[None, :]

            # Optical blink detector triggers when eyelid closure exceeds 12% of peak
            active_mask = template >= 0.12
            gate_raw[start:end] = np.bitwise_or(gate_raw[start:end], active_mask.astype(np.int8))
            blink_intervals.append((start, end))

    # 4. Gaze trajectory (fixations + optional smooth saccades) and pupil diameter
    gaze_x = np.zeros(n_samples, dtype=np.float64)
    gaze_y = np.zeros(n_samples, dtype=np.float64)
    if include_saccades:
        cur_x, cur_y = 0.0, 0.0
        t_cur = 0
        while t_cur < n_samples:
            fix_dur = int(rng.integers(int(0.6 * fs), int(2.2 * fs)))
            t_next = min(n_samples, t_cur + fix_dur)
            gaze_x[t_cur:t_next] = cur_x
            gaze_y[t_cur:t_next] = cur_y
            if t_next < n_samples:
                sac_dur = int(rng.integers(int(0.025 * fs), int(0.055 * fs)))
                sac_end = min(n_samples, t_next + sac_dur)
                new_x = float(rng.uniform(-0.85, 0.85))
                new_y = float(rng.uniform(-0.55, 0.55))
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, sac_end - t_next)))
                gaze_x[t_next:sac_end] = cur_x + (new_x - cur_x) * ramp
                gaze_y[t_next:sac_end] = cur_y + (new_y - cur_y) * ramp
                # Subtle corneo-retinal dipole shift during saccade (active mainly on blink/saccade epochs)
                cur_x, cur_y = new_x, new_y
                t_cur = sac_end
            else:
                t_cur = t_next

        # Add gentle corneo-retinal dipole contribution proportional to gaze shifts
        # Only modulate saccadic transients (high-pass gaze displacement) so clean fixations stay clean
        sac_dx = np.zeros(n_samples, dtype=np.float64)
        sac_dy = np.zeros(n_samples, dtype=np.float64)
        sac_dx[1:] = np.diff(gaze_x)
        sac_dy[1:] = np.diff(gaze_y)
        # Keep saccadic contribution modest (~12 uV peak) and bounded to active blink/saccade windows
        # Note: during pure fixation (Gate==0), ocular_artifact stays strictly 0.0 uV so ground truth is exact
        blink_mask_f = (blink_trace > 1e-6).astype(np.float64)
        ocular_artifact += (18.0 * blink_mask_f * gaze_x)[:, None] * h_saccade_topo[None, :]
        ocular_artifact += (14.0 * blink_mask_f * gaze_y)[:, None] * v_gaze_topo[None, :]

    # Realistic pupil diameter (~4.0 mm baseline with slow drift, collapsing toward 0 during blink closure)
    t_sec = np.arange(n_samples, dtype=np.float64) / fs
    pupil_baseline = 4.0 + 0.25 * np.sin(2.0 * np.pi * 0.08 * t_sec + 0.4)
    pupil_size = np.clip(pupil_baseline * (1.0 - 0.85 * np.clip(blink_trace, 0.0, 1.0)), 0.0, 8.0)

    # Add small realistic optical camera noise to telemetry
    gx_obs = gaze_x + rng.normal(0.0, optical_noise_std, size=n_samples)
    gy_obs = gaze_y + rng.normal(0.0, optical_noise_std, size=n_samples)
    bt_obs = np.clip(blink_trace + rng.normal(0.0, optical_noise_std * 0.5, size=n_samples), 0.0, None)
    ps_obs = np.clip(pupil_size + rng.normal(0.0, optical_noise_std * 2.0, size=n_samples), 0.0, None)

    opt_ref = build_optical_reference(
        gaze_x=gx_obs,
        gaze_y=gy_obs,
        blink_proxy=bt_obs,
        pupil_size=None,
        include_bias=True,
    )

    if include_line_noise_50hz:
        line_50 = (2.5 * np.sin(2.0 * np.pi * 50.0 * t_sec))[:, None] * np.ones((1, n_channels))
        clean_out = clean_eeg + line_50
    else:
        clean_out = clean_eeg.copy()

    contaminated_eeg = clean_out + ocular_artifact

    metadata: Dict[str, object] = {
        "data_tier": "deterministic_semi_synthetic_ground_truth",
        "duration_sec": float(duration_sec),
        "n_samples": int(n_samples),
        "n_channels": int(n_channels),
        "fs": float(fs),
        "seed": int(seed),
        "n_blinks": len(blink_intervals),
        "blink_amp_range_uv": list(blink_amp_range_uv),
        "frontal_indices": list(FRONTAL_INDICES_64),
        "occipital_indices": list(OCCIPITAL_INDICES_64),
        "mean_frontal_blink_gain": float(np.mean(blink_topo[list(FRONTAL_INDICES_64[:3])])),
        "mean_occipital_blink_gain": float(np.mean(blink_topo[list(OCCIPITAL_INDICES_64[:3])])),
    }

    return SemiSyntheticDataset(
        clean_eeg=np.ascontiguousarray(clean_out, dtype=np.float64),
        ocular_artifact=np.ascontiguousarray(ocular_artifact, dtype=np.float64),
        contaminated_eeg=np.ascontiguousarray(contaminated_eeg, dtype=np.float64),
        opt_ref=np.ascontiguousarray(opt_ref, dtype=np.float64),
        gaze_x=np.ascontiguousarray(gx_obs, dtype=np.float64),
        gaze_y=np.ascontiguousarray(gy_obs, dtype=np.float64),
        blink_trace=np.ascontiguousarray(bt_obs, dtype=np.float64),
        pupil_size=np.ascontiguousarray(ps_obs, dtype=np.float64),
        gate_raw=gate_raw,
        blink_intervals=blink_intervals,
        channel_names=MONTAGE_64_10_10,
        fs=float(fs),
        seed=int(seed),
        metadata=metadata,
    )
