"""Multimodal time-alignment and optical blink-gate conditioning for 500 Hz EEG.

Implements strictly causal Zero-Order Hold (ZOH) alignment between variable-rate
consumer/XR optical eye-tracking telemetry (30-500 Hz) and 500 Hz multichannel EEG,
configurable symmetric or causal blink-gate temporal padding, and NaN-safe optical
confidence/dropout guarding.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d

PaddingMode = Literal["symmetric", "causal", "ring_buffer"]


@dataclass(frozen=True)
class SyncedOpticalStream:
    """Container for 500 Hz EEG-aligned optical telemetry and blink gates."""

    opt_ref: np.ndarray  # (T, M) float64, guaranteed finite
    gate: np.ndarray  # (T,) int8 in {0, 1}, padded blink/dropout gate
    gate_raw: np.ndarray  # (T,) int8 in {0, 1}, unpadded raw + dropout gate
    dropout_mask: np.ndarray  # (T,) bool, True where optical dropout/low-conf occurred
    opt_timestamps: np.ndarray  # (K,) float64 source optical timestamps (seconds)
    eeg_timestamps: np.ndarray  # (T,) float64 target EEG timestamps (seconds)
    target_rate_hz: float
    pad_samples: int
    padding_mode: str
    delay_samples: int = 0


def build_optical_reference(
    gaze_x: np.ndarray,
    gaze_y: np.ndarray,
    blink_proxy: Optional[np.ndarray] = None,
    pupil_size: Optional[np.ndarray] = None,
    *,
    include_bias: bool = True,
    include_derivatives: bool = False,
) -> np.ndarray:
    """Build a strictly optical reference matrix r(t) of shape (T, M).

    Zero EEG channels ever enter this reference matrix. Non-finite values are
    sanitized via causal forward-hold (zero-initialized if missing at t=0).

    Parameters
    ----------
    gaze_x, gaze_y:
        1D arrays of horizontal and vertical optical gaze coordinates.
    blink_proxy:
        Optional 1D optical blink / eyelid-closure / openness proxy.
    pupil_size:
        Optional 1D optical pupil diameter/area signal.
    include_bias:
        If True, append a constant 1.0 column for DC offset tracking during Gate=1.
    include_derivatives:
        If True, append causal first-order differences of gaze_x and gaze_y.

    Returns
    -------
    np.ndarray
        Float64 array of shape (T, M) with strictly finite entries.
    """
    gx = _causal_hold_1d(np.asarray(gaze_x, dtype=np.float64))
    gy = _causal_hold_1d(np.asarray(gaze_y, dtype=np.float64))
    if gx.shape != gy.shape or gx.ndim != 1:
        raise ValueError(f"gaze_x and gaze_y must be matching 1D arrays, got {gx.shape} vs {gy.shape}")

    cols = [gx, gy]
    if blink_proxy is not None:
        bp = _causal_hold_1d(np.asarray(blink_proxy, dtype=np.float64))
        if bp.shape != gx.shape:
            raise ValueError(f"blink_proxy shape {bp.shape} does not match gaze shape {gx.shape}")
        cols.append(bp)
    if pupil_size is not None:
        ps = _causal_hold_1d(np.asarray(pupil_size, dtype=np.float64))
        if ps.shape != gx.shape:
            raise ValueError(f"pupil_size shape {ps.shape} does not match gaze shape {gx.shape}")
        cols.append(ps)
    if include_derivatives:
        dgx = np.empty_like(gx)
        dgy = np.empty_like(gy)
        dgx[0] = 0.0
        dgy[0] = 0.0
        if gx.size > 1:
            dgx[1:] = np.diff(gx)
            dgy[1:] = np.diff(gy)
        cols.extend([dgx, dgy])
    if include_bias:
        cols.append(np.ones_like(gx, dtype=np.float64))

    return np.column_stack(cols).astype(np.float64, copy=False)


def _causal_hold_1d(values: np.ndarray) -> np.ndarray:
    """Replace non-finite samples using strictly causal last-valid hold (0.0 before first finite)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if np.all(np.isfinite(arr)):
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    last_val = 0.0
    for i in range(arr.size):
        v = arr[i]
        if np.isfinite(v):
            last_val = float(v)
        out[i] = last_val
    return out


def pad_blink_gate(
    gate_raw: np.ndarray,
    pad_ms: float = 80.0,
    fs_eeg: float = 500.0,
    mode: PaddingMode = "symmetric",
) -> Tuple[np.ndarray, int]:
    """Expand binary raw optical blink/dropout gate by configurable temporal padding.

    Parameters
    ----------
    gate_raw:
        1D binary array (length T) of raw ocular event flags in {0, 1}.
    pad_ms:
        Half-width padding duration in milliseconds (default 80.0 ms = 40 samples @ 500 Hz).
    fs_eeg:
        EEG sampling rate in Hz (default 500.0 Hz).
    mode:
        - "symmetric": offline Eq. (2) Gate(t) = max_{|d| <= pad_samples} g_raw(t + d).
        - "causal": strictly causal post-event hold Gate(t) = max_{0 <= d <= pad_samples} g_raw(t - d).
        - "ring_buffer": strictly causal realization of symmetric +-pad_ms via bounded
          ring-buffer delay of pad_samples: Gate_delayed(t) = max_{0 <= d <= 2*pad_samples} g_raw(t - d),
          representing symmetric padding around delayed EEG sample (t - pad_samples).

    Returns
    -------
    (padded_gate, pad_samples)
        padded_gate is an int8 array of shape (T,) with values strictly in {0, 1}.
    """
    if pad_ms < 0.0:
        raise ValueError(f"pad_ms must be non-negative, got {pad_ms}")
    if fs_eeg <= 0.0:
        raise ValueError(f"fs_eeg must be positive, got {fs_eeg}")

    raw = (np.asarray(gate_raw).reshape(-1) != 0).astype(np.int8)
    n_samples = raw.size
    pad_samples = int(np.ceil((pad_ms / 1000.0) * fs_eeg)) if pad_ms > 0.0 else 0

    if n_samples == 0 or pad_samples == 0:
        return raw.copy(), pad_samples

    if mode == "symmetric":
        size = 2 * pad_samples + 1
        padded = maximum_filter1d(raw, size=size, mode="constant", cval=0)
        return padded.astype(np.int8, copy=False), pad_samples

    if mode == "causal":
        # max over [t - pad_samples, t]: origin = -(size // 2) shifts window purely backward
        size = pad_samples + 1
        # Compute via prefix sum of active counts for exact O(T) causality without edge ambiguity
        csum = np.empty(n_samples + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(raw, out=csum[1:])
        idx = np.arange(n_samples, dtype=np.int64)
        left = np.maximum(0, idx - pad_samples)
        window_sum = csum[idx + 1] - csum[left]
        return (window_sum > 0).astype(np.int8), pad_samples

    if mode == "ring_buffer":
        # Strictly causal symmetric padding for delayed sample (t - pad_samples)
        # Active if any raw gate occurred in [t - 2*pad_samples, t]
        width = 2 * pad_samples
        csum = np.empty(n_samples + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(raw, out=csum[1:])
        idx = np.arange(n_samples, dtype=np.int64)
        left = np.maximum(0, idx - width)
        window_sum = csum[idx + 1] - csum[left]
        return (window_sum > 0).astype(np.int8), pad_samples

    raise ValueError(f"Unsupported padding mode: {mode!r}. Expected 'symmetric', 'causal', or 'ring_buffer'.")


class CausalGateRingBuffer:
    """Streaming causal ring-buffer realizing symmetric +-pad_ms blink gating.

    Maintains a bounded delay of ``pad_samples`` (e.g., 40 samples = 80 ms @ 500 Hz)
    so that whenever a blink onset arrives at sample ``t``, the delayed EEG sample
    ``t - pad_samples`` already receives the full +-pad_ms symmetric gate envelope
    without violating real-time causality.
    """

    def __init__(self, pad_ms: float = 80.0, fs_eeg: float = 500.0) -> None:
        if pad_ms < 0.0:
            raise ValueError(f"pad_ms must be non-negative, got {pad_ms}")
        if fs_eeg <= 0.0:
            raise ValueError(f"fs_eeg must be positive, got {fs_eeg}")
        self.pad_ms = float(pad_ms)
        self.fs_eeg = float(fs_eeg)
        self.pad_samples = int(np.ceil((self.pad_ms / 1000.0) * self.fs_eeg)) if self.pad_ms > 0.0 else 0
        self._window_len = 2 * self.pad_samples + 1
        self._eeg_buf: deque[np.ndarray] = deque()
        self._opt_buf: deque[np.ndarray] = deque()
        self._gate_window: deque[int] = deque()
        self._active_count: int = 0

    def reset(self) -> None:
        self._eeg_buf.clear()
        self._opt_buf.clear()
        self._gate_window.clear()
        self._active_count = 0

    def push(
        self,
        eeg_sample: np.ndarray,
        opt_ref: np.ndarray,
        gate_raw: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        """Push one 500 Hz sample; returns delayed (eeg, opt_ref, padded_gate) once primed."""
        g = 1 if int(gate_raw) != 0 else 0
        self._eeg_buf.append(np.asarray(eeg_sample, dtype=np.float64).copy())
        self._opt_buf.append(np.asarray(opt_ref, dtype=np.float64).copy())
        self._gate_window.append(g)
        self._active_count += g
        if len(self._gate_window) > self._window_len:
            old_g = self._gate_window.popleft()
            self._active_count -= old_g

        if len(self._eeg_buf) <= self.pad_samples:
            return None

        delayed_eeg = self._eeg_buf.popleft()
        delayed_opt = self._opt_buf.popleft()
        padded_gate = 1 if self._active_count > 0 else 0
        return delayed_eeg, delayed_opt, padded_gate


def align_optical_to_eeg_zoh(
    eeg_timestamps: np.ndarray,
    opt_timestamps: np.ndarray,
    opt_values: np.ndarray,
    *,
    gate_raw: Optional[np.ndarray] = None,
    confidence: Optional[np.ndarray] = None,
    confidence_threshold: float = 0.6,
    pad_ms: float = 80.0,
    fs_eeg: float = 500.0,
    padding_mode: PaddingMode = "symmetric",
    trigger_gate_on_dropout: bool = True,
) -> SyncedOpticalStream:
    """Align asynchronous optical eye-tracking telemetry onto the 500 Hz EEG grid via causal ZOH.

    Strictly implements Eq. (1): r(t) = r_opt(t_k) for t_k <= s(t) < t_{k+1}.
    Never peeks at future optical samples, never warps EEG timestamps, and never
    drops EEG samples. Non-finite optical readings or low-confidence dropouts hold
    the last finite optical vector (0.0 if none seen yet) and trigger a cautious
    blink/occlusion gate when ``trigger_gate_on_dropout=True``.
    """
    eeg_ts = np.asarray(eeg_timestamps, dtype=np.float64).reshape(-1)
    opt_ts = np.asarray(opt_timestamps, dtype=np.float64).reshape(-1)
    opt_arr = np.asarray(opt_values, dtype=np.float64)
    if opt_arr.ndim == 1:
        opt_arr = opt_arr[:, np.newaxis]
    if opt_arr.ndim != 2:
        raise ValueError(f"opt_values must be 1D or 2D, got shape {opt_arr.shape}")
    if opt_ts.size == 0 or opt_arr.shape[0] != opt_ts.size:
        raise ValueError(
            f"opt_timestamps length ({opt_ts.size}) must match opt_values rows ({opt_arr.shape[0]}) and be > 0"
        )
    if opt_ts.size > 1 and np.any(np.diff(opt_ts) < 0.0):
        raise ValueError("opt_timestamps must be monotonically non-decreasing")

    n_eeg = eeg_ts.size
    n_opt, ref_dim = opt_arr.shape

    if gate_raw is not None:
        opt_gate = np.asarray(gate_raw).reshape(-1)
        if opt_gate.size != n_opt:
            raise ValueError(f"gate_raw length ({opt_gate.size}) must match opt_timestamps ({n_opt})")
        opt_gate_bin = (np.nan_to_num(opt_gate, nan=1.0) != 0).astype(np.int8)
    else:
        opt_gate_bin = np.zeros(n_opt, dtype=np.int8)

    if confidence is not None:
        opt_conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
        if opt_conf.size != n_opt:
            raise ValueError(f"confidence length ({opt_conf.size}) must match opt_timestamps ({n_opt})")
        low_conf_opt = (~np.isfinite(opt_conf)) | (opt_conf < confidence_threshold)
    else:
        low_conf_opt = np.zeros(n_opt, dtype=bool)

    # Pre-sanitize optical samples causally so non-finite values never leak into ZOH
    finite_rows = np.all(np.isfinite(opt_arr), axis=1)
    opt_dropout = (~finite_rows) | low_conf_opt

    clean_opt = np.empty_like(opt_arr, dtype=np.float64)
    last_valid = np.zeros(ref_dim, dtype=np.float64)
    for k in range(n_opt):
        if finite_rows[k] and not low_conf_opt[k]:
            last_valid = opt_arr[k].copy()
            clean_opt[k] = last_valid
        elif finite_rows[k]:
            # Low confidence but finite: hold last reliable optical vector to avoid wild jumps
            clean_opt[k] = last_valid
        else:
            clean_opt[k] = last_valid

    # Strictly causal Zero-Order Hold: idx[t] is the largest k with opt_ts[k] <= eeg_ts[t]
    idx = np.searchsorted(opt_ts, eeg_ts, side="right") - 1
    before_first = idx < 0
    safe_idx = np.clip(idx, 0, n_opt - 1)

    aligned_ref = clean_opt[safe_idx].copy()
    aligned_gate_raw = opt_gate_bin[safe_idx].copy()
    aligned_dropout = opt_dropout[safe_idx].copy()

    if np.any(before_first):
        # Strictly causal: before the first optical packet arrives, never peek at opt_ts[0]
        aligned_ref[before_first] = 0.0
        aligned_gate_raw[before_first] = 0
        aligned_dropout[before_first] = True

    if trigger_gate_on_dropout:
        aligned_gate_raw = np.bitwise_or(aligned_gate_raw, aligned_dropout.astype(np.int8))

    padded_gate, pad_samples = pad_blink_gate(
        aligned_gate_raw,
        pad_ms=pad_ms,
        fs_eeg=fs_eeg,
        mode=padding_mode,
    )

    if opt_ts.size > 1:
        dt_med = float(np.median(np.diff(opt_ts)))
        est_rate = (1.0 / dt_med) if dt_med > 0.0 else fs_eeg
    else:
        est_rate = fs_eeg

    delay_samples = pad_samples if padding_mode == "ring_buffer" else 0
    return SyncedOpticalStream(
        opt_ref=aligned_ref,
        gate=padded_gate,
        gate_raw=aligned_gate_raw.astype(np.int8, copy=False),
        dropout_mask=aligned_dropout,
        opt_timestamps=opt_ts.copy(),
        eeg_timestamps=eeg_ts.copy(),
        target_rate_hz=float(est_rate),
        pad_samples=pad_samples,
        padding_mode=padding_mode,
        delay_samples=delay_samples,
    )


def downsample_optical_zoh(
    opt_values_500hz: np.ndarray,
    target_rate_hz: float,
    fs_eeg: float = 500.0,
    *,
    gate_raw_500hz: Optional[np.ndarray] = None,
    confidence_500hz: Optional[np.ndarray] = None,
    confidence_threshold: float = 0.6,
    pad_ms: float = 80.0,
    padding_mode: PaddingMode = "symmetric",
    phase_offset_s: float = 0.0,
    trigger_gate_on_dropout: bool = True,
) -> SyncedOpticalStream:
    """Decimate a 500 Hz optical stream to an arbitrary consumer XR rate and align via causal ZOH.

    Supports arbitrary consumer rates (e.g., 30, 60, 120, 200, 240, 500 Hz) without
    ever peeking ahead of the EEG clock or dropping/warping EEG samples.
    """
    if target_rate_hz <= 0.0 or target_rate_hz > fs_eeg + 1e-9:
        raise ValueError(f"target_rate_hz ({target_rate_hz}) must lie in (0, {fs_eeg}]")
    if phase_offset_s < 0.0:
        raise ValueError(f"phase_offset_s must be non-negative, got {phase_offset_s}")

    opt_arr = np.asarray(opt_values_500hz, dtype=np.float64)
    if opt_arr.ndim == 1:
        opt_arr = opt_arr[:, np.newaxis]
    n_samples = opt_arr.shape[0]
    eeg_ts = np.arange(n_samples, dtype=np.float64) / float(fs_eeg)

    if abs(target_rate_hz - fs_eeg) < 1e-9 and phase_offset_s == 0.0:
        opt_ts = eeg_ts.copy()
        sampled_opt = opt_arr.copy()
        sampled_gate = gate_raw_500hz.copy() if gate_raw_500hz is not None else None
        sampled_conf = confidence_500hz.copy() if confidence_500hz is not None else None
    else:
        duration_s = (n_samples - 1) / float(fs_eeg) if n_samples > 1 else 0.0
        step_s = 1.0 / float(target_rate_hz)
        n_frames = int(np.floor(max(0.0, duration_s - phase_offset_s) * float(target_rate_hz))) + 1
        opt_ts = phase_offset_s + np.arange(n_frames, dtype=np.float64) * step_s
        # Causal frame sampling: frame at opt_ts[k] captures EEG-grid state at floor(opt_ts[k] * fs_eeg)
        src_idx = np.floor(opt_ts * float(fs_eeg) + 1e-12).astype(np.int64)
        src_idx = np.clip(src_idx, 0, n_samples - 1)
        sampled_opt = opt_arr[src_idx]
        sampled_gate = (
            np.asarray(gate_raw_500hz).reshape(-1)[src_idx]
            if gate_raw_500hz is not None
            else None
        )
        sampled_conf = (
            np.asarray(confidence_500hz, dtype=np.float64).reshape(-1)[src_idx]
            if confidence_500hz is not None
            else None
        )

    synced = align_optical_to_eeg_zoh(
        eeg_timestamps=eeg_ts,
        opt_timestamps=opt_ts,
        opt_values=sampled_opt,
        gate_raw=sampled_gate,
        confidence=sampled_conf,
        confidence_threshold=confidence_threshold,
        pad_ms=pad_ms,
        fs_eeg=fs_eeg,
        padding_mode=padding_mode,
        trigger_gate_on_dropout=trigger_gate_on_dropout,
    )
    return SyncedOpticalStream(
        opt_ref=synced.opt_ref,
        gate=synced.gate,
        gate_raw=synced.gate_raw,
        dropout_mask=synced.dropout_mask,
        opt_timestamps=synced.opt_timestamps,
        eeg_timestamps=synced.eeg_timestamps,
        target_rate_hz=float(target_rate_hz),
        pad_samples=synced.pad_samples,
        padding_mode=synced.padding_mode,
        delay_samples=synced.delay_samples,
    )


def get_supported_consumer_rates() -> Sequence[float]:
    """Return canonical consumer and laboratory optical sampling rates (Hz)."""
    return (30.0, 60.0, 120.0, 200.0, 240.0, 500.0)
