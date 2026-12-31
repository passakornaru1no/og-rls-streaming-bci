"""Strictly Causal v2.8.0 Architectures for Post-Blink Ringing Tail & Pre-HP Suppression.

Implements three strictly causal (zero future lookahead) architectures building on
the v2.4-v2.7 Optical-Gated RLS framework while keeping Legacy v2.7
(``StatefulOpticalGatedRLS`` in ``research/optical_gated_rls.py``) untouched:

- ``CausalAsymmetricUnionGate``:
    Bounded causal pre-blink ring buffer (``t_pre_ms`` in 60-100 ms, default 80 ms)
    + asymmetric post-blink hold (``t_post_ms`` in 250-450 ms, default 350 ms)
    merging overlapping blinks via causal set union, with decoupled dual-switch outputs:
    * ``gate_update(t) in {0, 1}``: active ONLY during the high-SNR blink core
      ``[-t_pre, +t_core_post]`` so ``(W, P)`` adapt cleanly without drift/windup.
    * ``gate_subtract(t) in [0, 1]``: remains ``1.0`` after ``gate_update`` turns off
      while ``(W, P)`` are strictly frozen, until BOTH ``t_post`` expires AND optical
      reference tail norm ``||r_tail(t)|| <= tail_energy_thresh`` (capped by
      ``max_hold_ms``), followed by a smooth causal raised-cosine cross-fade
      (``taper_ms = 25 ms``) from ``1.0`` down to ``0.0``.
- Architecture A — ``OGRLSTail``:
    Post-BP Asymmetric Union Gate + Decoupled Bleed-Off & Cosine Taper.
    Exact bitwise passthrough (``max_abs_diff == 0.0``, ``0.00%`` distortion) when
    ``gate_subtract == 0.0``.
- Architecture B — ``OGRLSPreHP``:
    Pre-High-Pass Blink Subtraction. Applies causal 50 Hz notch + ultra-gentle
    0.05 Hz 1st-order Butterworth high-pass DC blocker before causal OG-RLS
    (asymmetric union window + 25 ms cosine taper, decoupled blink-core update),
    followed by the identical causal 0.5-45 Hz 4th-order Butterworth bandpass.
- Architecture C — ``OGRLSHybrid``:
    Combines 0.05 Hz Pre-HP conditioning + Pre-HP blink subtraction with full
    decoupled dual-switch ``gate_update`` / ``gate_subtract`` monitoring
    ``||r_prehp_filt(t)||`` bleed-off + 25 ms cosine taper before the downstream
    0.5-45 Hz 4th-order Butterworth bandpass.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from research.optical_gated_rls import SharedEEGFrontEnd


# ---------------------------------------------------------------------------
# Causal Filter Primitives (Strictly Sample-by-Sample & Batch Identical)
# ---------------------------------------------------------------------------


class _CausalSOSFilter:
    """Stateful causal SOS IIR filter with identical ``step()`` and ``process()`` outputs."""

    def __init__(self, sos: np.ndarray) -> None:
        self._sos = np.ascontiguousarray(sos, dtype=np.float64)
        self._zi_template = sosfilt_zi(self._sos)  # (n_sections, 2)
        self._zi: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._zi = None

    @property
    def state_bytes(self) -> int:
        if self._zi is None:
            return int(self._zi_template.nbytes)
        return int(self._zi.nbytes)

    def step(self, sample: np.ndarray) -> np.ndarray:
        """Filter a single 1D sample of shape (C,) causally."""
        x = np.asarray(sample, dtype=np.float64).reshape(1, -1)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        n_ch = x.shape[1]
        if self._zi is None or self._zi.shape[2] != n_ch:
            self._zi = self._zi_template[:, :, np.newaxis] * x[0:1, :]
        y, self._zi = sosfilt(self._sos, x, axis=0, zi=self._zi)
        return np.ascontiguousarray(y[0], dtype=np.float64)

    def process(self, chunk: np.ndarray, *, reset: bool = False) -> np.ndarray:
        """Filter a 2D chunk of shape (T, C) causally."""
        if reset:
            self.reset()
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array (T, C), got shape {x.shape}")
        if x.shape[0] == 0:
            return x.copy()
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        n_ch = x.shape[1]
        if self._zi is None or self._zi.shape[2] != n_ch:
            self._zi = self._zi_template[:, :, np.newaxis] * x[0:1, :]
        y, self._zi = sosfilt(self._sos, x, axis=0, zi=self._zi)
        return np.ascontiguousarray(y, dtype=np.float64)


def build_prehp_sos(
    fs: float = 500.0,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
    prehp_lowcut: float = 0.05,
    prehp_order: int = 1,
) -> np.ndarray:
    """Build causal 50 Hz notch + ultra-gentle 0.05 Hz 1st-order Butterworth high-pass SOS."""
    if fs <= 0.0:
        raise ValueError(f"fs must be positive, got {fs}")
    if not (0.0 < prehp_lowcut < 0.5 * fs):
        raise ValueError(f"Invalid prehp_lowcut={prehp_lowcut} for fs={fs}")
    b_notch, a_notch = iirnotch(w0=float(notch_freq), Q=float(notch_q), fs=float(fs))
    sos_notch = tf2sos(b_notch, a_notch)
    sos_hp = butter(int(prehp_order), float(prehp_lowcut), btype="highpass", fs=float(fs), output="sos")
    return np.ascontiguousarray(np.vstack([sos_notch, sos_hp]), dtype=np.float64)


def build_bandpass_sos(
    fs: float = 500.0,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    bp_order: int = 4,
) -> np.ndarray:
    """Build causal 0.5-45 Hz 4th-order Butterworth bandpass SOS matching SharedEEGFrontEnd."""
    if fs <= 0.0:
        raise ValueError(f"fs must be positive, got {fs}")
    if not (0.0 < lowcut < highcut < 0.5 * fs):
        raise ValueError(f"Invalid bandpass [{lowcut}, {highcut}] for fs={fs}")
    return np.ascontiguousarray(
        butter(int(bp_order), [float(lowcut), float(highcut)], btype="bandpass", fs=float(fs), output="sos"),
        dtype=np.float64,
    )


def build_notch_bandpass_sos(
    fs: float = 500.0,
    notch_freq: float = 50.0,
    notch_q: float = 30.0,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    bp_order: int = 4,
) -> np.ndarray:
    """Build causal 50 Hz notch + 0.5-45 Hz 4th-order Butterworth bandpass SOS."""
    b_notch, a_notch = iirnotch(w0=float(notch_freq), Q=float(notch_q), fs=float(fs))
    sos_notch = tf2sos(b_notch, a_notch)
    sos_bp = build_bandpass_sos(fs=fs, lowcut=lowcut, highcut=highcut, bp_order=bp_order)
    return np.ascontiguousarray(np.vstack([sos_notch, sos_bp]), dtype=np.float64)


# ---------------------------------------------------------------------------
# Decoupled Dual-Switch RLS Core (Update vs. Subtract)
# ---------------------------------------------------------------------------


class _DecoupledRLSCore:
    """Stateful RLS core with decoupled adaptation (``gate_update``) and subtraction (``gate_subtract``).

    - When ``gate_update == 1``: updates ``(W, P)`` using exact Algorithm 1 with
      symmetry enforcement ``P = 0.5 * (P + P.T)`` and SPD eigenvalue clamping.
    - When ``gate_update == 0``: ``(W, P)`` remain strictly frozen (bit-for-bit unchanged).
    - Output:
      * If ``gate_subtract == 0.0``: returns exact bitwise ``raw_sample.copy()``.
      * Else: returns ``raw_sample - gate_subtract * (r @ W)``.
    """

    def __init__(
        self,
        n_channels: int = 64,
        ref_dim: int = 7,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        min_eig: float = 1e-9,
        max_p_diag: float = 1e6,
        spd_check_interval: int = 32,
    ) -> None:
        if n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {n_channels}")
        if ref_dim <= 0:
            raise ValueError(f"ref_dim must be positive, got {ref_dim}")
        if not (0.98 <= float(lambda_factor) <= 0.999):
            raise ValueError(f"lambda_factor must lie in [0.98, 0.999], got {lambda_factor}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        if min_eig <= 0.0:
            raise ValueError(f"min_eig must be positive, got {min_eig}")

        self.n_channels = int(n_channels)
        self.ref_dim = int(ref_dim)
        self.lambda_factor = float(lambda_factor)
        self.eps = float(eps)
        self.min_eig = float(min_eig)
        self.max_p_diag = float(max_p_diag)
        self.spd_check_interval = max(1, int(spd_check_interval))

        self.W = np.zeros((self.ref_dim, self.n_channels), dtype=np.float64)
        self.P = (1.0 / self.eps) * np.eye(self.ref_dim, dtype=np.float64)
        self.active_updates: int = 0
        self.frozen_subtract_steps: int = 0
        self.passthrough_steps: int = 0

    def reset(self) -> None:
        self.W.fill(0.0)
        self.P = (1.0 / self.eps) * np.eye(self.ref_dim, dtype=np.float64)
        self.active_updates = 0
        self.frozen_subtract_steps = 0
        self.passthrough_steps = 0

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.W.copy(), self.P.copy()

    def _enforce_spd(self) -> None:
        eigvals, eigvecs = np.linalg.eigh(self.P)
        if eigvals[0] < self.min_eig or eigvals[-1] > self.max_p_diag:
            clipped = np.clip(eigvals, self.min_eig, self.max_p_diag)
            self.P = (eigvecs * clipped) @ eigvecs.T
            self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        sample: np.ndarray,
        opt_ref: np.ndarray,
        gate_update: int,
        gate_subtract: float,
        *,
        core_subtract: Optional[float] = None,
        tail_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raw = np.asarray(sample, dtype=np.float64)
        if raw.shape != (self.n_channels,):
            raise ValueError(f"Expected sample shape ({self.n_channels},), got {raw.shape}")

        alpha = float(gate_subtract)
        g_upd = 1 if int(gate_update) != 0 else 0

        if g_upd == 0 and alpha == 0.0:
            self.passthrough_steps += 1
            return raw.copy()

        r = np.asarray(opt_ref, dtype=np.float64)
        if r.shape != (self.ref_dim,):
            raise ValueError(f"Expected opt_ref shape ({self.ref_dim},), got {r.shape}")
        if not np.all(np.isfinite(r)):
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

        if g_upd == 1:
            lam = self.lambda_factor
            u = self.P @ r
            denom = lam + float(np.dot(r, u))
            if not np.isfinite(denom) or denom < 1e-12:
                denom = 1e-12
            k = u / denom

            e = raw - (r @ self.W)
            self.W += np.outer(k, e)
            self.P = (self.P - np.outer(k, u)) / lam
            self.P = 0.5 * (self.P + self.P.T)

            self.active_updates += 1
            diag = np.diag(self.P)
            if (
                self.active_updates % self.spd_check_interval == 0
                or float(np.min(diag)) < self.min_eig
                or float(np.max(diag)) > self.max_p_diag
            ):
                self._enforce_spd()
        else:
            self.frozen_subtract_steps += 1

        if alpha <= 0.0:
            return raw.copy()

        if tail_mask is not None and core_subtract is not None and core_subtract < alpha:
            # Smoothly blend out non-tail (DC bias / raw gaze) components after blink core ends
            # while maintaining full alpha on zero-mean filtered optical tail components.
            r_eff = r * np.where(tail_mask, alpha, float(core_subtract))
            return raw - (r_eff @ self.W)

        if alpha >= 1.0:
            return raw - (r @ self.W)
        return raw - alpha * (r @ self.W)


# ---------------------------------------------------------------------------
# Causal Asymmetric Union Gate with Bounded Pre-Blink Ring Buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateStepOutput:
    """Output emitted by ``CausalAsymmetricUnionGate.push()`` for delayed sample ``tau = t - L_pre``."""

    delayed_eeg: np.ndarray
    delayed_opt_ref: np.ndarray
    gate_update: int  # {0, 1}
    gate_subtract: float  # [0.0, 1.0]
    tail_norm: float


class CausalAsymmetricUnionGate:
    """Strictly causal asymmetric union gate with bounded pre-blink ring buffer.

    Guarantees ZERO future lookahead: every output emitted at wall-clock sample ``t``
    depends exclusively on inputs from ``[0, ..., t]``. Pre-blink coverage of
    ``t_pre_ms`` (``L_pre = round(t_pre_ms * fs / 1000)`` samples) is realized via a
    bounded FIFO ring buffer of depth ``L_pre``.

    Decoupled Dual-Switch Behavior (for delayed sample ``tau = t - L_pre``):
    - ``gate_update(tau) in {0, 1}``: active over the causal set union of
      ``[-t_pre_ms, +t_core_post_ms]`` around every raw blink.
    - ``gate_subtract(tau) in [0, 1]``:
      * ``1.0`` during ``[-t_pre_ms, +t_post_ms]`` around every raw blink (merging
        overlapping blinks cleanly via causal set union).
      * If ``use_tail_bleed_off=True``: remains ``1.0`` beyond ``t_post_ms`` while
        ``||r_tail(tau)|| > tail_energy_thresh`` up to a hard cap ``max_hold_ms``.
      * Once hold ends, decays smoothly from ``1.0`` down to ``0.0`` via a causal
        raised-cosine cross-fade over ``taper_ms`` (20-30 ms, default 25 ms).
      * If a new blink arrives during hold or taper, immediately re-asserts
        ``gate_subtract = 1.0`` and ``gate_update = 1``.
    """

    _STATE_IDLE = 0
    _STATE_ACTIVE_OR_HOLD = 1
    _STATE_TAPER = 2

    def __init__(
        self,
        fs: float = 500.0,
        t_pre_ms: float = 80.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.05,
        max_hold_ms: float = 1400.0,
        use_tail_bleed_off: bool = True,
    ) -> None:
        if fs <= 0.0:
            raise ValueError(f"fs must be positive, got {fs}")
        if t_pre_ms < 0.0:
            raise ValueError(f"t_pre_ms must be non-negative, got {t_pre_ms}")
        if t_core_post_ms < 0.0:
            raise ValueError(f"t_core_post_ms must be non-negative, got {t_core_post_ms}")
        if t_post_ms < 0.0:
            raise ValueError(f"t_post_ms must be non-negative, got {t_post_ms}")
        if taper_ms < 0.0:
            raise ValueError(f"taper_ms must be non-negative, got {taper_ms}")
        if max_hold_ms < t_post_ms:
            raise ValueError(f"max_hold_ms ({max_hold_ms}) must be >= t_post_ms ({t_post_ms})")
        if tail_energy_thresh < 0.0:
            raise ValueError(f"tail_energy_thresh must be non-negative, got {tail_energy_thresh}")

        self.fs = float(fs)
        self.t_pre_ms = float(t_pre_ms)
        self.t_core_post_ms = float(t_core_post_ms)
        self.t_post_ms = float(t_post_ms)
        self.taper_ms = float(taper_ms)
        self.tail_energy_thresh = float(tail_energy_thresh)
        self.max_hold_ms = float(max_hold_ms)
        self.use_tail_bleed_off = bool(use_tail_bleed_off)

        self.L_pre = int(round((self.t_pre_ms / 1000.0) * self.fs))
        self.L_core_post = int(round((self.t_core_post_ms / 1000.0) * self.fs))
        self.L_post = int(round((self.t_post_ms / 1000.0) * self.fs))
        self.L_taper = int(round((self.taper_ms / 1000.0) * self.fs))
        self.L_max_hold = int(round((self.max_hold_ms / 1000.0) * self.fs))

        # Precompute raised-cosine cross-fade table of length L_taper:
        # smoothly steps strictly inside (0, 1) from 1.0 -> 0.0 with zero endpoint jump.
        if self.L_taper > 0:
            k = np.arange(1, self.L_taper + 1, dtype=np.float64)
            self._taper_weights = 0.5 * (1.0 + np.cos(np.pi * k / float(self.L_taper + 1)))
        else:
            self._taper_weights = np.empty(0, dtype=np.float64)

        self._eeg_buf: deque[np.ndarray] = deque()
        self._opt_buf: deque[np.ndarray] = deque()
        self._tail_norm_buf: deque[float] = deque()
        self._pre_gate_win: deque[int] = deque()
        self._pre_active_count: int = 0

        self._core_post_rem: int = 0
        self._post_elapsed: int = 0
        self._state: int = self._STATE_IDLE
        self._taper_idx: int = 0

    @property
    def delay_samples(self) -> int:
        return self.L_pre

    def reset(self) -> None:
        self._eeg_buf.clear()
        self._opt_buf.clear()
        self._tail_norm_buf.clear()
        self._pre_gate_win.clear()
        self._pre_active_count = 0
        self._core_post_rem = 0
        self._post_elapsed = 0
        self._state = self._STATE_IDLE
        self._taper_idx = 0

    def ring_buffer_bytes(self, n_channels: int, ref_dim: int) -> int:
        """Exact byte footprint of the bounded causal ring buffer at steady state."""
        # L_pre delayed EEG vectors + L_pre delayed optical vectors + L_pre tail norms + (L_pre+1) gate flags
        eeg_bytes = self.L_pre * int(n_channels) * 8
        opt_bytes = self.L_pre * int(ref_dim) * 8
        aux_bytes = self.L_pre * 8 + (self.L_pre + 1) * 1 + int(self._taper_weights.nbytes)
        return int(eeg_bytes + opt_bytes + aux_bytes)

    def push(
        self,
        eeg_sample: np.ndarray,
        opt_ref: np.ndarray,
        gate_raw: int | bool,
        tail_norm: float = 0.0,
    ) -> Optional[GateStepOutput]:
        """Push one wall-clock sample ``t``; emits ``GateStepOutput`` for ``tau = t - L_pre`` once primed."""
        g_now = 1 if int(gate_raw) != 0 else 0
        t_norm = float(tail_norm) if np.isfinite(tail_norm) else 0.0

        self._eeg_buf.append(np.asarray(eeg_sample, dtype=np.float64).copy())
        self._opt_buf.append(np.asarray(opt_ref, dtype=np.float64).copy())
        self._tail_norm_buf.append(t_norm)
        self._pre_gate_win.append(g_now)
        self._pre_active_count += g_now

        # Wait until ring buffer holds L_pre + 1 samples so delayed sample tau = t - L_pre has full L_pre causal preview
        if len(self._eeg_buf) <= self.L_pre:
            return None

        delayed_eeg = self._eeg_buf.popleft()
        delayed_opt = self._opt_buf.popleft()
        delayed_tail_norm = self._tail_norm_buf.popleft()
        g_raw_delayed = self._pre_gate_win[0]

        # Any raw blink in [tau, tau + L_pre]?
        in_pre_or_raw = self._pre_active_count > 0

        # Pop oldest gate after inspecting [tau, tau + L_pre] so window stays length L_pre for next step
        old_g = self._pre_gate_win.popleft()
        self._pre_active_count -= old_g

        # 1. Decoupled gate_update(tau) in {0, 1}: union of [-L_pre, +L_core_post]
        if in_pre_or_raw:
            gate_update = 1
            if g_raw_delayed == 1:
                self._core_post_rem = self.L_core_post
            elif self._core_post_rem > 0:
                self._core_post_rem -= 1
        elif self._core_post_rem > 0:
            gate_update = 1
            self._core_post_rem -= 1
        else:
            gate_update = 0

        # 2. Decoupled gate_subtract(tau) in [0.0, 1.0]: union of [-L_pre, +L_post/bleed_off] + cosine taper
        if in_pre_or_raw:
            # Immediately assert / re-assert active hold (even if mid-hold or mid-taper!)
            self._state = self._STATE_ACTIVE_OR_HOLD
            self._taper_idx = 0
            if g_raw_delayed == 1:
                self._post_elapsed = 0
            gate_subtract = 1.0
        elif self._state == self._STATE_ACTIVE_OR_HOLD:
            self._post_elapsed += 1
            need_min_hold = self._post_elapsed <= self.L_post
            need_tail_bleed = (
                self.use_tail_bleed_off
                and (delayed_tail_norm > self.tail_energy_thresh)
                and (self._post_elapsed <= self.L_max_hold)
            )
            if need_min_hold or need_tail_bleed:
                gate_subtract = 1.0
            else:
                if self.L_taper > 0:
                    self._state = self._STATE_TAPER
                    self._taper_idx = 0
                    gate_subtract = float(self._taper_weights[self._taper_idx])
                    self._taper_idx += 1
                    if self._taper_idx >= self.L_taper:
                        self._state = self._STATE_IDLE
                else:
                    self._state = self._STATE_IDLE
                    gate_subtract = 0.0
        elif self._state == self._STATE_TAPER:
            gate_subtract = float(self._taper_weights[self._taper_idx])
            self._taper_idx += 1
            if self._taper_idx >= self.L_taper:
                self._state = self._STATE_IDLE
        else:
            gate_subtract = 0.0

        return GateStepOutput(
            delayed_eeg=delayed_eeg,
            delayed_opt_ref=delayed_opt,
            gate_update=gate_update,
            gate_subtract=gate_subtract,
            tail_norm=delayed_tail_norm,
        )


# ---------------------------------------------------------------------------
# Optical Reference Helper (Strictly Causal Streaming & Batch)
# ---------------------------------------------------------------------------


def _infer_dynamic_and_bias_columns(opt_ref: np.ndarray) -> Tuple[Tuple[int, ...], bool]:
    """Identify dynamic optical columns vs. constant bias column (last column == 1.0)."""
    if opt_ref.ndim == 1:
        return (0,), False
    m = opt_ref.shape[1]
    if m == 0:
        return (), False
    # Convention across cee-research: raw 4-D optical ref is [gaze_x, gaze_y, blink_proxy, 1.0]
    if m >= 2:
        last_col = opt_ref[:, -1]
        if np.all(np.isfinite(last_col)) and float(np.max(np.abs(last_col - 1.0))) < 1e-9:
            return tuple(range(m - 1)), True
    return tuple(range(m)), False


def _default_tail_indices(ref_dim: int, mode: Literal["all_filtered", "blink_filtered"]) -> Tuple[int, ...]:
    """Infer filtered optical reference indices for tail-energy monitoring."""
    if ref_dim == 7:
        # Standard 7-D conditioned optical ref: [gx, gy, blink, filt_gx, filt_gy, filt_blink, 1.0]
        return (5,) if mode == "blink_filtered" else (3, 4, 5)
    if ref_dim >= 3:
        # Fallback: second half of non-bias columns
        dyn = (ref_dim - 1) // 2
        if dyn > 0:
            if mode == "blink_filtered":
                return (2 * dyn - 1,)
            return tuple(range(dyn, 2 * dyn))
    return tuple(range(ref_dim))


# ---------------------------------------------------------------------------
# Architecture A: OGRLSTail (Post-BP Asymmetric Union Gate + Bleed-Off + Taper)
# ---------------------------------------------------------------------------


class OGRLSTail:
    """Architecture A: Post-BP Asymmetric Union Gate + Decoupled Bleed-Off & Cosine Taper.

    Operates on causal 50 Hz notch + 0.5-45 Hz Butterworth bandpass EEG ``raw(t)`` and
    phase-matched 7-D optical reference ``r(t)``.

    - If ``apply_frontend=False`` (default): accepts already front-end-conditioned
      ``(eeg_bp, opt_ref_cond, gate_raw)`` directly so quiet fixation passthrough is
      bitwise identical (``max_abs_diff == 0.0``, ``0.00%`` distortion) to ``raw(t)``.
    - If ``apply_frontend=True``: applies the causal ``50 Hz notch + 0.5-45 Hz BP``
      front-end to both raw EEG and dynamic optical channels internally.
    """

    def __init__(
        self,
        n_channels: int = 64,
        ref_dim: int = 7,
        fs: float = 500.0,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        t_pre_ms: float = 80.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.02,
        max_hold_ms: float = 1400.0,
        use_tail_bleed_off: bool = True,
        tail_indices: Optional[Sequence[int]] = None,
        apply_frontend: bool = False,
        n_raw_opt_dyn: int = 3,
    ) -> None:
        self.n_channels = int(n_channels)
        self.fs = float(fs)
        self.apply_frontend = bool(apply_frontend)
        self.n_raw_opt_dyn = int(n_raw_opt_dyn)
        self.ref_dim = (2 * self.n_raw_opt_dyn + 1) if self.apply_frontend else int(ref_dim)

        self.gate = CausalAsymmetricUnionGate(
            fs=self.fs,
            t_pre_ms=t_pre_ms,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=tail_energy_thresh,
            max_hold_ms=max_hold_ms,
            use_tail_bleed_off=use_tail_bleed_off,
        )
        self.rls = _DecoupledRLSCore(
            n_channels=self.n_channels,
            ref_dim=self.ref_dim,
            lambda_factor=lambda_factor,
            eps=eps,
        )
        if tail_indices is not None:
            self.tail_indices: Tuple[int, ...] = tuple(int(i) for i in tail_indices)
        else:
            self.tail_indices = _default_tail_indices(self.ref_dim, mode="blink_filtered")

        # Boolean mask identifying zero-mean filtered optical tail columns (excluding DC bias
        # and raw DC gaze offsets so frozen post-blink hold never injects a phantom DC pedestal).
        self._tail_mask = np.zeros(self.ref_dim, dtype=bool)
        if self.tail_indices:
            self._tail_mask[list(self.tail_indices)] = True
        else:
            self._tail_mask[:] = True
        self._core_taper_idx: int = self.gate.L_taper

        sos_fe = build_notch_bandpass_sos(fs=self.fs)
        self._eeg_fe = _CausalSOSFilter(sos_fe) if self.apply_frontend else None
        self._opt_fe = _CausalSOSFilter(sos_fe) if self.apply_frontend else None

        self.last_gate_update: int = 0
        self.last_gate_subtract: float = 0.0

    @property
    def delay_samples(self) -> int:
        return self.gate.delay_samples

    def reset(self) -> None:
        self.gate.reset()
        self.rls.reset()
        if self._eeg_fe is not None:
            self._eeg_fe.reset()
        if self._opt_fe is not None:
            self._opt_fe.reset()
        self._core_taper_idx = self.gate.L_taper
        self.last_gate_update = 0
        self.last_gate_subtract = 0.0

    def _compute_core_subtract(self, gate_update: int, gate_subtract: float) -> float:
        """Causal raised-cosine fade-out for non-tail (DC/raw) reference terms when gate_update turns off."""
        if gate_subtract <= 0.0:
            self._core_taper_idx = self.gate.L_taper
            return 0.0
        if gate_update == 1:
            self._core_taper_idx = 0
            return gate_subtract
        if self._core_taper_idx < self.gate.L_taper:
            w = float(self.gate._taper_weights[self._core_taper_idx])
            self._core_taper_idx += 1
            return min(gate_subtract, w)
        return 0.0

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.rls.get_state()

    def state_memory_bytes(self) -> Dict[str, int]:
        w_bytes = int(self.rls.W.nbytes)
        p_bytes = int(self.rls.P.nbytes)
        rb_bytes = self.gate.ring_buffer_bytes(self.n_channels, self.ref_dim)
        fe_bytes = 0
        if self._eeg_fe is not None:
            fe_bytes += self._eeg_fe.state_bytes
        if self._opt_fe is not None:
            fe_bytes += self._opt_fe.state_bytes
        return {
            "rls_w_bytes": w_bytes,
            "rls_p_bytes": p_bytes,
            "rls_w_and_p_bytes": w_bytes + p_bytes,
            "ring_buffer_bytes": rb_bytes,
            "filter_zi_bytes": fe_bytes,
            "total_state_bytes": w_bytes + p_bytes + rb_bytes + fe_bytes,
        }

    def _condition_step(self, eeg_sample: np.ndarray, opt_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        if self.apply_frontend:
            assert self._eeg_fe is not None and self._opt_fe is not None
            x_bp = self._eeg_fe.step(eeg_sample)
            r_raw = np.asarray(opt_ref, dtype=np.float64).reshape(-1)
            r_dyn = r_raw[: self.n_raw_opt_dyn]
            r_filt = self._opt_fe.step(r_dyn)
            r_cond = np.concatenate([r_dyn, r_filt, np.array([1.0], dtype=np.float64)])
            tail_norm = float(np.linalg.norm(r_cond[list(self.tail_indices)])) if self.tail_indices else 0.0
            return x_bp, r_cond, tail_norm

        x_bp = np.asarray(eeg_sample, dtype=np.float64)
        r_cond = np.asarray(opt_ref, dtype=np.float64)
        tail_norm = float(np.linalg.norm(r_cond[list(self.tail_indices)])) if self.tail_indices else 0.0
        return x_bp, r_cond, tail_norm

    def step(
        self,
        eeg_sample: np.ndarray,
        opt_ref: np.ndarray,
        gate_raw: int | bool,
    ) -> Optional[np.ndarray]:
        """Process one causal sample. Returns ``None`` while priming the ``L_pre`` ring buffer."""
        x_bp, r_cond, tail_norm = self._condition_step(eeg_sample, opt_ref)
        gated = self.gate.push(x_bp, r_cond, gate_raw, tail_norm=tail_norm)
        if gated is None:
            self.last_gate_update = 0
            self.last_gate_subtract = 0.0
            return None

        self.last_gate_update = gated.gate_update
        self.last_gate_subtract = gated.gate_subtract
        core_sub = self._compute_core_subtract(gated.gate_update, gated.gate_subtract)
        return self.rls.step(
            gated.delayed_eeg,
            gated.delayed_opt_ref,
            gated.gate_update,
            gated.gate_subtract,
            core_subtract=core_sub,
            tail_mask=self._tail_mask,
        )

    def process_batch(
        self,
        eeg: np.ndarray,
        opt_ref: np.ndarray,
        gate_raw: np.ndarray,
        *,
        reset: bool = True,
        return_gates: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal batch processing returning wall-clock-aligned output of shape ``(T, C)``.

        Output ``out[t]`` for ``t >= delay_samples`` corresponds to delayed input sample
        ``t - delay_samples``. Perturbing any input at ``t' >= t0`` has ZERO effect on
        ``out[:t0]``.
        """
        if reset:
            self.reset()

        x = np.asarray(eeg, dtype=np.float64)
        r_in = np.asarray(opt_ref, dtype=np.float64)
        g_in = np.asarray(gate_raw).reshape(-1)

        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected eeg shape (T, {self.n_channels}), got {x.shape}")
        n_samples = x.shape[0]
        if r_in.ndim == 1:
            r_in = r_in[:, np.newaxis]
        if r_in.shape[0] != n_samples or g_in.shape[0] != n_samples:
            raise ValueError("eeg, opt_ref, and gate_raw must have matching length T")

        if self.apply_frontend:
            assert self._eeg_fe is not None and self._opt_fe is not None
            x_bp = self._eeg_fe.process(x, reset=False)
            r_dyn = r_in[:, : self.n_raw_opt_dyn]
            r_filt = self._opt_fe.process(r_dyn, reset=False)
            r_cond = np.hstack([r_dyn, r_filt, np.ones((n_samples, 1), dtype=np.float64)])
            tail_norms = (
                np.linalg.norm(r_cond[:, list(self.tail_indices)], axis=1)
                if self.tail_indices
                else np.zeros(n_samples, dtype=np.float64)
            )
        else:
            x_bp = x
            r_cond = r_in
            if r_cond.shape[1] != self.ref_dim:
                raise ValueError(f"Expected opt_ref shape (T, {self.ref_dim}), got {r_cond.shape}")
            tail_norms = (
                np.linalg.norm(r_cond[:, list(self.tail_indices)], axis=1)
                if self.tail_indices
                else np.zeros(n_samples, dtype=np.float64)
            )

        out = np.zeros((n_samples, self.n_channels), dtype=np.float64)
        g_upd_trace = np.zeros(n_samples, dtype=np.int8)
        g_sub_trace = np.zeros(n_samples, dtype=np.float64)

        for t in range(n_samples):
            gated = self.gate.push(x_bp[t], r_cond[t], int(g_in[t]), tail_norm=float(tail_norms[t]))
            if gated is None:
                continue
            g_upd_trace[t] = gated.gate_update
            g_sub_trace[t] = gated.gate_subtract
            core_sub = self._compute_core_subtract(gated.gate_update, gated.gate_subtract)
            out[t] = self.rls.step(
                gated.delayed_eeg,
                gated.delayed_opt_ref,
                gated.gate_update,
                gated.gate_subtract,
                core_subtract=core_sub,
                tail_mask=self._tail_mask,
            )

        if return_gates:
            return out, g_upd_trace, g_sub_trace
        return out


# ---------------------------------------------------------------------------
# Architecture B & C Shared Base: Pre-HP Conditioning -> Causal OG-RLS -> 0.5-45 Hz BP
# ---------------------------------------------------------------------------


class _PreHPBaseArchitecture:
    """Shared strictly causal Pre-HP -> OG-RLS -> Downstream 0.5-45 Hz BP architecture."""

    def __init__(
        self,
        *,
        n_channels: int = 64,
        n_raw_opt_dyn: int = 3,
        fs: float = 500.0,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        prehp_lowcut: float = 0.05,
        prehp_order: int = 1,
        bp_lowcut: float = 0.5,
        bp_highcut: float = 45.0,
        bp_order: int = 4,
        t_pre_ms: float = 80.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.05,
        max_hold_ms: float = 1400.0,
        use_tail_bleed_off: bool = False,
        tail_opt_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.n_channels = int(n_channels)
        self.n_raw_opt_dyn = int(n_raw_opt_dyn)
        self.ref_dim = 2 * self.n_raw_opt_dyn + 1  # [r_dyn, r_prehp_filt, 1.0]
        self.fs = float(fs)
        self.prehp_lowcut = float(prehp_lowcut)
        self.prehp_order = int(prehp_order)
        self.bp_lowcut = float(bp_lowcut)
        self.bp_highcut = float(bp_highcut)
        self.bp_order = int(bp_order)

        sos_prehp = build_prehp_sos(
            fs=self.fs,
            notch_freq=notch_freq,
            notch_q=notch_q,
            prehp_lowcut=self.prehp_lowcut,
            prehp_order=self.prehp_order,
        )
        sos_bp = build_bandpass_sos(
            fs=self.fs,
            lowcut=self.bp_lowcut,
            highcut=self.bp_highcut,
            bp_order=self.bp_order,
        )

        self._eeg_prehp = _CausalSOSFilter(sos_prehp)
        self._opt_prehp = _CausalSOSFilter(sos_prehp)
        self._eeg_bp = _CausalSOSFilter(sos_bp)

        self.gate = CausalAsymmetricUnionGate(
            fs=self.fs,
            t_pre_ms=t_pre_ms,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=tail_energy_thresh,
            max_hold_ms=max_hold_ms,
            use_tail_bleed_off=use_tail_bleed_off,
        )
        self.rls = _DecoupledRLSCore(
            n_channels=self.n_channels,
            ref_dim=self.ref_dim,
            lambda_factor=lambda_factor,
            eps=eps,
        )

        # Indices into r_prehp_filt (length n_raw_opt_dyn) used for ||r_prehp_filt(t)|| tail bleed-off.
        # Default monitors the blink channel (last dynamic optical channel) when 3 dynamic channels
        # [gaze_x, gaze_y, blink_proxy] are present, avoiding false holds from slow DC gaze shifts
        # passing through the 0.05 Hz HP filter.
        if tail_opt_indices is not None:
            self.tail_opt_indices: Tuple[int, ...] = tuple(int(i) for i in tail_opt_indices)
        elif self.n_raw_opt_dyn >= 3:
            self.tail_opt_indices = (self.n_raw_opt_dyn - 1,)
        else:
            self.tail_opt_indices = tuple(range(self.n_raw_opt_dyn))

        self.last_gate_update: int = 0
        self.last_gate_subtract: float = 0.0

    @property
    def delay_samples(self) -> int:
        return self.gate.delay_samples

    def reset(self) -> None:
        self._eeg_prehp.reset()
        self._opt_prehp.reset()
        self._eeg_bp.reset()
        self.gate.reset()
        self.rls.reset()
        self.last_gate_update = 0
        self.last_gate_subtract = 0.0

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.rls.get_state()

    def state_memory_bytes(self) -> Dict[str, int]:
        w_bytes = int(self.rls.W.nbytes)
        p_bytes = int(self.rls.P.nbytes)
        rb_bytes = self.gate.ring_buffer_bytes(self.n_channels, self.ref_dim)
        fe_bytes = self._eeg_prehp.state_bytes + self._opt_prehp.state_bytes + self._eeg_bp.state_bytes
        return {
            "rls_w_bytes": w_bytes,
            "rls_p_bytes": p_bytes,
            "rls_w_and_p_bytes": w_bytes + p_bytes,
            "ring_buffer_bytes": rb_bytes,
            "filter_zi_bytes": fe_bytes,
            "total_state_bytes": w_bytes + p_bytes + rb_bytes + fe_bytes,
        }

    def step(
        self,
        raw_eeg_sample: np.ndarray,
        raw_opt_ref: np.ndarray,
        gate_raw: int | bool,
    ) -> Optional[np.ndarray]:
        """Process one raw (un-bandpassed) sample causally. Returns ``None`` during ``L_pre`` priming."""
        x_prehp = self._eeg_prehp.step(raw_eeg_sample)
        r_raw = np.asarray(raw_opt_ref, dtype=np.float64).reshape(-1)
        r_dyn = r_raw[: self.n_raw_opt_dyn]
        r_prehp_filt = self._opt_prehp.step(r_dyn)
        r_cond = np.concatenate([r_dyn, r_prehp_filt, np.array([1.0], dtype=np.float64)])

        tail_norm = (
            float(np.linalg.norm(r_prehp_filt[list(self.tail_opt_indices)]))
            if self.tail_opt_indices
            else 0.0
        )

        gated = self.gate.push(x_prehp, r_cond, gate_raw, tail_norm=tail_norm)
        if gated is None:
            self.last_gate_update = 0
            self.last_gate_subtract = 0.0
            return None

        self.last_gate_update = gated.gate_update
        self.last_gate_subtract = gated.gate_subtract
        cleaned_prehp = self.rls.step(
            gated.delayed_eeg,
            gated.delayed_opt_ref,
            gated.gate_update,
            gated.gate_subtract,
        )
        return self._eeg_bp.step(cleaned_prehp)

    def process_batch(
        self,
        raw_eeg: np.ndarray,
        raw_opt_ref: np.ndarray,
        gate_raw: np.ndarray,
        *,
        reset: bool = True,
        return_gates: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal batch processing of raw EEG and raw optical telemetry.

        Returns wall-clock-aligned ``(T, C)`` array where ``out[t]`` for ``t >= delay_samples``
        corresponds to delayed input sample ``t - delay_samples``.
        """
        if reset:
            self.reset()

        x = np.asarray(raw_eeg, dtype=np.float64)
        r_in = np.asarray(raw_opt_ref, dtype=np.float64)
        g_in = np.asarray(gate_raw).reshape(-1)

        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected raw_eeg shape (T, {self.n_channels}), got {x.shape}")
        n_samples = x.shape[0]
        if r_in.ndim == 1:
            r_in = r_in[:, np.newaxis]
        if r_in.shape[0] != n_samples or g_in.shape[0] != n_samples:
            raise ValueError("raw_eeg, raw_opt_ref, and gate_raw must have matching length T")
        if r_in.shape[1] < self.n_raw_opt_dyn:
            raise ValueError(
                f"raw_opt_ref has {r_in.shape[1]} columns, expected >= {self.n_raw_opt_dyn}"
            )

        # Stage 1: Causal 50 Hz notch + 0.05 Hz 1st-order Butterworth high-pass
        x_prehp = self._eeg_prehp.process(x, reset=False)
        r_dyn = r_in[:, : self.n_raw_opt_dyn]
        r_prehp_filt = self._opt_prehp.process(r_dyn, reset=False)
        r_cond = np.hstack([r_dyn, r_prehp_filt, np.ones((n_samples, 1), dtype=np.float64)])
        tail_norms = (
            np.linalg.norm(r_prehp_filt[:, list(self.tail_opt_indices)], axis=1)
            if self.tail_opt_indices
            else np.zeros(n_samples, dtype=np.float64)
        )

        # Stage 2: Causal Pre-HP OG-RLS over delayed stream
        cleaned_prehp_list: List[np.ndarray] = []
        g_upd_trace = np.zeros(n_samples, dtype=np.int8)
        g_sub_trace = np.zeros(n_samples, dtype=np.float64)
        first_valid_t: Optional[int] = None

        for t in range(n_samples):
            gated = self.gate.push(x_prehp[t], r_cond[t], int(g_in[t]), tail_norm=float(tail_norms[t]))
            if gated is None:
                continue
            if first_valid_t is None:
                first_valid_t = t
            g_upd_trace[t] = gated.gate_update
            g_sub_trace[t] = gated.gate_subtract
            cleaned_prehp_list.append(
                self.rls.step(
                    gated.delayed_eeg,
                    gated.delayed_opt_ref,
                    gated.gate_update,
                    gated.gate_subtract,
                )
            )

        # Stage 3: Downstream causal 0.5-45 Hz 4th-order Butterworth bandpass
        out = np.zeros((n_samples, self.n_channels), dtype=np.float64)
        if cleaned_prehp_list and first_valid_t is not None:
            cleaned_prehp_mat = np.vstack(cleaned_prehp_list)
            out[first_valid_t:] = self._eeg_bp.process(cleaned_prehp_mat, reset=False)

        if return_gates:
            return out, g_upd_trace, g_sub_trace
        return out


class OGRLSPreHP(_PreHPBaseArchitecture):
    """Architecture B: Pre-High-Pass Blink Subtraction.

    Applies causal 50 Hz notch + 0.05 Hz 1st-order Butterworth high-pass DC blocker
    before causal OG-RLS with asymmetric union window (``t_pre=80 ms``, ``t_post=350 ms``,
    ``25 ms`` cosine taper, decoupled blink-core ``gate_update``), followed by the
    identical causal 0.5-45 Hz 4th-order Butterworth bandpass.
    """

    def __init__(
        self,
        n_channels: int = 64,
        n_raw_opt_dyn: int = 3,
        fs: float = 500.0,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        t_pre_ms: float = 80.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        prehp_lowcut: float = 0.05,
        prehp_order: int = 1,
        bp_lowcut: float = 0.5,
        bp_highcut: float = 45.0,
        bp_order: int = 4,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            n_raw_opt_dyn=n_raw_opt_dyn,
            fs=fs,
            lambda_factor=lambda_factor,
            eps=eps,
            prehp_lowcut=prehp_lowcut,
            prehp_order=prehp_order,
            bp_lowcut=bp_lowcut,
            bp_highcut=bp_highcut,
            bp_order=bp_order,
            t_pre_ms=t_pre_ms,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=0.0,
            max_hold_ms=t_post_ms,
            use_tail_bleed_off=False,
        )


class OGRLSHybrid(_PreHPBaseArchitecture):
    """Architecture C: Pre-HP Subtraction + Full Decoupled Tail Bleed-Off & Cosine Taper.

    Combines 0.05 Hz Pre-HP conditioning + Pre-HP blink subtraction with full decoupled
    dual-switch ``gate_update`` / ``gate_subtract`` monitoring ``||r_prehp_filt(t)||``
    bleed-off (capped at ``max_hold_ms``) + 25 ms causal raised-cosine taper before the
    downstream 0.5-45 Hz 4th-order Butterworth bandpass.
    """

    def __init__(
        self,
        n_channels: int = 64,
        n_raw_opt_dyn: int = 3,
        fs: float = 500.0,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        t_pre_ms: float = 80.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.05,
        max_hold_ms: float = 1400.0,
        prehp_lowcut: float = 0.05,
        prehp_order: int = 1,
        bp_lowcut: float = 0.5,
        bp_highcut: float = 45.0,
        bp_order: int = 4,
        tail_opt_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            n_raw_opt_dyn=n_raw_opt_dyn,
            fs=fs,
            lambda_factor=lambda_factor,
            eps=eps,
            prehp_lowcut=prehp_lowcut,
            prehp_order=prehp_order,
            bp_lowcut=bp_lowcut,
            bp_highcut=bp_highcut,
            bp_order=bp_order,
            t_pre_ms=t_pre_ms,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=tail_energy_thresh,
            max_hold_ms=max_hold_ms,
            use_tail_bleed_off=True,
            tail_opt_indices=tail_opt_indices,
        )


# ---------------------------------------------------------------------------
# Alignment, Tail/Boundary Metrics, and Parameter-Sweep Helpers
# ---------------------------------------------------------------------------


def align_delayed_stream(
    delayed_output: np.ndarray,
    reference: np.ndarray,
    delay_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align causal delayed output ``out[L_pre:]`` 1-to-1 with ``reference[:T - L_pre]``."""
    d = int(delay_samples)
    if d < 0:
        raise ValueError(f"delay_samples must be non-negative, got {d}")
    if d == 0:
        return delayed_output, reference
    if d >= delayed_output.shape[0]:
        raise ValueError(f"delay_samples ({d}) >= sequence length ({delayed_output.shape[0]})")
    return delayed_output[d:], reference[:-d]


def build_post_blink_tail_mask(
    n_samples: int,
    blink_intervals: Sequence[Tuple[int, int]],
    fs: float = 500.0,
    tail_start_s: float = 0.20,
    tail_end_s: float = 1.50,
    exclude_active_blinks: bool = True,
) -> np.ndarray:
    """Boolean mask selecting post-blink ringing tail windows ``[b_end + tail_start, b_end + tail_end]``."""
    mask = np.zeros(int(n_samples), dtype=bool)
    off_start = int(round(tail_start_s * fs))
    off_end = int(round(tail_end_s * fs))
    for b0, b1 in blink_intervals:
        t0 = max(0, int(b1) + off_start)
        t1 = min(int(n_samples), int(b1) + off_end)
        if t1 > t0:
            mask[t0:t1] = True
    if exclude_active_blinks:
        for b0, b1 in blink_intervals:
            s0 = max(0, int(b0))
            s1 = min(int(n_samples), int(b1))
            if s1 > s0:
                mask[s0:s1] = False
    return mask


def compute_post_blink_tail_rmse(
    cleaned: np.ndarray,
    reference: np.ndarray,
    blink_intervals: Sequence[Tuple[int, int]],
    *,
    fs: float = 500.0,
    tail_start_s: float = 0.20,
    tail_end_s: float = 1.50,
    channel_indices: Optional[Sequence[int]] = None,
) -> float:
    """Compute RMSE (uV) strictly within post-blink ringing tail windows ``[+0.20, +1.50 s]``."""
    n_samples = min(cleaned.shape[0], reference.shape[0])
    mask = build_post_blink_tail_mask(
        n_samples=n_samples,
        blink_intervals=blink_intervals,
        fs=fs,
        tail_start_s=tail_start_s,
        tail_end_s=tail_end_s,
        exclude_active_blinks=True,
    )
    if not np.any(mask):
        return float("nan")
    c_sub = cleaned[:n_samples][mask]
    r_sub = reference[:n_samples][mask]
    if channel_indices is not None:
        idx = list(channel_indices)
        c_sub = c_sub[:, idx]
        r_sub = r_sub[:, idx]
    diff = c_sub - r_sub
    return float(np.sqrt(np.mean(diff * diff)))


def compute_boundary_max_step_jump(
    signal: np.ndarray,
    gate_trace: np.ndarray,
    *,
    channel_indices: Optional[Sequence[int]] = None,
    half_window: int = 2,
) -> float:
    """Compute mean across gate-off transitions of the peak sample-to-sample jump ``|x[t] - x[t-1]|``.

    Measures boundary click/discontinuity severity right where subtraction disengages
    (transition from ``gate > 0`` to ``gate == 0``).
    """
    sig = np.asarray(signal, dtype=np.float64)
    g = np.asarray(gate_trace, dtype=np.float64).reshape(-1)
    n_samples = min(sig.shape[0], g.size)
    if n_samples < 3:
        return 0.0
    if channel_indices is not None:
        sig = sig[:n_samples, list(channel_indices)]
    else:
        sig = sig[:n_samples]

    active = g[:n_samples] > 0.0
    # Falling edges: active[t-1] == True and active[t] == False
    falling_edges = np.where(active[:-1] & (~active[1:]))[0] + 1
    if falling_edges.size == 0:
        return 0.0

    diffs = np.abs(np.diff(sig, axis=0))  # diffs[k] = |sig[k+1] - sig[k]|
    hw = max(0, int(half_window))
    edge_peaks: List[float] = []
    for edge in falling_edges:
        lo = max(0, int(edge) - 1 - hw)
        hi = min(diffs.shape[0], int(edge) + hw)
        if hi > lo:
            edge_peaks.append(float(np.max(diffs[lo:hi])))
    return float(np.mean(edge_peaks)) if edge_peaks else 0.0


@dataclass(frozen=True)
class V280SweepPoint:
    """Single ``(t_pre_ms, t_post_ms)`` configuration in the v2.8.0 parameter sweep."""

    t_pre_ms: float
    t_post_ms: float
    taper_ms: float = 25.0
    tail_energy_thresh: float = 0.02
    max_hold_ms: float = 1400.0


def get_v280_parameter_sweep_grid(
    t_pre_grid_ms: Sequence[float] = (60.0, 80.0, 100.0),
    t_post_grid_ms: Sequence[float] = (250.0, 350.0, 450.0),
    taper_ms: float = 25.0,
    tail_energy_thresh: float = 0.02,
    max_hold_ms: float = 1400.0,
) -> List[V280SweepPoint]:
    """Return the canonical 3x3 ``(t_pre, t_post)`` parameter sweep grid."""
    return [
        V280SweepPoint(
            t_pre_ms=float(tp),
            t_post_ms=float(tpost),
            taper_ms=float(taper_ms),
            tail_energy_thresh=float(tail_energy_thresh),
            max_hold_ms=float(max_hold_ms),
        )
        for tp in t_pre_grid_ms
        for tpost in t_post_grid_ms
    ]


def run_v280_parameter_sweep(
    architecture: Literal["og_rls_tail", "og_rls_prehp", "og_rls_hybrid"],
    raw_eeg: np.ndarray,
    clean_eeg_raw: np.ndarray,
    raw_opt_ref: np.ndarray,
    gate_raw: np.ndarray,
    blink_intervals: Sequence[Tuple[int, int]],
    *,
    fs: float = 500.0,
    channel_indices: Optional[Sequence[int]] = None,
    sweep_grid: Optional[Sequence[V280SweepPoint]] = None,
    lambda_factor: float = 0.995,
    eps: float = 1e-2,
) -> List[Dict[str, Any]]:
    """Evaluate a v2.8.0 causal architecture across ``(t_pre, t_post)`` sweep configurations."""
    grid = list(sweep_grid) if sweep_grid is not None else get_v280_parameter_sweep_grid()
    n_channels = raw_eeg.shape[1]

    # Reference ground truth conditioned through the identical SharedEEGFrontEnd
    fe_clean = SharedEEGFrontEnd(fs=fs)
    clean_bp = fe_clean.process(clean_eeg_raw, reset=True)

    fe_raw = SharedEEGFrontEnd(fs=fs)
    raw_bp = fe_raw.process(raw_eeg, reset=True)
    opt_cond = fe_raw.condition_optical_reference(raw_opt_ref, include_raw=True, include_bias=True)

    results: List[Dict[str, Any]] = []
    for pt in grid:
        if architecture == "og_rls_tail":
            model: Any = OGRLSTail(
                n_channels=n_channels,
                ref_dim=opt_cond.shape[1],
                fs=fs,
                lambda_factor=lambda_factor,
                eps=eps,
                t_pre_ms=pt.t_pre_ms,
                t_post_ms=pt.t_post_ms,
                taper_ms=pt.taper_ms,
                tail_energy_thresh=pt.tail_energy_thresh,
                max_hold_ms=pt.max_hold_ms,
                apply_frontend=False,
            )
            out_delayed, g_upd, g_sub = model.process_batch(
                raw_bp, opt_cond, gate_raw, reset=True, return_gates=True
            )
        elif architecture == "og_rls_prehp":
            model = OGRLSPreHP(
                n_channels=n_channels,
                n_raw_opt_dyn=3,
                fs=fs,
                lambda_factor=lambda_factor,
                eps=eps,
                t_pre_ms=pt.t_pre_ms,
                t_post_ms=pt.t_post_ms,
                taper_ms=pt.taper_ms,
            )
            out_delayed, g_upd, g_sub = model.process_batch(
                raw_eeg, raw_opt_ref, gate_raw, reset=True, return_gates=True
            )
        elif architecture == "og_rls_hybrid":
            model = OGRLSHybrid(
                n_channels=n_channels,
                n_raw_opt_dyn=3,
                fs=fs,
                lambda_factor=lambda_factor,
                eps=eps,
                t_pre_ms=pt.t_pre_ms,
                t_post_ms=pt.t_post_ms,
                taper_ms=pt.taper_ms,
                tail_energy_thresh=pt.tail_energy_thresh,
                max_hold_ms=pt.max_hold_ms,
            )
            out_delayed, g_upd, g_sub = model.process_batch(
                raw_eeg, raw_opt_ref, gate_raw, reset=True, return_gates=True
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture!r}")

        d = model.delay_samples
        cleaned_al, clean_gt_al = align_delayed_stream(out_delayed, clean_bp, d)
        _, raw_bp_al = align_delayed_stream(out_delayed, raw_bp, d)
        g_sub_al = g_sub[d:]
        g_upd_al = g_upd[d:]

        # Filter blink intervals to valid aligned horizon
        n_al = cleaned_al.shape[0]
        valid_blinks = [(b0, min(b1, n_al)) for b0, b1 in blink_intervals if b0 < n_al]

        tail_rmse = compute_post_blink_tail_rmse(
            cleaned_al, clean_gt_al, valid_blinks, fs=fs, channel_indices=channel_indices
        )
        boundary_jump = compute_boundary_max_step_jump(
            cleaned_al, g_sub_al, channel_indices=channel_indices
        )

        # Blink core RMSE & quiet fixation RMSE (where gate_subtract == 0.0)
        blink_mask = np.zeros(n_al, dtype=bool)
        for b0, b1 in valid_blinks:
            blink_mask[b0:b1] = True
        fix_mask = g_sub_al == 0.0

        c_eval = cleaned_al[:, list(channel_indices)] if channel_indices is not None else cleaned_al
        gt_eval = clean_gt_al[:, list(channel_indices)] if channel_indices is not None else clean_gt_al
        raw_eval = raw_bp_al[:, list(channel_indices)] if channel_indices is not None else raw_bp_al

        blink_rmse = float(np.sqrt(np.mean((c_eval[blink_mask] - gt_eval[blink_mask]) ** 2))) if np.any(blink_mask) else float("nan")
        fix_vs_raw_rmse = float(np.sqrt(np.mean((c_eval[fix_mask] - raw_eval[fix_mask]) ** 2))) if np.any(fix_mask) else float("nan")

        results.append(
            {
                "architecture": architecture,
                "t_pre_ms": pt.t_pre_ms,
                "t_post_ms": pt.t_post_ms,
                "taper_ms": pt.taper_ms,
                "delay_samples": d,
                "delay_ms": 1000.0 * d / fs,
                "blink_rmse_uv": blink_rmse,
                "post_blink_tail_rmse_uv": tail_rmse,
                "boundary_max_step_jump_uv": boundary_jump,
                "quiet_fixation_rmse_vs_raw_bp_uv": fix_vs_raw_rmse,
                "gate_update_duty_pct": 100.0 * float(np.mean(g_upd_al > 0)),
                "gate_subtract_duty_pct": 100.0 * float(np.mean(g_sub_al > 0.0)),
                "state_memory_bytes": model.state_memory_bytes(),
            }
        )
    return results
