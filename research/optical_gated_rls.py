"""Stateful Optical-Gated RLS (OG-RLS) and Comparative Real-Time Baselines.

Implements:
- ``SharedEEGFrontEnd``: causal stateful 50 Hz IIR notch + 0.5-45 Hz Butterworth bandpass.
- ``StatefulOpticalGatedRLS``: exact sample-by-sample Algorithm 1 with strict
  state freeze and exact 0.0% distortion passthrough when Gate(t) == 0.
- Four-way comparative baselines operating on identical front-end-conditioned input:
  1. ``RawControlBaseline``
  2. ``AlwaysOnRLSBaseline``
  3. ``VEOGLinearRegressionBaseline``
  4. ``OnlineSlidingWindowFastICA``
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


class SharedEEGFrontEnd:
    """Stateful causal 50 Hz IIR notch + 0.5-45 Hz Butterworth bandpass front-end.

    Applied identically before OG-RLS and all comparative baselines so every method
    receives the exact same conditioned observation stream ``raw(t)``.
    """

    def __init__(
        self,
        fs: float = 500.0,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        lowcut: float = 0.5,
        highcut: float = 45.0,
        bp_order: int = 4,
    ) -> None:
        if fs <= 0.0:
            raise ValueError(f"fs must be positive, got {fs}")
        nyq = 0.5 * fs
        if not (0.0 < lowcut < highcut < nyq):
            raise ValueError(f"Invalid bandpass [{lowcut}, {highcut}] for fs={fs}")

        self.fs = float(fs)
        self.notch_freq = float(notch_freq)
        self.notch_q = float(notch_q)
        self.lowcut = float(lowcut)
        self.highcut = float(highcut)
        self.bp_order = int(bp_order)

        b_notch, a_notch = iirnotch(w0=self.notch_freq, Q=self.notch_q, fs=self.fs)
        self._sos_notch = tf2sos(b_notch, a_notch)
        self._sos_bp = butter(
            self.bp_order,
            [self.lowcut, self.highcut],
            btype="bandpass",
            fs=self.fs,
            output="sos",
        )
        self._sos_combined = np.vstack([self._sos_notch, self._sos_bp])
        self._zi_template = sosfilt_zi(self._sos_combined)  # (n_sections, 2)
        self._zi: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear filter delay states."""
        self._zi = None

    def process(self, eeg: np.ndarray, *, reset: bool = False) -> np.ndarray:
        """Filter EEG chunk of shape (T, C) causally, preserving shape and dtype float64."""
        if reset:
            self.reset()

        x = np.asarray(eeg, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"eeg must be 2D (T, C), got shape {x.shape}")
        n_samples, n_channels = x.shape
        if n_samples == 0:
            return x.copy()

        # Sanitize any non-finite inputs causally before IIR recursion
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if self._zi is None or self._zi.shape[2] != n_channels:
            # Causal steady-state initialization using only sample t=0 (zero lookahead)
            self._zi = self._zi_template[:, :, np.newaxis] * x[0:1, :]

        y, self._zi = sosfilt(self._sos_combined, x, axis=0, zi=self._zi)
        return np.ascontiguousarray(y, dtype=np.float64)

    def condition_optical_reference(
        self,
        opt_ref: np.ndarray,
        *,
        include_raw: bool = True,
        include_bias: bool = True,
    ) -> np.ndarray:
        """Apply identical causal front-end phase conditioning to purely optical channels.

        Because ``raw(t) = H[eeg_clean](t) + H[ocular](t)`` passes through the causal
        IIR front-end ``H(z)``, augmenting the purely optical reference with ``H[r_opt](t)``
        matches the front-end phase/group delay causally with zero EEG leakage.
        Constant bias columns (if present at the end of ``opt_ref``) are excluded from
        bandpass filtering and re-appended cleanly when ``include_bias=True``.
        """
        r = np.asarray(opt_ref, dtype=np.float64)
        if r.ndim == 1:
            r = r[:, np.newaxis]
        if r.shape[0] == 0:
            return r.copy()

        # Detect any constant column (e.g. bias column of ones) so bandpass does not zero it
        stds = np.std(r, axis=0)
        dyn_cols = r[:, stds > 1e-12]
        if dyn_cols.shape[1] == 0:
            return r.copy()

        fe_opt = SharedEEGFrontEnd(
            fs=self.fs,
            notch_freq=self.notch_freq,
            notch_q=self.notch_q,
            lowcut=self.lowcut,
            highcut=self.highcut,
            bp_order=self.bp_order,
        )
        filtered = fe_opt.process(dyn_cols, reset=True)
        parts = [dyn_cols, filtered] if include_raw else [filtered]
        if include_bias:
            parts.append(np.ones((r.shape[0], 1), dtype=np.float64))
        return np.ascontiguousarray(np.hstack(parts), dtype=np.float64)


class StatefulOpticalGatedRLS:
    """Stateful Optical-Gated Recursive Least Squares (Algorithm 1).

    Invariants:
    - Reference ``r(t)`` is purely optical (dimension ``M``; zero EEG leakage).
    - ``lambda_factor`` strictly in ``[0.98, 0.999]``.
    - When ``Gate(t) == 0``: ``W`` and ``P`` are strictly frozen (bit-for-bit unchanged)
      and ``cleaned(t) = raw(t)`` verbatim (exact 0.0% distortion).
    - When ``Gate(t) == 1``: sample-by-sample RLS update with symmetry enforcement
      ``P = 0.5 * (P + P.T)`` and SPD eigenvalue floor guard.
    """

    def __init__(
        self,
        n_channels: int = 64,
        ref_dim: int = 4,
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
            raise ValueError(
                f"lambda_factor must be in [0.98, 0.999] per OG-RLS invariant, got {lambda_factor}"
            )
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
        self.frozen_steps: int = 0

    def reset(self) -> None:
        """Reset adaptive weights W(0) = 0 and inverse correlation P(0) = (1/eps) * I_M."""
        self.W.fill(0.0)
        self.P = (1.0 / self.eps) * np.eye(self.ref_dim, dtype=np.float64)
        self.active_updates = 0
        self.frozen_steps = 0

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return deep copies of persistent states (W, P)."""
        return self.W.copy(), self.P.copy()

    def _enforce_spd(self) -> None:
        """Project symmetric P onto the SPD cone [min_eig, max_p_diag] if drift occurs."""
        eigvals, eigvecs = np.linalg.eigh(self.P)
        if eigvals[0] < self.min_eig or eigvals[-1] > self.max_p_diag:
            clipped = np.clip(eigvals, self.min_eig, self.max_p_diag)
            self.P = (eigvecs * clipped) @ eigvecs.T
            self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        raw_sample: np.ndarray,
        opt_ref: np.ndarray,
        gate: int | bool,
    ) -> np.ndarray:
        """Process a single 64-channel EEG sample according to Algorithm 1.

        Parameters
        ----------
        raw_sample:
            1D array of shape (C,) representing conditioned EEG at sample t.
        opt_ref:
            1D array of shape (M,) representing purely optical reference r(t).
        gate:
            Binary gate in {0, 1}.

        Returns
        -------
        np.ndarray
            1D float64 cleaned EEG sample of shape (C,).
        """
        raw = np.asarray(raw_sample, dtype=np.float64)
        if raw.shape != (self.n_channels,):
            raise ValueError(f"Expected raw_sample shape ({self.n_channels},), got {raw.shape}")

        # Case 2: Cognitive Fixation (Gate(t) == 0) -> strict state freeze & exact passthrough
        if int(gate) == 0:
            self.frozen_steps += 1
            return raw.copy()

        # Case 1: Active Ocular Event (Gate(t) == 1) -> stateful RLS recursion
        r = np.asarray(opt_ref, dtype=np.float64)
        if r.shape != (self.ref_dim,):
            raise ValueError(f"Expected opt_ref shape ({self.ref_dim},), got {r.shape}")
        if not np.all(np.isfinite(r)):
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

        lam = self.lambda_factor
        u = self.P @ r
        denom = lam + float(np.dot(r, u))
        if not np.isfinite(denom) or denom < 1e-12:
            denom = 1e-12
        k = u / denom

        # e(t) = raw(t) - W^T(t-1) r(t)
        e = raw - (r @ self.W)
        # W(t) = W(t-1) + k(t) e^T(t)
        self.W += np.outer(k, e)
        # P(t) = (1/lambda) (P(t-1) - k(t) u^T(t))
        self.P = (self.P - np.outer(k, u)) / lam
        # Symmetry enforcement
        self.P = 0.5 * (self.P + self.P.T)

        self.active_updates += 1
        diag = np.diag(self.P)
        if (
            self.active_updates % self.spd_check_interval == 0
            or float(np.min(diag)) < self.min_eig
            or float(np.max(diag)) > self.max_p_diag
        ):
            self._enforce_spd()

        # A posteriori cleaned output: cleaned(t) = raw(t) - W^T(t) r(t)
        cleaned = raw - (r @ self.W)
        return cleaned

    def process(
        self,
        eeg: np.ndarray,
        opt_ref: np.ndarray,
        gate: np.ndarray,
    ) -> np.ndarray:
        """Process a continuous EEG segment (T, C) sample-by-sample using Algorithm 1."""
        x = np.asarray(eeg, dtype=np.float64)
        r_mat = np.asarray(opt_ref, dtype=np.float64)
        g_vec = np.asarray(gate).reshape(-1)

        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected eeg shape (T, {self.n_channels}), got {x.shape}")
        n_samples = x.shape[0]
        if r_mat.ndim == 1:
            r_mat = r_mat[:, np.newaxis]
        if r_mat.shape != (n_samples, self.ref_dim):
            raise ValueError(f"Expected opt_ref shape ({n_samples}, {self.ref_dim}), got {r_mat.shape}")
        if g_vec.shape != (n_samples,):
            raise ValueError(f"Expected gate shape ({n_samples},), got {g_vec.shape}")

        if not np.all(np.isfinite(r_mat)):
            r_mat = np.nan_to_num(r_mat, nan=0.0, posinf=0.0, neginf=0.0)

        out = np.empty((n_samples, self.n_channels), dtype=np.float64)
        lam = self.lambda_factor
        min_eig = self.min_eig
        max_p_diag = self.max_p_diag
        spd_interval = self.spd_check_interval

        W = self.W
        P = self.P
        active_updates = self.active_updates
        frozen_steps = self.frozen_steps

        for t in range(n_samples):
            if g_vec[t] == 0:
                out[t] = x[t]
                frozen_steps += 1
                continue

            raw_t = x[t]
            r_t = r_mat[t]
            u = P @ r_t
            denom = lam + float(np.dot(r_t, u))
            if not np.isfinite(denom) or denom < 1e-12:
                denom = 1e-12
            k = u / denom

            e = raw_t - (r_t @ W)
            W += np.outer(k, e)
            P = (P - np.outer(k, u)) / lam
            P = 0.5 * (P + P.T)

            active_updates += 1
            if (
                active_updates % spd_interval == 0
                or float(P.diagonal().min()) < min_eig
                or float(P.diagonal().max()) > max_p_diag
            ):
                eigvals, eigvecs = np.linalg.eigh(P)
                if eigvals[0] < min_eig or eigvals[-1] > max_p_diag:
                    clipped = np.clip(eigvals, min_eig, max_p_diag)
                    P = (eigvecs * clipped) @ eigvecs.T
                    P = 0.5 * (P + P.T)

            out[t] = raw_t - (r_t @ W)

        self.W = W
        self.P = P
        self.active_updates = active_updates
        self.frozen_steps = frozen_steps
        return out


class RawControlBaseline:
    """Baseline 1: Passthrough control after shared notch + bandpass front-end."""

    def process(self, eeg: np.ndarray) -> np.ndarray:
        x = np.asarray(eeg, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D eeg array (T, C), got {x.shape}")
        return np.ascontiguousarray(x, dtype=np.float64).copy()


class AlwaysOnRLSBaseline:
    """Baseline 2a: Un-gated RLS active at every sample (Gate(t) == 1 everywhere).

    Supports either a purely optical reference ``opt_ref`` or a frontal vEOG proxy
    extracted from prefrontal EEG channels when ``opt_ref`` is not supplied.
    """

    def __init__(
        self,
        n_channels: int = 64,
        ref_dim: int = 4,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        veog_frontal_indices: Sequence[int] = (0, 1),
        veog_posterior_indices: Sequence[int] = (58, 60),
    ) -> None:
        self.n_channels = int(n_channels)
        self.ref_dim = int(ref_dim)
        self.lambda_factor = float(lambda_factor)
        self.eps = float(eps)
        self.veog_frontal_indices = tuple(int(i) for i in veog_frontal_indices)
        self.veog_posterior_indices = tuple(int(i) for i in veog_posterior_indices)
        self._rls = StatefulOpticalGatedRLS(
            n_channels=self.n_channels,
            ref_dim=self.ref_dim,
            lambda_factor=self.lambda_factor,
            eps=self.eps,
        )

    def reset(self) -> None:
        self._rls.reset()

    def _extract_veog_proxy(self, eeg: np.ndarray) -> np.ndarray:
        n_samples, n_ch = eeg.shape
        f_idx = [i for i in self.veog_frontal_indices if 0 <= i < n_ch] or [0]
        p_idx = [i for i in self.veog_posterior_indices if 0 <= i < n_ch] or [n_ch - 1]
        v_sig = np.mean(eeg[:, f_idx], axis=1) - np.mean(eeg[:, p_idx], axis=1)
        h_sig = (eeg[:, f_idx[0]] - eeg[:, f_idx[-1]]) if len(f_idx) >= 2 else np.zeros(n_samples)
        bias = np.ones(n_samples, dtype=np.float64)
        ref = np.column_stack([v_sig, h_sig, bias])
        if ref.shape[1] != self.ref_dim:
            self.ref_dim = ref.shape[1]
            self._rls = StatefulOpticalGatedRLS(
                n_channels=self.n_channels,
                ref_dim=self.ref_dim,
                lambda_factor=self.lambda_factor,
                eps=self.eps,
            )
        return ref

    def process(self, eeg: np.ndarray, opt_ref: Optional[np.ndarray] = None) -> np.ndarray:
        x = np.asarray(eeg, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected eeg shape (T, {self.n_channels}), got {x.shape}")
        if opt_ref is None:
            ref = self._extract_veog_proxy(x)
        else:
            ref = np.asarray(opt_ref, dtype=np.float64)
            if ref.ndim == 1:
                ref = ref[:, np.newaxis]
            if ref.shape[1] != self.ref_dim:
                self.ref_dim = ref.shape[1]
                self._rls = StatefulOpticalGatedRLS(
                    n_channels=self.n_channels,
                    ref_dim=self.ref_dim,
                    lambda_factor=self.lambda_factor,
                    eps=self.eps,
                )
        ones_gate = np.ones(x.shape[0], dtype=np.int8)
        return self._rls.process(x, ref, ones_gate)


class VEOGLinearRegressionBaseline:
    """Baseline 2b: Frontal vEOG linear regression (Croft & Barry 2000).

    Regresses every EEG channel against a bipolar frontal vEOG/hEOG proxy constructed
    from prefrontal electrodes (plus optional hEOG difference), illustrating classic
    bidirectional cortical leakage during fixation epochs.
    """

    def __init__(
        self,
        frontal_indices: Sequence[int] = (0, 1),
        posterior_indices: Sequence[int] = (58, 60),
        ridge_alpha: float = 1e-3,
        causal_window_samples: Optional[int] = None,
    ) -> None:
        self.frontal_indices = tuple(int(i) for i in frontal_indices)
        self.posterior_indices = tuple(int(i) for i in posterior_indices)
        self.ridge_alpha = float(ridge_alpha)
        self.causal_window_samples = causal_window_samples

    def _build_eog_matrix(self, eeg: np.ndarray) -> np.ndarray:
        n_samples, n_ch = eeg.shape
        f_idx = [i for i in self.frontal_indices if 0 <= i < n_ch] or [0]
        p_idx = [i for i in self.posterior_indices if 0 <= i < n_ch] or [n_ch - 1]
        veog = np.mean(eeg[:, f_idx], axis=1) - 0.5 * np.mean(eeg[:, p_idx], axis=1)
        if len(f_idx) >= 2:
            heog = eeg[:, f_idx[0]] - eeg[:, f_idx[-1]]
            return np.column_stack([veog, heog, np.ones(n_samples, dtype=np.float64)])
        return np.column_stack([veog, np.ones(n_samples, dtype=np.float64)])

    def process(self, eeg: np.ndarray, veog_ref: Optional[np.ndarray] = None) -> np.ndarray:
        x = np.asarray(eeg, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D eeg array (T, C), got {x.shape}")
        n_samples, _ = x.shape
        if n_samples == 0:
            return x.copy()

        r = self._build_eog_matrix(x) if veog_ref is None else np.asarray(veog_ref, dtype=np.float64)
        if r.ndim == 1:
            r = np.column_stack([r, np.ones(n_samples, dtype=np.float64)])

        m_dim = r.shape[1]
        reg = self.ridge_alpha * np.eye(m_dim, dtype=np.float64)

        if self.causal_window_samples is None or self.causal_window_samples >= n_samples:
            # Global ridge regression: B = (R^T R + alpha I)^{-1} R^T X
            gram = r.T @ r + reg
            beta = np.linalg.solve(gram, r.T @ x)
            return np.ascontiguousarray(x - r @ beta, dtype=np.float64)

        # Causal sliding-window regression in chunks of step = window // 4
        win = max(64, int(self.causal_window_samples))
        step = max(32, win // 4)
        out = x.copy()
        first_end = min(win, n_samples)
        gram = r[:first_end].T @ r[:first_end] + reg
        beta = np.linalg.solve(gram, r[:first_end].T @ x[:first_end])
        out[:first_end] = x[:first_end] - r[:first_end] @ beta

        t_end = first_end
        while t_end < n_samples:
            next_end = min(n_samples, t_end + step)
            start = max(0, next_end - win)
            r_win = r[start:next_end]
            x_win = x[start:next_end]
            gram = r_win.T @ r_win + reg
            beta = np.linalg.solve(gram, r_win.T @ x_win)
            out[t_end:next_end] = x[t_end:next_end] - r[t_end:next_end] @ beta
            t_end = next_end

        return np.ascontiguousarray(out, dtype=np.float64)


class OnlineSlidingWindowFastICA:
    """Baseline 3: Causal sliding-window FastICA with automated frontal ocular rejection.

    Operates strictly on causal windows ``[t_end - window_samples, t_end]`` using
    deterministic ``random_state``, PCA subspace projection for Pi 5 real-time
    feasibility on 64 channels, automated frontal-spatial + kurtosis ocular IC
    identification, and strict NaN-free fallback if convergence issues arise.
    """

    def __init__(
        self,
        fs: float = 500.0,
        window_sec: float = 4.0,
        step_sec: float = 1.0,
        n_components: int = 16,
        frontal_indices: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
        posterior_indices: Sequence[int] = (48, 53, 54, 55, 56, 57, 58, 59, 60),
        frontal_ratio_threshold: float = 1.6,
        kurtosis_threshold: float = 3.5,
        max_remove: int = 2,
        random_state: int = 42,
        max_iter: int = 200,
        tol: float = 1e-3,
    ) -> None:
        self.fs = float(fs)
        self.window_samples = max(64, int(round(window_sec * fs)))
        self.step_samples = max(16, int(round(step_sec * fs)))
        self.n_components = int(n_components)
        self.frontal_indices = tuple(int(i) for i in frontal_indices)
        self.posterior_indices = tuple(int(i) for i in posterior_indices)
        self.frontal_ratio_threshold = float(frontal_ratio_threshold)
        self.kurtosis_threshold = float(kurtosis_threshold)
        self.max_remove = int(max_remove)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fallback_count: int = 0

    def _clean_window(
        self,
        window: np.ndarray,
        opt_gate_window: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply PCA-reduced FastICA on a single (W, C) window with NaN-free fallback."""
        w_len, n_ch = window.shape
        if w_len < 32 or n_ch < 2:
            return window.copy()

        mean = np.mean(window, axis=0, keepdims=True)
        centered = window - mean
        if float(np.max(np.abs(centered))) < 1e-12:
            return window.copy()

        # PCA projection to keep 64-ch FastICA numerically well-conditioned & fast on ARM64
        k_comp = min(self.n_components, n_ch, w_len - 1)
        try:
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            rank = int(np.sum(s > 1e-10 * max(1.0, float(s[0]))))
            k_eff = min(k_comp, rank)
            if k_eff < 2:
                return window.copy()

            v_k = vt[:k_eff]  # (k_eff, C)
            scores = centered @ v_k.T  # (W, k_eff)
            residual = centered - scores @ v_k  # Orthogonal complement preserved verbatim

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                ica = FastICA(
                    n_components=k_eff,
                    random_state=self.random_state,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    whiten="unit-variance",
                )
                sources = ica.fit_transform(scores)  # (W, k_eff)
                mixing_pca = ica.mixing_  # (k_eff, k_eff)

            if not (np.all(np.isfinite(sources)) and np.all(np.isfinite(mixing_pca))):
                self.fallback_count += 1
                return window.copy()

            # Map mixing columns back into sensor space: A_sensor = V_k^T @ mixing_pca -> (C, k_eff)
            mixing_sensor = v_k.T @ mixing_pca

            f_idx = [i for i in self.frontal_indices if 0 <= i < n_ch] or [0]
            p_idx = [i for i in self.posterior_indices if 0 <= i < n_ch] or [n_ch - 1]

            # Score each component for ocular topography + impulsive blink kurtosis
            candidates = []
            for ic in range(k_eff):
                col = np.abs(mixing_sensor[:, ic])
                frontal_load = float(np.mean(col[f_idx]))
                posterior_load = float(np.mean(col[p_idx])) + 1e-9
                spatial_ratio = frontal_load / posterior_load

                src = sources[:, ic]
                std = float(np.std(src))
                if std < 1e-12:
                    continue
                z = (src - float(np.mean(src))) / std
                excess_kurt = float(np.mean(z**4) - 3.0)

                gate_corr = 0.0
                if opt_gate_window is not None and float(np.std(opt_gate_window)) > 1e-9:
                    c_val = np.corrcoef(np.abs(z), opt_gate_window.astype(np.float64))[0, 1]
                    if np.isfinite(c_val):
                        gate_corr = abs(float(c_val))

                # Select ocular component via frontal spatial dominance + kurtosis (or strong frontal topography)
                is_ocular = (
                    (spatial_ratio >= self.frontal_ratio_threshold and excess_kurt >= self.kurtosis_threshold)
                    or (spatial_ratio >= 2.2 * self.frontal_ratio_threshold and excess_kurt >= 1.0)
                    or (spatial_ratio >= self.frontal_ratio_threshold and gate_corr >= 0.35)
                )
                if is_ocular:
                    score = spatial_ratio * (1.0 + max(0.0, excess_kurt) / 5.0 + gate_corr)
                    candidates.append((score, ic))

            if not candidates:
                return window.copy()

            candidates.sort(key=lambda item: item[0], reverse=True)
            to_remove = [ic for _, ic in candidates[: self.max_remove]]

            clean_sources = sources.copy()
            clean_sources[:, to_remove] = 0.0
            clean_scores = clean_sources @ mixing_pca.T
            cleaned = clean_scores @ v_k + residual + mean

            if not np.all(np.isfinite(cleaned)):
                self.fallback_count += 1
                return window.copy()
            return cleaned
        except Exception:
            self.fallback_count += 1
            return window.copy()

    def process(
        self,
        eeg: np.ndarray,
        opt_gate: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Process (T, C) EEG causally using sliding windows, preserving exact shape & timestamps."""
        x = np.asarray(eeg, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D eeg array (T, C), got {x.shape}")
        n_samples, _ = x.shape
        if n_samples == 0:
            return x.copy()

        self.fallback_count = 0
        g_vec = np.asarray(opt_gate).reshape(-1) if opt_gate is not None else None
        out = x.copy()

        win = min(self.window_samples, n_samples)
        step = min(self.step_samples, win)

        # Initial causal window [0 : win]
        g_win = g_vec[:win] if g_vec is not None else None
        out[:win] = self._clean_window(x[:win], g_win)

        t_end = win
        while t_end < n_samples:
            next_end = min(n_samples, t_end + step)
            start = max(0, next_end - win)
            g_win = g_vec[start:next_end] if g_vec is not None else None
            cleaned_win = self._clean_window(x[start:next_end], g_win)
            write_len = next_end - t_end
            out[t_end:next_end] = cleaned_win[-write_len:]
            t_end = next_end

        return np.ascontiguousarray(out, dtype=np.float64)
