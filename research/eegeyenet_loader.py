"""Open-access EEGEyeNet downloader, parser, and provenance verifier.

Official provenance:
- OSF Project ``ktv7m`` (Kastrati et al., 2021, NeurIPS Datasets & Benchmarks):
  ``https://api.osf.io/v2/nodes/ktv7m/``
- Official EEGEyeNet data repository linked directly from the OSF ``ktv7m`` Home wiki
  (``hcdyp``): ``https://drive.google.com/drive/folders/1iHpnEE6kalLGHaw2Hd8EwJMdVE0K7rk7``
  Specifically, ``processing_speed_data/synchronised_min`` (folder ID
  ``1Y4_qmcHq-rU2Lm6p-MnRog1IU2EWO1qj``) provides minimally preprocessed simultaneous
  500 Hz 129-channel EGI HydroCel EEG + 500 Hz EyeLink optical eye tracking with intact
  natural ocular blinks and EyeLink blink/saccade/fixation event annotations.

All downloaded raw files live strictly under ``data/eegeyenet/`` (gitignored).
"""

from __future__ import annotations

import gc
import hashlib
import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import requests
import scipy.io

from research.multimodal_sync import build_optical_reference
from research.semi_synthetic_benchmark import MONTAGE_64_10_10

OSF_PROJECT_ID = "ktv7m"
OSF_API_FILES_URL = f"https://api.osf.io/v2/nodes/{OSF_PROJECT_ID}/files/osfstorage/"
OSF_API_WIKIS_URL = f"https://api.osf.io/v2/nodes/{OSF_PROJECT_ID}/wikis/"
OFFICIAL_GDRIVE_ROOT_FOLDER_ID = "1iHpnEE6kalLGHaw2Hd8EwJMdVE0K7rk7"
PROCESSING_SPEED_SYNC_MIN_FOLDER_ID = "1Y4_qmcHq-rU2Lm6p-MnRog1IU2EWO1qj"

# Documented 1-to-1 mapping from EGI HydroCel 129 (0-based indices 0..128: E1..E128, Cz)
# to the canonical 64-channel 10-10 montage (MONTAGE_64_10_10), derived via 3D unit-sphere
# matching on EEGEyeNet sEEG.chanlocs coordinates (Fp1=E22, Fp2=E9, Fpz=E15, AFz=E16,
# Fz=E11, FCz=E6, Cz=Cz, Pz=E62, O1=E70, Oz=E75, O2=E83).
EGI129_TO_64_INDICES: Tuple[int, ...] = (
    21, 8, 14,
    25, 22, 15, 2, 1,
    32, 26, 23, 11, 10, 4, 123, 122, 121,
    38, 33, 28, 12, 5, 111, 110, 115, 114,
    39, 40, 35, 29, 128, 104, 103, 102, 108,
    44, 45, 41, 53, 54, 78, 92, 101, 107,
    49, 50, 59, 66, 61, 76, 84, 96, 100,
    64, 58, 65, 71, 83, 90, 89,
    69, 74, 82, 73,
)

assert len(EGI129_TO_64_INDICES) == 64
assert len(set(EGI129_TO_64_INDICES)) == 64


@dataclass(frozen=True)
class EEGEyeNetRecording:
    """Parsed simultaneous 500 Hz 64-channel EEG and optical eye-tracking recording."""

    subject_id: str
    filename: str
    eeg: np.ndarray  # (T, 64) float64, uV
    opt_ref: np.ndarray  # (T, 4) float64, strictly optical [gaze_x_norm, gaze_y_norm, blink_proxy, 1.0]
    gaze_x: np.ndarray  # (T,) float64, raw optical gaze X (px)
    gaze_y: np.ndarray  # (T,) float64, raw optical gaze Y (px)
    pupil_area: np.ndarray  # (T,) float64, raw optical pupil area
    blink_proxy: np.ndarray  # (T,) float64 in [0, 1], strictly optical eyelid-closure proxy
    gate_raw: np.ndarray  # (T,) int8 in {0, 1}, strictly optical blink/pupil-dropout gate
    eyelink_blink_mask: np.ndarray  # (T,) int8 in {0, 1}, EyeLink event-annotated blinks
    blink_events: List[Tuple[int, int]]  # (start_sample, end_sample) in trimmed recording coordinates
    fs: float
    channel_names: Tuple[str, ...]
    egi_source_indices: Tuple[int, ...]
    metadata: Dict[str, object]


@dataclass(frozen=True)
class RemoteCatalogEntry:
    """Remote EEGEyeNet recording metadata discovered prior to download."""

    subject_id: str
    filename: str
    file_id: str
    download_url: str
    size_bytes: int
    paradigm: str = "processing_speed_synchronised_min"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming 64 KB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_osf_ktv7m_root(timeout: float = 30.0) -> Dict[str, object]:
    """Query OSF project ktv7m API and wiki to verify official EEGEyeNet links."""
    files_resp = requests.get(OSF_API_FILES_URL, timeout=timeout)
    files_resp.raise_for_status()
    osf_files = [
        {
            "name": item["attributes"]["name"],
            "kind": item["attributes"]["kind"],
            "size_bytes": int(item["attributes"].get("size") or 0),
            "id": item["id"],
        }
        for item in files_resp.json().get("data", [])
    ]

    wiki_text = ""
    gdrive_url = f"https://drive.google.com/drive/folders/{OFFICIAL_GDRIVE_ROOT_FOLDER_ID}"
    wikis_resp = requests.get(OSF_API_WIKIS_URL, timeout=timeout)
    if wikis_resp.ok:
        for w in wikis_resp.json().get("data", []):
            dl = w.get("links", {}).get("download")
            if dl:
                wr = requests.get(dl, timeout=timeout)
                if wr.ok:
                    wiki_text = wr.text.strip()
                    m = re.search(r"https://drive\.google\.com/drive/folders/[A-Za-z0-9_-]+", wiki_text)
                    if m:
                        gdrive_url = m.group(0)
                    break

    return {
        "osf_project_id": OSF_PROJECT_ID,
        "osf_api_url": OSF_API_FILES_URL,
        "osf_files": osf_files,
        "wiki_note": wiki_text,
        "official_mirror_url": gdrive_url,
    }


def _list_gdrive_folder(folder_id: str, timeout: float = 30.0) -> List[Tuple[str, str, str]]:
    """List public Google Drive folder entries as (entry_id, name, kind)."""
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    text = resp.text
    entries = re.findall(
        r'id="entry-([A-Za-z0-9_-]+)".*?class="flip-entry-title">([^<]+)<',
        text,
        flags=re.S,
    )
    results: List[Tuple[str, str, str]] = []
    for fid, title in entries:
        is_folder = f"/folders/{fid}" in text
        results.append((fid, html.unescape(title), "folder" if is_folder else "file"))
    return results


def discover_processing_speed_catalog(
    max_subjects: int = 25,
    folder_id: str = PROCESSING_SPEED_SYNC_MIN_FOLDER_ID,
    timeout: float = 30.0,
) -> List[RemoteCatalogEntry]:
    """Inspect EEGEyeNet processing_speed_data/synchronised_min and check sizes before download."""
    subject_folders = [
        (fid, name)
        for fid, name, kind in _list_gdrive_folder(folder_id, timeout=timeout)
        if kind == "folder"
    ]
    subject_folders.sort(key=lambda item: item[1])

    catalog: List[RemoteCatalogEntry] = []
    sess = requests.Session()
    for subj_fid, subj_id in subject_folders:
        if len(catalog) >= max_subjects:
            break
        files = [
            (ffid, fname)
            for ffid, fname, fkind in _list_gdrive_folder(subj_fid, timeout=timeout)
            if fkind == "file" and fname.lower().endswith(".mat")
        ]
        if not files:
            continue
        ffid, fname = sorted(files, key=lambda x: x[1])[0]
        dl_url = f"https://drive.usercontent.google.com/download?id={ffid}&export=download&confirm=t"
        r = sess.get(dl_url, stream=True, timeout=timeout)
        try:
            r.raise_for_status()
            size_bytes = int(r.headers.get("Content-Length", 0))
            ct = r.headers.get("Content-Type", "").lower()
            if "text/html" in ct or size_bytes <= 0:
                continue
        finally:
            r.close()

        catalog.append(
            RemoteCatalogEntry(
                subject_id=subj_id,
                filename=fname,
                file_id=ffid,
                download_url=dl_url,
                size_bytes=size_bytes,
            )
        )
    return catalog


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_size_bytes: Optional[int] = None,
    timeout: float = 120.0,
    chunk_size: int = 262144,
) -> Path:
    """Download a remote file with resume support and atomic rename on completion."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file():
        actual_size = dest_path.stat().st_size
        if expected_size_bytes is None or actual_size == expected_size_bytes:
            return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing = part_path.stat().st_size if part_path.is_file() else 0
    headers: Dict[str, str] = {}
    mode = "wb"
    if existing > 0 and (expected_size_bytes is None or existing < expected_size_bytes):
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code == 416:
            # Range already satisfied
            if part_path.is_file():
                part_path.replace(dest_path)
                return dest_path
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "").lower()
        if "text/html" in ct:
            raise RuntimeError(f"Unexpected HTML response instead of binary payload for {url}")
        if resp.status_code == 200 and mode == "ab":
            # Server ignored Range header; restart cleanly
            mode = "wb"
        with part_path.open(mode) as handle:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)

    final_size = part_path.stat().st_size
    if expected_size_bytes is not None and final_size != expected_size_bytes:
        raise IOError(
            f"Incomplete download for {dest_path.name}: expected {expected_size_bytes} B, got {final_size} B"
        )
    part_path.replace(dest_path)
    return dest_path


def _find_optical_channel_indices(labels: Sequence[str]) -> Dict[str, Optional[int]]:
    """Locate TIME, GAZE-X, GAZE-Y, and pupil AREA channel indices in EEGEyeNet chanlocs."""
    norm = [str(lbl).strip().upper() for lbl in labels]
    out: Dict[str, Optional[int]] = {
        "time": None,
        "gaze_x": None,
        "gaze_y": None,
        "pupil_area": None,
        "eye": None,
    }
    for i, lbl in enumerate(norm):
        if lbl == "TIME" and out["time"] is None:
            out["time"] = i
        elif lbl in ("L-GAZE-X", "R-GAZE-X", "GAZE-X") and out["gaze_x"] is None:
            out["gaze_x"] = i
            out["eye"] = 0 if lbl.startswith("L-") else 1
        elif lbl in ("L-GAZE-Y", "R-GAZE-Y", "GAZE-Y") and out["gaze_y"] is None:
            out["gaze_y"] = i
        elif lbl in ("L-AREA", "R-AREA", "AREA", "L-PUPIL", "R-PUPIL") and out["pupil_area"] is None:
            out["pupil_area"] = i
    return out


def _extract_eyelink_blinks(events_obj: object, n_total: int) -> List[Tuple[int, int]]:
    """Parse EyeLink L_blink/R_blink intervals as 0-based [start, end) sample indices."""
    if events_obj is None:
        return []
    events_list = np.atleast_1d(events_obj).tolist()
    blinks: List[Tuple[int, int]] = []
    for ev in events_list:
        ev_type = str(getattr(ev, "type", "")).strip().lower()
        if "blink" not in ev_type:
            continue
        try:
            # MATLAB/EEGLAB latency is 1-based sample index
            lat = int(round(float(getattr(ev, "latency")))) - 1
            dur = max(1, int(round(float(getattr(ev, "duration", 1)))))
        except (TypeError, ValueError, AttributeError):
            continue
        start = max(0, min(n_total - 1, lat))
        end = max(start + 1, min(n_total, lat + dur))
        blinks.append((start, end))
    blinks.sort()
    return blinks


def _normalize_optical_channel(sig: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Robustly normalize an optical gaze coordinate strictly from valid samples."""
    arr = np.asarray(sig, dtype=np.float64)
    finite_valid = valid_mask & np.isfinite(arr)
    if not np.any(finite_valid):
        return np.zeros_like(arr, dtype=np.float64)
    med = float(np.median(arr[finite_valid]))
    q75, q25 = np.percentile(arr[finite_valid], [75, 25])
    scale = float(q75 - q25)
    if scale < 1e-6:
        scale = float(np.std(arr[finite_valid]))
    if scale < 1e-6:
        scale = 1.0

    # Replace invalid/dropout samples causally using last valid value before scaling
    held = np.empty_like(arr, dtype=np.float64)
    last_val = med
    for i in range(arr.size):
        if finite_valid[i]:
            last_val = float(arr[i])
        held[i] = last_val
    return np.clip((held - med) / scale, -10.0, 10.0)


def _compute_optical_blink_proxy_and_gate(
    pupil_area: np.ndarray,
    gaze_x: np.ndarray,
    gaze_y: np.ndarray,
    eyelink_blinks: Sequence[Tuple[int, int]],
    fs: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive purely optical blink proxy and raw binary gate with zero EEG leakage.

    During natural human blinks on EyeLink 500 Hz recordings, eyelid closure drives
    pupil area rapidly to 0 (optical dropout) with brief partial-occlusion ramps on
    either side. Both ``blink_proxy`` and ``gate_raw`` are computed strictly from the
    optical eye-tracker channels (``pupil_area``, ``gaze_x``, ``gaze_y``).
    """
    n_samples = pupil_area.size
    valid_pupil = np.isfinite(pupil_area) & (pupil_area > 0.0)
    valid_gaze = (
        np.isfinite(gaze_x)
        & np.isfinite(gaze_y)
        & ((np.abs(gaze_x) > 0.0) | (np.abs(gaze_y) > 0.0))
    )
    optical_dropout = (~valid_pupil) | (~valid_gaze)

    if np.any(valid_pupil):
        baseline_pupil = float(np.median(pupil_area[valid_pupil]))
        low_thresh = 0.35 * baseline_pupil
        p_clean = np.where(valid_pupil, pupil_area, 0.0)
        blink_proxy = np.clip((baseline_pupil - p_clean) / max(baseline_pupil, 1e-6), 0.0, 1.0)
        partial_occlusion = valid_pupil & (pupil_area < low_thresh)
    else:
        blink_proxy = np.zeros(n_samples, dtype=np.float64)
        partial_occlusion = np.zeros(n_samples, dtype=bool)

    # Strictly optical binary gate: pupil/gaze dropout or severe optical occlusion (<35% baseline pupil)
    gate_raw = (optical_dropout | partial_occlusion).astype(np.int8)

    # EyeLink event-annotated blink mask (derived by EyeLink's optical parser, stored in sEEG.event)
    el_mask = np.zeros(n_samples, dtype=np.int8)
    for b0, b1 in eyelink_blinks:
        if 0 <= b0 < b1 <= n_samples:
            el_mask[b0:b1] = 1

    # Also smooth optical blink proxy slightly (20 ms causal/moving average) to reflect eyelid closure envelope
    smooth_len = max(1, int(round(0.020 * fs)))
    if smooth_len > 1 and n_samples >= smooth_len:
        kernel = np.ones(smooth_len, dtype=np.float64) / float(smooth_len)
        # Strictly causal boxcar smoothing: convolve and take causal prefix [:n_samples]
        blink_proxy = np.convolve(blink_proxy, kernel, mode="full")[:n_samples]

    return blink_proxy, gate_raw, el_mask


def _load_eegeyenet_mat_v5(path: Path) -> Tuple[np.ndarray, List[str], float, List[Tuple[int, int]]]:
    """Load MATLAB v5 EEGLAB sEEG .mat file."""
    mat = scipy.io.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    if "sEEG" not in mat:
        raise ValueError(f"Missing 'sEEG' struct in {path.name}; found keys: {list(mat.keys())}")
    seeg = mat["sEEG"]
    data = np.asarray(seeg.data, dtype=np.float64)  # (nbchan, pnts)
    fs = float(seeg.srate)
    chanlocs = np.atleast_1d(seeg.chanlocs)
    labels = [str(getattr(c, "labels", f"CH{i}")) for i, c in enumerate(chanlocs)]
    blinks = _extract_eyelink_blinks(getattr(seeg, "event", None), data.shape[1])
    del mat, seeg
    return data, labels, fs, blinks


def _load_eegeyenet_hdf5(path: Path) -> Tuple[np.ndarray, List[str], float, List[Tuple[int, int]]]:
    """Load MATLAB v7.3 (HDF5) EEGEyeNet .mat file."""
    with h5py.File(str(path), "r") as h5:
        root = h5["sEEG"] if "sEEG" in h5 else h5
        raw = np.asarray(root["data"], dtype=np.float64)
        # HDF5 MATLAB arrays are stored transposed (pnts, nbchan)
        data = raw.T if raw.shape[0] > raw.shape[1] else raw
        fs = float(np.asarray(root["srate"]).reshape(-1)[0]) if "srate" in root else 500.0
        labels = [f"CH{i}" for i in range(data.shape[0])]
        return data, labels, fs, []


def _load_eegeyenet_npz(path: Path) -> Tuple[np.ndarray, List[str], float, List[Tuple[int, int]]]:
    """Load .npz EEGEyeNet file format (channels x samples or samples x channels)."""
    with np.load(str(path), allow_pickle=False) as z:
        eeg_key = "EEG" if "EEG" in z else ("eeg" if "eeg" in z else list(z.keys())[0])
        arr = np.asarray(z[eeg_key], dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        data = arr.T if arr.shape[0] > arr.shape[1] else arr
        fs = float(z["fs"]) if "fs" in z else 500.0
        labels = [f"CH{i}" for i in range(data.shape[0])]
        return data, labels, fs, []


def load_eegeyenet_recording(
    path: Path | str,
    *,
    trim_to_valid_et_span: bool = True,
    max_duration_sec: Optional[float] = None,
) -> EEGEyeNetRecording:
    """Parse a real local EEGEyeNet recording (.mat v5, .mat v7.3 HDF5, or .npz).

    Extracts 64 mapped 10-10 EEG channels at 500 Hz alongside synchronized 500 Hz
    strictly optical eye-tracking telemetry (gaze X, gaze Y, pupil area, optical
    blink proxy, and binary optical blink/dropout gate).
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"EEGEyeNet file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".npz":
        data, labels, fs, blinks = _load_eegeyenet_npz(file_path)
    elif suffix == ".mat":
        if h5py.is_hdf5(str(file_path)):
            data, labels, fs, blinks = _load_eegeyenet_hdf5(file_path)
        else:
            data, labels, fs, blinks = _load_eegeyenet_mat_v5(file_path)
    else:
        raise ValueError(f"Unsupported EEGEyeNet file extension: {file_path.suffix}")

    n_ch_total, n_pnts = data.shape
    opt_idx = _find_optical_channel_indices(labels)
    if opt_idx["gaze_x"] is None or opt_idx["gaze_y"] is None or opt_idx["pupil_area"] is None:
        raise ValueError(
            f"Could not locate optical eye-tracking channels in {file_path.name}; found {opt_idx}"
        )

    # Determine valid synchronized EEG+ET span using EyeLink TIME channel (> 0)
    s0, s1 = 0, n_pnts
    if trim_to_valid_et_span and opt_idx["time"] is not None:
        time_vec = data[opt_idx["time"]]
        valid_t = np.nonzero(np.isfinite(time_vec) & (time_vec > 0.0))[0]
        if valid_t.size > 0:
            s0 = int(valid_t[0])
            s1 = int(valid_t[-1]) + 1

    if max_duration_sec is not None:
        max_samples = int(round(max_duration_sec * fs))
        s1 = min(s1, s0 + max_samples)

    # Extract 64 EEG channels using documented EGI-129 -> 10-10 mapping
    if n_ch_total >= 129:
        src_indices = EGI129_TO_64_INDICES
        ch_names = MONTAGE_64_10_10
    else:
        n_eeg_avail = min(64, opt_idx["time"] or n_ch_total)
        src_indices = tuple(range(n_eeg_avail))
        ch_names = MONTAGE_64_10_10[:n_eeg_avail]

    eeg_64 = np.ascontiguousarray(data[list(src_indices), s0:s1].T, dtype=np.float64)
    gaze_x = np.ascontiguousarray(data[opt_idx["gaze_x"], s0:s1], dtype=np.float64)
    gaze_y = np.ascontiguousarray(data[opt_idx["gaze_y"], s0:s1], dtype=np.float64)
    pupil_area = np.ascontiguousarray(data[opt_idx["pupil_area"], s0:s1], dtype=np.float64)

    # Shift EyeLink blink intervals into trimmed coordinates
    trimmed_blinks: List[Tuple[int, int]] = []
    span_len = s1 - s0
    for b0, b1 in blinks:
        tb0 = max(0, b0 - s0)
        tb1 = min(span_len, b1 - s0)
        if tb1 > tb0:
            trimmed_blinks.append((tb0, tb1))

    blink_proxy, gate_raw, el_mask = _compute_optical_blink_proxy_and_gate(
        pupil_area=pupil_area,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        eyelink_blinks=trimmed_blinks,
        fs=fs,
    )

    valid_opt = (pupil_area > 0.0) & np.isfinite(pupil_area)
    gx_norm = _normalize_optical_channel(gaze_x, valid_opt)
    gy_norm = _normalize_optical_channel(gaze_y, valid_opt)

    opt_ref = build_optical_reference(
        gaze_x=gx_norm,
        gaze_y=gy_norm,
        blink_proxy=blink_proxy,
        pupil_size=None,
        include_bias=True,
    )

    # Subject ID from filename prefix (e.g., AA7_WI2_EEG.mat -> AA7)
    subject_id = file_path.stem.split("_")[0]

    del data
    gc.collect()

    metadata: Dict[str, object] = {
        "source_file": file_path.name,
        "raw_total_samples": int(n_pnts),
        "raw_total_channels": int(n_ch_total),
        "trimmed_span": [int(s0), int(s1)],
        "duration_sec": float(span_len / fs),
        "optical_channel_labels": {
            "time": labels[opt_idx["time"]] if opt_idx["time"] is not None else None,
            "gaze_x": labels[opt_idx["gaze_x"]],
            "gaze_y": labels[opt_idx["gaze_y"]],
            "pupil_area": labels[opt_idx["pupil_area"]],
        },
        "n_eyelink_blinks": len(trimmed_blinks),
        "optical_gate_active_samples": int(np.sum(gate_raw == 1)),
        "optical_gate_active_pct": float(100.0 * np.mean(gate_raw == 1)) if span_len > 0 else 0.0,
    }

    return EEGEyeNetRecording(
        subject_id=subject_id,
        filename=file_path.name,
        eeg=eeg_64,
        opt_ref=opt_ref,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        pupil_area=pupil_area,
        blink_proxy=blink_proxy,
        gate_raw=gate_raw,
        eyelink_blink_mask=el_mask,
        blink_events=trimmed_blinks,
        fs=fs,
        channel_names=ch_names,
        egi_source_indices=src_indices,
        metadata=metadata,
    )


def download_and_verify_eegeyenet_subset(
    data_dir: Path | str = Path("data/eegeyenet"),
    provenance_path: Path | str = Path("results/eegeyenet_provenance.json"),
    *,
    max_subjects: int = 25,
    max_total_mb: float = 1500.0,
) -> Dict[str, object]:
    """Download a Pi-5-friendly 20-30 subject EEGEyeNet subset and write verified provenance JSON."""
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    prov_file = Path(provenance_path)
    prov_file.parent.mkdir(parents=True, exist_ok=True)

    osf_info = inspect_osf_ktv7m_root()
    catalog = discover_processing_speed_catalog(max_subjects=max_subjects + 5)

    selected: List[RemoteCatalogEntry] = []
    cum_bytes = 0
    max_bytes = int(max_total_mb * 1e6)
    for entry in catalog:
        if len(selected) >= max_subjects:
            break
        if cum_bytes + entry.size_bytes > max_bytes:
            continue
        selected.append(entry)
        cum_bytes += entry.size_bytes

    records_meta: List[Dict[str, object]] = []
    total_samples = 0
    total_eyelink_blinks = 0
    total_optical_gate_samples = 0
    total_bytes_on_disk = 0

    for entry in selected:
        dest = data_root / entry.filename
        download_file_resumable(entry.download_url, dest, expected_size_bytes=entry.size_bytes)
        digest = sha256_file(dest)
        size_on_disk = dest.stat().st_size
        rec = load_eegeyenet_recording(dest, trim_to_valid_et_span=True)

        n_samps = int(rec.eeg.shape[0])
        n_ch = int(rec.eeg.shape[1])
        n_blinks = len(rec.blink_events)
        opt_active = int(np.sum(rec.gate_raw == 1))

        # Verify simultaneous prefrontal blink surge on real data
        fp_sig = 0.5 * (rec.eeg[:, 0] + rec.eeg[:, 1])
        occ_sig = 0.5 * (rec.eeg[:, 60] + rec.eeg[:, 62])
        el_active = rec.eyelink_blink_mask == 1
        fix_mask = (rec.gate_raw == 0) & (~el_active)
        fp_blink_std = float(np.std(fp_sig[el_active])) if np.any(el_active) else 0.0
        fp_fix_std = float(np.std(fp_sig[fix_mask])) if np.any(fix_mask) else 0.0
        occ_blink_std = float(np.std(occ_sig[el_active])) if np.any(el_active) else 0.0
        occ_fix_std = float(np.std(occ_sig[fix_mask])) if np.any(fix_mask) else 0.0

        records_meta.append(
            {
                "subject_id": rec.subject_id,
                "filename": entry.filename,
                "paradigm": entry.paradigm,
                "remote_file_id": entry.file_id,
                "download_url": entry.download_url,
                "size_bytes": int(size_on_disk),
                "sha256": digest,
                "sampling_rate_hz": float(rec.fs),
                "raw_total_channels": int(rec.metadata["raw_total_channels"]),
                "mapped_eeg_channels": n_ch,
                "raw_total_samples": int(rec.metadata["raw_total_samples"]),
                "trimmed_sync_samples": n_samps,
                "duration_sec": round(n_samps / rec.fs, 3),
                "n_eyelink_blinks": n_blinks,
                "optical_gate_active_samples": opt_active,
                "optical_gate_active_pct": round(100.0 * opt_active / max(1, n_samps), 3),
                "prefrontal_std_blink_uv": round(fp_blink_std, 3),
                "prefrontal_std_fixation_uv": round(fp_fix_std, 3),
                "occipital_std_blink_uv": round(occ_blink_std, 3),
                "occipital_std_fixation_uv": round(occ_fix_std, 3),
                "optical_channels": rec.metadata["optical_channel_labels"],
            }
        )

        total_samples += n_samps
        total_eyelink_blinks += n_blinks
        total_optical_gate_samples += opt_active
        total_bytes_on_disk += size_on_disk

        del rec
        gc.collect()

    provenance: Dict[str, object] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "EEGEyeNet (Kastrati et al., 2021)",
        "data_honesty_statement": (
            "Real open-access human EEG + EyeLink optical eye-tracking from EEGEyeNet "
            "(OSF ktv7m). Zero human scalp EEG has been recorded on the laboratory ANT Neuro EE-225 cap."
        ),
        "osf_provenance": osf_info,
        "selected_paradigm": "processing_speed_data/synchronised_min",
        "selected_folder_id": PROCESSING_SPEED_SYNC_MIN_FOLDER_ID,
        "local_directory": str(data_root),
        "mapped_montage_64": list(MONTAGE_64_10_10),
        "egi129_to_64_indices": list(EGI129_TO_64_INDICES),
        "summary": {
            "n_recordings": len(records_meta),
            "n_unique_subjects": len({r["subject_id"] for r in records_meta}),
            "total_size_bytes": int(total_bytes_on_disk),
            "total_size_mb": round(total_bytes_on_disk / 1e6, 2),
            "sampling_rate_hz": 500.0,
            "mapped_eeg_channels": 64,
            "total_trimmed_samples": int(total_samples),
            "total_duration_sec": round(total_samples / 500.0, 2),
            "total_eyelink_blinks": int(total_eyelink_blinks),
            "mean_blinks_per_recording": round(total_eyelink_blinks / max(1, len(records_meta)), 2),
            "total_optical_gate_active_samples": int(total_optical_gate_samples),
            "overall_optical_gate_active_pct": round(
                100.0 * total_optical_gate_samples / max(1, total_samples), 3
            ),
        },
        "recordings": records_meta,
    }

    prov_file.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    summary = download_and_verify_eegeyenet_subset()
    print(json.dumps(summary["summary"], indent=2))
