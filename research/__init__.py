"""Optical-Gated RLS DSP Core & Multimodal Benchmark Package (v2.4.0)."""

from research.eegeyenet_loader import (
    EGI129_TO_64_INDICES,
    EEGEyeNetRecording,
    download_and_verify_eegeyenet_subset,
    load_eegeyenet_recording,
)
from research.multimodal_sync import (
    CausalGateRingBuffer,
    SyncedOpticalStream,
    align_optical_to_eeg_zoh,
    build_optical_reference,
    downsample_optical_zoh,
    get_supported_consumer_rates,
    pad_blink_gate,
)
from research.optical_gated_rls import (
    AlwaysOnRLSBaseline,
    OnlineSlidingWindowFastICA,
    RawControlBaseline,
    SharedEEGFrontEnd,
    StatefulOpticalGatedRLS,
    VEOGLinearRegressionBaseline,
)
from research.semi_synthetic_benchmark import (
    FRONTAL_INDICES_64,
    MONTAGE_64_10_10,
    OCCIPITAL_INDICES_64,
    SemiSyntheticDataset,
    generate_semi_synthetic_benchmark,
)

__all__ = [
    "AlwaysOnRLSBaseline",
    "CausalGateRingBuffer",
    "EGI129_TO_64_INDICES",
    "EEGEyeNetRecording",
    "FRONTAL_INDICES_64",
    "MONTAGE_64_10_10",
    "OCCIPITAL_INDICES_64",
    "OnlineSlidingWindowFastICA",
    "RawControlBaseline",
    "SemiSyntheticDataset",
    "SharedEEGFrontEnd",
    "StatefulOpticalGatedRLS",
    "SyncedOpticalStream",
    "VEOGLinearRegressionBaseline",
    "align_optical_to_eeg_zoh",
    "build_optical_reference",
    "download_and_verify_eegeyenet_subset",
    "downsample_optical_zoh",
    "generate_semi_synthetic_benchmark",
    "get_supported_consumer_rates",
    "load_eegeyenet_recording",
    "pad_blink_gate",
]
