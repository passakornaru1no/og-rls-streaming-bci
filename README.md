# Optical-Gated RLS for Streaming Brain Foundation Models (OG-RLS)

Strictly causal 64-channel ocular artifact filter built for live EEG streaming into frozen brain foundation models. During blinks, optical eye-tracker regressors drive an adaptive Recursive Least Squares (RLS) stage; during quiet fixation, the filter stays inactive so cortical phase and amplitude pass through unaltered.

## Architecture

```text
  ANT Neuro EE-225 (64-ch, 500 Hz)      Pupil Labs Core (Gaze / Blink)
                 |                                    |
                 v                                    v
      [100 ms Handshake Gate]               [7-D Optical Regressor]
                 |                                    |
                 +-------> LabStreamingLayer <--------+
                                  |
                                  v
            +-------------------------------------------+
            |  80 ms FIFO Buffer + Optical Blink Gate   |
            +-------------------------------------------+
                     |                         |
            [Quiet Fixation: 82.57%]    [Blink Active: 7.01%]
                     |                         |
                     v                         v
            Identity Pass-Through    Decoupled Anti-Windup RLS
            (0.00% Quiet Distortion)  + 25 ms Cosine Tail Taper
                     |                         |
                     +------------+------------+
                                  |
                                  v
               Frozen Meta FAIR UBM (85.37M EEG Params)
```

## Hardware and Runtime Spec

- **Edge Host:** Raspberry Pi 5 (8 GB RAM, ARM64 Linux, active cooler)
- **EEG Hardware:** ANT Neuro EE-225 (64-channel, 500 Hz)
- **Eye Tracker:** Pupil Labs Core synchronized over LabStreamingLayer (LSL)
- **Driver Note:** See [docs/HARDWARE_HANDSHAKE_NOTE.md](docs/HARDWARE_HANDSHAKE_NOTE.md) for the C ABI struct alignment and undocumented 100 ms startup handshake fix. Proprietary vendor binaries and SDK libraries are excluded from this repository.

## Measured Benchmarks

Evaluated on frozen Meta FAIR `facebook/universal-brain-base` (85.37M EEG parameters) across semi-synthetic ground truth (N=20) and real human EEGEyeNet recordings (N=24/23):

| Pipeline | Session-Wide UBM Cosine | Quiet-Brain Fidelity | Quiet Distortion | Active Duty |
|---|---:|---:|---:|---:|
| Raw Bandpass (Reference) | 0.9868 | 1.0000 | 0.00% | 0.00% |
| Always-On RLS | 0.9442 | 0.9437 | 28.45% | 100.00% |
| Online FastICA | 0.9670 | 0.9665 | 54.52% | 100.00% |
| **OG-RLS (This Repo)** | **0.9893** | **1.0000** | **0.00%** | **7.01%** |

| Metric | Measured Value |
|---|---|
| Blink Detection F1 (80 ms Optical vs. 0 ms EOG Threshold) | **0.9696** vs. 0.6206 |
| ARM64 Raspberry Pi 5 Execution Time | **20.83 us/sample** (96x real-time at 500 Hz) |
| Filter State Footprint | **26.5 KB** |
| UBM CPU Inference Peak RSS on Pi 5 | ~1.10 GB (`torch` CPU, `num_threads=2`) |

## Reproducible Verification

```bash
pip install -r requirements.txt pytest
pytest tests/ -v
```

The offline test suite runs without physical EEG hardware or proprietary vendor binaries.

## Data and Ethics Policy

No raw human EEG or eye-tracking recordings are included in this repository. Public evaluation uses synthetic generators and the open EEGEyeNet benchmark.

## License

MIT License. See [LICENSE](LICENSE).
