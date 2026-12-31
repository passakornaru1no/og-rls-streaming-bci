# Hardware Handshake Architecture Note (ANT Neuro EE-225 on ARM64 Linux)

This note documents the synchronization issue diagnosed during live acquisition with a 64-channel ANT Neuro EE-225 amplifier and Pupil Labs Core over LabStreamingLayer (LSL). No vendor binaries, SDK headers, or decompiled files are redistributed here.

## Observed Fault

During multi-modal recordings at 500 Hz, initial EEG frames showed a deterministic 100 ms alignment offset relative to optical blink timestamps, plus intermittent memory-alignment faults when wrapping the native C library from Python.

## Root Cause Analysis

Binary inspection of the acquisition interface identified two constraints:

1. **Undocumented 100 ms Startup Handshake Delay:** After the stream-start call returns, the hardware buffer requires 100 ms before committing the first valid sample block. Opening the LSL timestamp anchor before that boundary shifts all downstream event markers by 100 ms.
2. **Strict C ABI Struct Packing:** Default Python `ctypes` alignment mismatched the native struct padding on 64-bit targets, corrupting channel metadata fields.

## Mitigation Applied

```text
  [Open Device] -> [Explicit C ABI Struct Layout] -> [Wait 100 ms Handshake Gate]
                                                                |
                                                                v
                                                   [Anchor LSL Clock at 500 Hz]
```

1. Defined explicit byte-aligned C ABI struct fields for the acquisition wrapper.
2. Added a deterministic 100 ms post-handshake gate prior to anchoring the LSL stream clock.
3. Verified deterministic synchronization against optical pulse markers and the offline pytest suite.
