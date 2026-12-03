#!/usr/bin/env python3
"""
process.py  —  RTL-SDR raw IQ → per-channel baseband .npy files

Pipeline per channel:
  1. Load raw uint8 interleaved IQ bytes
  2. Convert to complex float (undo RTL2832U offset-binary encoding)
  3. Frequency shift: move channel of interest to 0 Hz
  4. Anti-alias low-pass filter (1089-tap Kaiser FIR)
  5. Decimate 50x: 2.4 MS/s → 48 kS/s

Processes in 1-second chunks to avoid loading multi-GB files into RAM.
Filter state (zi) is carried across chunk boundaries to avoid discontinuities.

Output: baseband/<freq_mhz>.npy, dtype=complex64, sample rate=48 kHz
"""

import numpy as np
from scipy.signal import firwin, lfilter
import os

# ── Parameters ────────────────────────────────────────────────────────────────

FS_RAW      = 2_400_000   # RTL-SDR sample rate (samples/sec)
FS_OUT      =    48_000   # output (baseband) sample rate (samples/sec)
DECIM       = FS_RAW // FS_OUT   # decimation factor = 50
NTAPS       = 1_089       # FIR filter length (must be odd for Type I linear phase)
CUTOFF_HZ   =  10_000     # LPF cutoff — passes ±8 kHz channel, rejects aliases
KAISER_BETA =      8.0    # Kaiser window shape → ~80 dB stopband attenuation

# Each recording: raw file path, center frequency, list of channel frequencies to extract
RECORDINGS = {
    "data/approach-002.u8": {
        "center":   135.00e6,
        "channels": [135.65e6, 135.275e6],
        "label":    "NorCal approach / Palo Alto ATIS",
    },
    "data/tower_ground.u8": {
        "center":   121.15e6,
        "channels": [120.5e6, 121.8e6],
        "label":    "SFO tower + SFO ground",
    },
    "data/paloalto.u8": {
        "center":   119.10e6,
        "channels": [118.6e6, 118.85e6, 120.35e6],
        "label":    "Palo Alto tower + SFO ATIS + NorCal 28R",
    },
    "data/tower_ground_g49_clipped.u8": {
        "center":   121.15e6,
        "channels": [120.5e6],
        "label":    "SFO tower (gain 49.6, 0.56% clipped)",
    },
}

# ── DSP functions ──────────────────────────────────────────────────────────────

def design_filter():
    """
    Design the anti-alias lowpass FIR filter.

    Uses a Kaiser window to achieve ~80 dB stopband attenuation with 1089 taps.
    Cutoff at 10 kHz passes the ±8 kHz aviation voice channel while rejecting
    everything that would alias into the band after 50x decimation.

    Returns: 1-D ndarray of FIR coefficients (length NTAPS)
    """
    return firwin(NTAPS, CUTOFF_HZ, window=("kaiser", KAISER_BETA), fs=FS_RAW)


def iq_from_bytes(raw_bytes):
    """
    Convert raw RTL-SDR bytes to complex64 IQ samples.

    The RTL2832U outputs unsigned 8-bit offset-binary:
        0x00 = -1.0,  0x7F ≈ 0.0,  0xFF = +1.0
    Samples are interleaved: I0 Q0 I1 Q1 ...

    Returns: complex64 array, length = len(raw_bytes) // 2
    """
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    return ((I - 127.5) + 1j * (Q - 127.5)) / 127.5


def freq_shift(x, df_hz, fs, sample_offset=0):
    """
    Shift signal x down by df_hz (move channel at +df_hz to 0 Hz).

    Multiplies by the complex exponential:
        e^{-j 2π Δf n / fs}

    sample_offset: index of x[0] within the full recording, ensuring
    the phase is continuous across chunk boundaries.

    Returns: complex64 array, same length as x
    """
    n = sample_offset + np.arange(len(x), dtype=np.float64)
    tone = np.exp(-1j * 2.0 * np.pi * df_hz / fs * n).astype(np.complex64)
    return x * tone


def mhz_str(hz):
    """Format a frequency in Hz as a MHz string, stripping trailing zeros."""
    return f"{hz / 1e6:.3f}".rstrip("0").rstrip(".")


# ── Per-channel processing ─────────────────────────────────────────────────────

def process_channel(raw_path, center_hz, channel_hz, out_path, chunk_sec=1.0):
    """
    Extract one channel from a raw .u8 recording and save as baseband .npy.

    Processes in chunk_sec-second chunks so only ~5 MB is in RAM at a time
    regardless of recording length. Filter state (zi) is threaded through
    chunks so the output is identical to processing the whole file at once.

    Args:
        raw_path:   path to .u8 file
        center_hz:  dongle center frequency when recording was made
        channel_hz: frequency of the channel to extract
        out_path:   path for output .npy file (complex64, FS_OUT sample rate)
        chunk_sec:  size of processing chunks in seconds (default 1 s)
    """
    df = channel_hz - center_hz          # offset of this channel from 0 Hz
    chunk_samples = int(chunk_sec * FS_RAW)
    fir = design_filter()
    zi  = np.zeros(NTAPS - 1, dtype=np.complex64)   # filter memory between chunks

    output_chunks = []
    sample_offset = 0

    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(chunk_samples * 2)   # 2 bytes per IQ pair
            if not raw:
                break

            # Step 1–2: bytes → complex float
            iq = iq_from_bytes(raw)

            # Step 3: frequency shift — move desired channel to 0 Hz
            iq = freq_shift(iq, df, FS_RAW, sample_offset)

            # Step 4: anti-alias lowpass filter (maintain state across chunks)
            filtered, zi = lfilter(fir, 1.0, iq, zi=zi)

            # Step 5: decimate — keep every DECIM-th sample
            output_chunks.append(filtered[::DECIM].astype(np.complex64))

            sample_offset += len(iq)

    result = np.concatenate(output_chunks)
    np.save(out_path, result)

    duration_s = len(result) / FS_OUT
    print(f"    saved  {out_path}  ({duration_s:.1f} s, {len(result):,} samples)")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("baseband", exist_ok=True)

    for raw_path, cfg in RECORDINGS.items():
        if not os.path.exists(raw_path):
            print(f"\nSkipping {raw_path} (file not found)")
            continue

        center = cfg["center"]
        print(f"\n{raw_path}  [{cfg['label']}]")
        print(f"  center {center/1e6:.3f} MHz  →  extracting {len(cfg['channels'])} channel(s)")

        for ch_hz in cfg["channels"]:
            suffix = "_clipped" if "clipped" in raw_path else ""
            out_path = f"baseband/{mhz_str(ch_hz)}{suffix}.npy"
            print(f"  channel {mhz_str(ch_hz)} MHz  (Δf = {(ch_hz - center)/1e3:+.2f} kHz)")
            process_channel(raw_path, center, ch_hz, out_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
