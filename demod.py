#!/usr/bin/env python3
"""
demod.py  —  Baseband complex IQ → AM-demodulated audio WAV

Aviation VHF uses amplitude modulation (AM). Given the complex baseband signal
x[n] = I[n] + j·Q[n], the AM demodulator is simply the envelope:

    audio[n] = |x[n]| = sqrt(I[n]^2 + Q[n]^2)

No carrier phase tracking is needed — the signal was already shifted to 0 Hz
in process.py, so the envelope directly recovers the audio.

Input:  baseband/<freq>.npy   complex64, 48 kHz
Output: check/<freq>.wav      int16, 48 kHz, mono
"""

import numpy as np
from scipy.io import wavfile
import os

FS_OUT = 48_000   # sample rate of baseband files and output WAVs

# Map baseband .npy files to output .wav paths.
# Channels noted as "empty" are included for completeness / comparison.
CHANNELS = {
    "baseband/135.65.npy":        "check/135.65.wav",        # NorCal approach (48 tx)
    "baseband/135.275.npy":       "check/135.275.wav",        # Palo Alto ATIS
    "baseband/120.5.npy":         "check/120.5.wav",          # SFO tower (12 tx)
    "baseband/121.8.npy":         "check/121.8.wav",          # SFO ground (faint)
    "baseband/118.6.npy":         "check/118.6.wav",          # Palo Alto tower (14 tx)
    "baseband/118.85.npy":        "check/118.85.wav",         # SFO ATIS (empty — bad location)
    "baseband/120.35.npy":        "check/120.35.wav",         # NorCal 28R (empty — bad location)
    "baseband/120.5_clipped.npy": "check/120.5_clipped.wav",  # SFO tower, gain 49.6 (clipping demo)
}

# ── DSP functions ──────────────────────────────────────────────────────────────

def am_demod(x):
    """
    AM envelope detection on complex baseband signal.

    Steps:
      1. Envelope: |x[n]| — the instantaneous amplitude of the carrier
      2. Remove DC: subtract mean (the carrier envelope has a DC component)
      3. Normalize: scale to ~95% of full range to avoid clipping on export

    Args:
        x: complex64 array (baseband IQ at 48 kHz)
    Returns:
        float32 array in [-1, 1], ready for WAV export
    """
    audio = np.abs(x).astype(np.float32)   # step 1: envelope = AM demod
    audio -= audio.mean()                   # step 2: remove DC
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio /= peak * 1.05               # step 3: normalize to ~95% full scale
    return audio


def to_int16(audio):
    """Scale float [-1, 1] to int16 [-32767, 32767] for WAV output."""
    return (audio * 32767).astype(np.int16)


def save_wav(audio, path):
    """Write float32 audio as a 16-bit mono WAV at FS_OUT."""
    wavfile.write(path, FS_OUT, to_int16(audio))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("check", exist_ok=True)

    for npy_path, wav_path in CHANNELS.items():
        if not os.path.exists(npy_path):
            print(f"skip  {npy_path}  (not found — run process.py first)")
            continue

        x     = np.load(npy_path)          # complex64, 48 kHz
        audio = am_demod(x)
        save_wav(audio, wav_path)

        duration_s = len(x) / FS_OUT
        rms_db = 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-9)
        print(f"{npy_path}  →  {wav_path}  ({duration_s:.1f} s,  RMS {rms_db:.1f} dBFS)")

    print("\nDone.")


if __name__ == "__main__":
    main()
