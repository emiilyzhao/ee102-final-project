#!/usr/bin/env python3
"""
realtime.py  —  Live RTL-SDR → AM demodulated audio

Tunes to one aviation VHF channel and plays it in real time.
Edit CENTER_MHZ and CHANNEL_MHZ to change what you're listening to.
"""

import numpy as np
from scipy.signal import firwin, lfilter
from rtlsdr import RtlSdr
import sounddevice as sd

# ── Tune these ────────────────────────────────────────────────────────────────

CENTER_MHZ  = 135.00    # dongle center frequency
CHANNEL_MHZ = 135.65    # channel to demodulate
GAIN        = 29.7      # dB — use 'auto' to let the dongle decide

# ── Fixed parameters ──────────────────────────────────────────────────────────

FS_RAW      = 2_400_000
FS_OUT      =    48_000
DECIM       = FS_RAW // FS_OUT   # 50
NTAPS       =     1_089
CUTOFF_HZ   =    10_000
KAISER_BETA =       8.0
CHUNK       =    16_384   # samples per callback (~6.8 ms of raw IQ)

# ── State shared between callbacks ────────────────────────────────────────────

fir           = firwin(NTAPS, CUTOFF_HZ, window=("kaiser", KAISER_BETA), fs=FS_RAW)
zi            = np.zeros(NTAPS - 1, dtype=np.complex64)
sample_offset = 0
audio_stream  = None
df            = (CHANNEL_MHZ - CENTER_MHZ) * 1e6   # Hz offset from center

# ── DSP callback ──────────────────────────────────────────────────────────────

def process_chunk(samples, rtlsdr_obj):
    global zi, sample_offset

    iq = samples.astype(np.complex64)

    # Frequency shift: move channel to 0 Hz
    n    = sample_offset + np.arange(len(iq), dtype=np.float64)
    tone = np.exp(-1j * 2.0 * np.pi * df / FS_RAW * n).astype(np.complex64)
    iq  *= tone

    # Anti-alias filter + decimate (filter state zi persists across chunks)
    filtered, zi = lfilter(fir, 1.0, iq, zi=zi)
    decimated = filtered[::DECIM].astype(np.float32)

    # AM demodulation: envelope detection
    audio = np.abs(decimated)
    audio -= audio.mean()

    # Simple AGC: normalize to 80% volume using a soft scale
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio /= peak * 1.25

    audio_stream.write(audio)
    sample_offset += len(iq)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global audio_stream

    print(f"Tuning to {CHANNEL_MHZ} MHz  (dongle center {CENTER_MHZ} MHz)")
    print("Press Ctrl+C to stop.\n")

    sdr = RtlSdr()
    sdr.sample_rate = FS_RAW
    sdr.center_freq = CENTER_MHZ * 1e6
    sdr.gain        = GAIN

    audio_stream = sd.OutputStream(samplerate=FS_OUT, channels=1, dtype="float32",
                                   blocksize=CHUNK // DECIM)
    audio_stream.start()

    try:
        sdr.read_samples_async(process_chunk, num_samples=CHUNK)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        sdr.cancel_read_async()
        sdr.close()
        audio_stream.stop()
        audio_stream.close()


if __name__ == "__main__":
    main()
