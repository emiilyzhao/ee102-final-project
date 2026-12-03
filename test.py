#!/usr/bin/env python3
"""
test.py  —  Quick end-to-end pipeline test using data/test.u8

Runs process → demod → figures on a 5-second clip of approach-002.u8
so you can verify the pipeline works without processing the full recordings.

Output goes to test_out/ so it doesn't touch baseband/, check/, or figs/.

Usage:
    python test.py

To regenerate test.u8 from the full recording:
    dd if=data/approach-002.u8 of=data/test.u8 bs=4800000 count=5
"""

import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter, freqz, welch
from scipy.io import wavfile

# ── Parameters (must match process.py / demod.py) ────────────────────────────

FS_RAW      = 2_400_000
FS_OUT      =    48_000
DECIM       = FS_RAW // FS_OUT
NTAPS       =     1_089
CUTOFF_HZ   =    10_000
KAISER_BETA =       8.0

TEST_RAW    = "data/test.u8"
CENTER_HZ   = 135.00e6
CHANNEL_HZ  = 135.65e6     # NorCal approach — most active channel
OUT_DIR     = "test_out"

# ── DSP (copied from process.py / demod.py) ───────────────────────────────────

def design_filter():
    return firwin(NTAPS, CUTOFF_HZ, window=("kaiser", KAISER_BETA), fs=FS_RAW)

def iq_from_bytes(raw_bytes):
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    return ((I - 127.5) + 1j * (Q - 127.5)) / 127.5

def freq_shift(x, df_hz, fs, sample_offset=0):
    n = sample_offset + np.arange(len(x), dtype=np.float64)
    tone = np.exp(-1j * 2.0 * np.pi * df_hz / fs * n).astype(np.complex64)
    return x * tone

def process_channel(raw_path, center_hz, channel_hz, chunk_sec=1.0):
    df = channel_hz - center_hz
    chunk_samples = int(chunk_sec * FS_RAW)
    fir = design_filter()
    zi  = np.zeros(NTAPS - 1, dtype=np.complex64)
    chunks = []
    sample_offset = 0
    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(chunk_samples * 2)
            if not raw:
                break
            iq = iq_from_bytes(raw)
            iq = freq_shift(iq, df, FS_RAW, sample_offset)
            filtered, zi = lfilter(fir, 1.0, iq, zi=zi)
            chunks.append(filtered[::DECIM].astype(np.complex64))
            sample_offset += len(iq)
    return np.concatenate(chunks)

def am_demod(x):
    audio = np.abs(x).astype(np.float32)
    audio -= audio.mean()
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio /= peak * 1.05
    return audio

# ── Tests ─────────────────────────────────────────────────────────────────────

def test_iq_conversion():
    print("[ ] IQ conversion...", end=" ")
    with open(TEST_RAW, "rb") as f:
        raw = f.read(1024 * 2)
    iq = iq_from_bytes(raw)
    assert iq.dtype == np.complex64
    assert np.all(np.abs(iq) <= np.sqrt(2) + 1e-4), "values out of range"
    assert abs(iq.real.mean()) < 0.1, "large DC offset in I"
    assert abs(iq.imag.mean()) < 0.1, "large DC offset in Q"
    print(f"OK  (mean I={iq.real.mean():.4f}, mean Q={iq.imag.mean():.4f})")

def test_filter_design():
    print("[ ] Filter design...", end=" ")
    fir = design_filter()
    assert len(fir) == NTAPS, f"expected {NTAPS} taps, got {len(fir)}"
    w, h = freqz(fir, worN=8192, fs=FS_RAW)
    H_db = 20 * np.log10(np.abs(h) + 1e-12)
    passband_db = H_db[w < 8000].max()
    stopband_db = H_db[w > 24000].max()
    assert passband_db > -1.0,   f"passband too attenuated: {passband_db:.1f} dB"
    assert stopband_db < -60.0,  f"stopband not attenuated enough: {stopband_db:.1f} dB"
    print(f"OK  (passband {passband_db:.1f} dB, stopband {stopband_db:.1f} dB)")

def test_process_channel():
    print("[ ] process_channel (freq shift + LPF + decimate)...", end=" ")
    baseband = process_channel(TEST_RAW, CENTER_HZ, CHANNEL_HZ)
    assert baseband.dtype == np.complex64
    duration = len(baseband) / FS_OUT
    expected = os.path.getsize(TEST_RAW) / 2 / FS_RAW
    assert abs(duration - expected) < 0.5, f"unexpected duration: {duration:.2f} s (expected {expected:.2f} s)"
    print(f"OK  ({len(baseband)} samples, {duration:.2f} s at {FS_OUT} Hz)")
    return baseband

def test_am_demod(baseband):
    print("[ ] AM demodulation...", end=" ")
    audio = am_demod(baseband)
    assert audio.dtype == np.float32
    assert np.max(np.abs(audio)) <= 1.0, "audio exceeds full scale"
    rms_db = 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-9)
    print(f"OK  (RMS {rms_db:.1f} dBFS)")
    return audio

def test_wav_output(audio):
    print("[ ] WAV output...", end=" ")
    path = os.path.join(OUT_DIR, "test_135.65.wav")
    pcm = (audio * 32767).astype(np.int16)
    wavfile.write(path, FS_OUT, pcm)
    assert os.path.exists(path)
    fs_read, data_read = wavfile.read(path)
    assert fs_read == FS_OUT
    assert data_read.dtype == np.int16
    print(f"OK  ({path})")

def test_figures(baseband):
    print("[ ] Figures...", end=" ")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))

    # Raw IQ spectrum
    with open(TEST_RAW, "rb") as f:
        iq_raw = iq_from_bytes(f.read(FS_RAW * 2))   # first 1 second
    freqs = np.fft.fftshift(np.fft.fftfreq(len(iq_raw), 1 / FS_RAW))
    X = np.fft.fftshift(np.fft.fft(iq_raw * np.hanning(len(iq_raw))))
    psd = 20 * np.log10(np.abs(X) / len(iq_raw) + 1e-12)
    axes[0].plot((freqs + CENTER_HZ) / 1e6, psd, linewidth=0.5, color="steelblue")
    axes[0].axvline(CHANNEL_HZ / 1e6, color="red", linewidth=1.0, label=f"{CHANNEL_HZ/1e6} MHz")
    axes[0].set_xlabel("Frequency (MHz)")
    axes[0].set_ylabel("dBFS")
    axes[0].set_title("Test clip — raw IQ spectrum (first 1 s)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Baseband spectrum
    f, Pxx = welch(baseband, fs=FS_OUT, nperseg=1024, return_onesided=False)
    f = np.fft.fftshift(f)
    Pxx = np.fft.fftshift(Pxx)
    axes[1].plot(f, 10 * np.log10(Pxx + 1e-20), linewidth=0.8, color="steelblue")
    axes[1].set_xlabel("Frequency (Hz, relative to channel center)")
    axes[1].set_ylabel("dBFS/Hz")
    axes[1].set_title(f"Baseband output — {CHANNEL_HZ/1e6} MHz")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "test_figures.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"OK  ({out_path})")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(TEST_RAW):
        print(f"ERROR: {TEST_RAW} not found.")
        print("Generate it with:")
        print("  dd if=data/approach-002.u8 of=data/test.u8 bs=4800000 count=5")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Running pipeline test on {TEST_RAW}\n")

    test_iq_conversion()
    test_filter_design()
    baseband = test_process_channel()
    audio    = test_am_demod(baseband)
    test_wav_output(audio)
    test_figures(baseband)

    print(f"\nAll tests passed. Outputs in {OUT_DIR}/")

if __name__ == "__main__":
    main()
