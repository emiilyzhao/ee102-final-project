#!/usr/bin/env python3
"""
figures.py  —  Regenerate all figures in figs/

Produces a 4-panel figure for each recording:
  Panel 1 — Raw IQ spectrum (max-hold PSD) with channel markers
  Panel 2 — Anti-alias FIR filter frequency response
  Panel 3 — Baseband channel spectra (all channels overlaid)
  Panel 4 — Aliasing demo: decimated with vs. without the anti-alias filter

Usage:
    python figures.py

Output: figs/approach.png, figs/tower_ground.png, figs/paloalto.png
        figs/tower_ground_g49_clipped.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.signal import firwin, freqz, welch, lfilter
import os

# ── Shared parameters ─────────────────────────────────────────────────────────

FS_RAW      = 2_400_000
FS_OUT      =    48_000
DECIM       = FS_RAW // FS_OUT   # 50
NTAPS       =     1_089
CUTOFF_HZ   =    10_000
KAISER_BETA =       8.0

RECORDINGS = {
    "approach": {
        "raw":      "data/approach-002.u8",
        "center":   135.00e6,
        "channels": [135.65e6, 135.275e6],
        "npy":      ["baseband/135.65.npy", "baseband/135.275.npy"],
        "demo_ch":  135.65e6,
        "title":    "approach.u8  —  NorCal approach / Palo Alto ATIS  (center 135.0 MHz)",
    },
    "tower_ground": {
        "raw":      "data/tower_ground.u8",
        "center":   121.15e6,
        "channels": [120.5e6, 121.8e6],
        "npy":      ["baseband/120.5.npy", "baseband/121.8.npy"],
        "demo_ch":  120.5e6,
        "title":    "tower_ground.u8  —  SFO tower + SFO ground  (center 121.15 MHz)",
    },
    "paloalto": {
        "raw":      "data/paloalto.u8",
        "center":   119.10e6,
        "channels": [118.6e6, 118.85e6, 120.35e6],
        "npy":      ["baseband/118.6.npy", "baseband/118.85.npy", "baseband/120.35.npy"],
        "demo_ch":  118.6e6,
        "title":    "paloalto.u8  —  Palo Alto tower + SFO ATIS + NorCal 28R  (center 119.1 MHz)",
    },
    "tower_ground_g49_clipped": {
        "raw":      "data/tower_ground_g49_clipped.u8",
        "center":   121.15e6,
        "channels": [120.5e6],
        "npy":      ["baseband/120.5_clipped.npy"],
        "demo_ch":  120.5e6,
        "title":    "tower_ground_g49_clipped.u8  —  SFO tower, gain 49.6, 0.56% clipped",
    },
}

# ── Utility: IQ / filter helpers (duplicated from process.py for self-containment) ──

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


def mhz_str(hz):
    return f"{hz / 1e6:.3f}".rstrip("0").rstrip(".")


# ── Panel helpers ─────────────────────────────────────────────────────────────

def load_loudest_chunk(raw_path, chunk_sec=10.0):
    """
    Scan the raw file in chunk_sec-second blocks and return the block with
    the highest RMS (most signal activity) as complex IQ.
    """
    chunk_samples = int(chunk_sec * FS_RAW)
    best_rms  = -1.0
    best_data = None

    with open(raw_path, "rb") as f:
        while True:
            raw = f.read(chunk_samples * 2)
            if len(raw) < chunk_samples * 2:
                break
            iq = iq_from_bytes(raw)
            rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
            if rms > best_rms:
                best_rms  = rms
                best_data = iq

    return best_data


def max_hold_psd(iq, fs, nperseg=16_384):
    """
    Max-hold power spectral density.
    Splits iq into non-overlapping windows of length nperseg, computes the
    FFT of each, and returns the maximum dBFS value at each frequency bin.
    This mimics a spectrum analyser peak-hold display.
    """
    window   = np.hanning(nperseg).astype(np.float32)
    n_full   = len(iq) // nperseg
    max_psd  = np.full(nperseg, -np.inf, dtype=np.float32)
    freqs    = np.fft.fftshift(np.fft.fftfreq(nperseg, d=1.0 / fs))

    for i in range(n_full):
        chunk = iq[i * nperseg : (i + 1) * nperseg]
        X     = np.fft.fftshift(np.fft.fft(chunk * window))
        psd   = 20.0 * np.log10(np.abs(X) / nperseg + 1e-12)
        max_psd = np.maximum(max_psd, psd)

    return freqs, max_psd


def welch_psd_db(x, fs, nperseg=4096):
    """Return (freqs, dBFS) using Welch's averaged periodogram."""
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, return_onesided=False)
    f   = np.fft.fftshift(f)
    Pxx = np.fft.fftshift(Pxx)
    return f, 10.0 * np.log10(Pxx + 1e-20)


# ── The four panels ───────────────────────────────────────────────────────────

def plot_raw_spectrum(ax, raw_path, center_hz, channel_freqs):
    """
    Panel 1: max-hold PSD of the raw IQ, x-axis in MHz.
    Red vertical lines mark each channel; pink marks the DC spike (dongle artifact).
    """
    iq = load_loudest_chunk(raw_path)
    if iq is None:
        ax.text(0.5, 0.5, "file not found", transform=ax.transAxes, ha="center")
        return

    freqs_hz, psd = max_hold_psd(iq, FS_RAW)
    freqs_mhz = (freqs_hz + center_hz) / 1e6

    ax.plot(freqs_mhz, psd, color="steelblue", linewidth=0.6, label="PSD")

    # Channel markers
    for ch_hz in channel_freqs:
        ax.axvline(ch_hz / 1e6, color="red", linewidth=1.0, alpha=0.8,
                   label=f"{mhz_str(ch_hz)} MHz")

    # DC spike from dongle (always at center frequency)
    ax.axvline(center_hz / 1e6, color="hotpink", linewidth=1.0, linestyle="--",
               alpha=0.7, label="DC (dongle offset)")

    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("dBFS")
    ax.set_title("Raw capture, loudest 10 s at each frequency\n"
                 "(red = channels, pink dashed = dongle DC offset)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlim(freqs_mhz[0], freqs_mhz[-1])
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.1)


def plot_filter_response(ax):
    """
    Panel 2: frequency response of the anti-alias FIR.
    Marks the -3 dB point, 24 kHz Nyquist of the output, and channel BW.
    """
    fir = design_filter()
    w, h = freqz(fir, worN=65_536, fs=FS_RAW)
    H_db = 20.0 * np.log10(np.abs(h) + 1e-12)

    ax.plot(w / 1e3, H_db, color="steelblue", linewidth=1.0)

    # Find -3 dB and -60 dB frequencies
    idx_3db  = np.where(H_db <= -3.0)[0]
    idx_60db = np.where(H_db <= -60.0)[0]
    pass_edge_khz = w[idx_3db[0]]  / 1e3 if len(idx_3db)  else CUTOFF_HZ / 1e3
    stop_edge_khz = w[idx_60db[0]] / 1e3 if len(idx_60db) else FS_OUT / 2e3

    nyquist_out_khz = FS_OUT / 2 / 1e3   # 24 kHz — aliasing boundary after decimation

    ax.axvline(pass_edge_khz,   color="green",  linestyle="--", linewidth=1.0,
               label=f"pass edge ({pass_edge_khz:.1f} kHz, −3 dB)")
    ax.axvline(stop_edge_khz,   color="orange", linestyle="--", linewidth=1.0,
               label=f"stop edge ({stop_edge_khz:.1f} kHz, −60 dB)")
    ax.axvline(nyquist_out_khz, color="red",    linestyle=":",  linewidth=1.0,
               label=f"output Nyquist ({nyquist_out_khz:.0f} kHz)")

    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("dB")
    ax.set_title(f"Anti-alias low-pass ({NTAPS}-tap Kaiser FIR)")
    ax.set_xlim(0, FS_OUT / 1e3 * 1.2)
    ax.set_ylim(-110, 5)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def plot_baseband_spectra(ax, npy_paths, channel_freqs):
    """
    Panel 3: Welch PSD of each baseband .npy file, overlaid on one plot.
    Shows the channel content after downconversion and decimation.
    """
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (npy_path, ch_hz) in enumerate(zip(npy_paths, channel_freqs)):
        if not os.path.exists(npy_path):
            continue
        x = np.load(npy_path)
        f, psd = welch_psd_db(x, FS_OUT, nperseg=2048)
        ax.plot(f, psd, color=colors[i % len(colors)], linewidth=0.8,
                label=f"{mhz_str(ch_hz)} MHz")

    ax.set_xlabel("Frequency (Hz, relative to channel center)")
    ax.set_ylabel("dBFS/Hz")
    ax.set_title("Baseband outputs (handoff files)")
    ax.legend(fontsize=7)
    ax.set_xlim(-FS_OUT / 2, FS_OUT / 2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e3:.0f}k" if abs(x) >= 1000 else f"{x:.0f}"))


def plot_aliasing_demo(ax, raw_path, center_hz, demo_ch_hz, demo_sec=10.0):
    """
    Panel 4: show why the anti-alias filter is necessary.

    Takes the first demo_sec seconds of the raw recording, shifts to the
    demo channel, then compares:
      (a) naive decimation (no filter) — adjacent channels alias into the band
      (b) filter then decimate — clean, bandlimited output

    Both PSD curves are computed at FS_OUT after decimation.
    """
    chunk_samples = int(demo_sec * FS_RAW)
    df = demo_ch_hz - center_hz

    # Load first demo_sec seconds
    with open(raw_path, "rb") as f:
        raw = f.read(chunk_samples * 2)
    if not raw:
        ax.text(0.5, 0.5, "file not found", transform=ax.transAxes, ha="center")
        return

    iq = iq_from_bytes(raw)
    iq_shifted = freq_shift(iq, df, FS_RAW, sample_offset=0)

    # (a) aliased: decimate without filtering
    aliased = iq_shifted[::DECIM].astype(np.complex64)

    # (b) filtered: apply anti-alias FIR, then decimate
    fir = design_filter()
    filtered = lfilter(fir, 1.0, iq_shifted)[::DECIM].astype(np.complex64)

    # PSD of both at the output sample rate
    f_a, psd_a = welch_psd_db(aliased,  FS_OUT, nperseg=2048)
    f_f, psd_f = welch_psd_db(filtered, FS_OUT, nperseg=2048)

    ax.plot(f_a, psd_a, color="orange",    linewidth=0.8, label="no filter (aliased)")
    ax.plot(f_f, psd_f, color="steelblue", linewidth=0.8, label="filtered")

    ax.set_xlabel("Frequency (Hz, relative to channel center)")
    ax.set_ylabel("dBFS/Hz")
    ax.set_title(f"Aliasing demo, {mhz_str(demo_ch_hz)} MHz, first {demo_sec:.0f} s")
    ax.legend(fontsize=7)
    ax.set_xlim(-FS_OUT / 2, FS_OUT / 2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e3:.0f}k" if abs(x) >= 1000 else f"{x:.0f}"))


# ── Main ───────────────────────────────────────────────────────────────────────

def make_figure(name, cfg):
    if not os.path.exists(cfg["raw"]):
        print(f"  skipping {name} — raw file not found")
        return

    fig, axes = plt.subplots(4, 1, figsize=(10, 14))
    fig.suptitle(cfg["title"], fontsize=10, fontweight="bold")
    fig.subplots_adjust(hspace=0.45)

    print(f"  panel 1: raw spectrum")
    plot_raw_spectrum(axes[0], cfg["raw"], cfg["center"], cfg["channels"])

    print(f"  panel 2: filter response")
    plot_filter_response(axes[1])

    print(f"  panel 3: baseband spectra")
    plot_baseband_spectra(axes[2], cfg["npy"], cfg["channels"])

    print(f"  panel 4: aliasing demo")
    plot_aliasing_demo(axes[3], cfg["raw"], cfg["center"], cfg["demo_ch"])

    out_path = f"figs/{name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_path}")


def main():
    os.makedirs("figs", exist_ok=True)

    for name, cfg in RECORDINGS.items():
        print(f"\n{name}")
        make_figure(name, cfg)

    print("\nDone.")


if __name__ == "__main__":
    main()
