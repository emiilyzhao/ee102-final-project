#!/usr/bin/env python3
"""
realtime.py  —  Live RTL-SDR → AM demodulated audio

Usage:
    python realtime.py                        # default: NorCal approach
    python realtime.py --channel approach
    python realtime.py --channel sfo_tower
    python realtime.py --channel palo_alto
    python realtime.py --freq 135.65          # tune to any frequency in MHz
    python realtime.py --list                 # show all named channels

Named channels:
    approach    135.65  NorCal approach (SFO arrivals)
    palo_atis   135.275 Palo Alto ATIS
    sfo_tower   120.5   SFO tower
    sfo_ground  121.8   SFO ground
    palo_alto   118.6   Palo Alto tower
"""

import numpy as np
from scipy.signal import firwin, lfilter
import argparse

# ── Named channels ────────────────────────────────────────────────────────────

CHANNELS = {
    "approach":   (135.00, 135.65,  "NorCal approach (SFO arrivals)"),
    "palo_atis":  (135.00, 135.275, "Palo Alto ATIS"),
    "sfo_tower":  (121.15, 120.5,   "SFO tower"),
    "sfo_ground": (121.15, 121.8,   "SFO ground"),
    "palo_alto":  (119.10, 118.6,   "Palo Alto tower"),
}

GAIN = 29.7      # dB — use 'auto' to let the dongle decide

# ── Fixed parameters ──────────────────────────────────────────────────────────

FS_RAW      = 2_400_000
FS_OUT      =    48_000
DECIM       = FS_RAW // FS_OUT   # 50
NTAPS       =     1_089
CUTOFF_HZ   =    10_000
KAISER_BETA =       8.0
CHUNK       =    16_384   # samples per callback (~6.8 ms of raw IQ)

# ── State shared between callbacks (set in main) ──────────────────────────────

fir           = firwin(NTAPS, CUTOFF_HZ, window=("kaiser", KAISER_BETA), fs=FS_RAW)
zi            = np.zeros(NTAPS - 1, dtype=np.complex64)
sample_offset = 0
audio_stream  = None
df            = 0.0   # set in main()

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
    global audio_stream, df

    parser = argparse.ArgumentParser(description="RTL-SDR live AM demodulator")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--channel", "-c", choices=CHANNELS.keys(),
                       default="approach", help="named channel to tune to")
    group.add_argument("--freq", "-f", type=float,
                       help="channel frequency in MHz (dongle center auto-set ±1.1 MHz)")
    parser.add_argument("--list", "-l", action="store_true",
                        help="list available named channels and exit")
    args = parser.parse_args()

    if args.list:
        print(f"{'Name':<12} {'Center':>8}  {'Channel':>8}  Description")
        print("-" * 55)
        for name, (center, channel, desc) in CHANNELS.items():
            print(f"{name:<12} {center:>8.3f}  {channel:>8.3f}  {desc}")
        return

    if args.freq:
        # Auto-center the dongle 0.65 MHz below the channel (keeps channel in upper half)
        channel_mhz = args.freq
        center_mhz  = round(channel_mhz - 0.65, 2)
        label = f"{channel_mhz} MHz"
    else:
        center_mhz, channel_mhz, label = CHANNELS[args.channel]

    df = (channel_mhz - center_mhz) * 1e6

    print(f"Channel : {channel_mhz} MHz  —  {label}")
    print(f"Center  : {center_mhz} MHz")
    print(f"Offset  : {df/1e3:+.2f} kHz from center")
    print("Press Ctrl+C to stop.\n")

    from rtlsdr import RtlSdr
    import sounddevice as sd

    sdr = RtlSdr()
    sdr.sample_rate = FS_RAW
    sdr.center_freq = center_mhz * 1e6
    sdr.gain        = GAIN

    audio_stream = sd.OutputStream(samplerate=FS_OUT, channels=1,
                                   dtype="float32",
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
