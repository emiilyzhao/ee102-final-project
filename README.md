# EE102A Final Project — Software Defined Radio

Receives and demodulates aviation VHF-AM voice using a RTL-SDR Blog V3 (RTL2832U, R860 tuner) and a dipole antenna. Raw IQ data was captured from the Via Ortega garage rooftop at Stanford on November 30, 2026, and processed entirely in Python.

---

## Pipeline

```
data/*.u8
  │  raw capture: 2.4 MS/s, unsigned 8-bit interleaved I/Q, RTL-SDR gain 29.7
  │
  ▼  process.py
  │  1. IQ conversion    uint8 offset-binary → complex64
  │  2. Frequency shift  e^{-j2π·Δf·n/fs} moves each channel to 0 Hz
  │  3. Anti-alias LPF   1089-tap Kaiser FIR, cutoff 10 kHz, ~80 dB stopband
  │  4. Decimation       keep every 50th sample: 2.4 MS/s → 48 kS/s
  │
  ▼
baseband/*.npy
  │  per-channel baseband: complex64, 48 kHz, passband ±8 kHz
  │
  ▼  demod.py
  │  5. AM demodulation  |x[n]| = sqrt(I² + Q²) — envelope detection
  │  6. Normalize        remove DC, scale to 16-bit PCM range
  │
  ▼
check/*.wav
     audio output: int16 mono WAV, 48 kHz
```

**`figures.py`** can be run independently at any point to regenerate `figs/`.

---

## Signal Processing Steps

| # | Step | Detail |
|---|------|--------|
| 1 | **IQ conversion** | RTL2832U outputs unsigned 8-bit offset-binary (0 = −1, 127 ≈ 0, 255 = +1). Subtract 127.5 and divide by 127.5 to recover complex float samples. |
| 2 | **Frequency shift** | Multiply by complex exponential e^{−j2πΔfn/fs} to shift the desired channel from its offset Δf to 0 Hz (digital heterodyne). |
| 3 | **Anti-alias LPF** | A 1089-tap Type-I linear-phase FIR with a Kaiser window (β = 8, ~80 dB stopband) low-passes to 10 kHz before decimation. Without this filter, channels outside the passband alias into the signal band after downsampling. |
| 4 | **Decimation** | Keep every 50th sample (2,400,000 / 48,000 = 50). Reduces data rate and isolates a single 16 kHz-wide channel. |
| 5 | **AM demodulation** | Aviation VHF uses double-sideband AM. Demodulation is envelope detection: `audio = |x[n]|`. No carrier phase tracking is required since the signal is already at baseband. |
| 6 | **Normalization** | Subtract the mean (removes the carrier's DC envelope) and normalize to ~95% full scale before writing int16 PCM. |

---

## Script Structure

```
process.py      # Steps 1–4: .u8 → baseband .npy  (offline)
demod.py        # Steps 5–6: .npy → .wav           (offline)
figures.py      # Generates spectrum, filter, and aliasing plots
realtime.py     # Steps 1–6 live from the dongle → speaker output
```

### Quick Test (no dongle needed)

```bash
# generate a 30-second test clip from the full recording
dd if=data/approach-002.u8 of=data/test.u8 bs=4800000 count=30

# run the full pipeline on the clip and verify all steps pass
python test.py

# listen to the result
afplay test_out/test_135.65.wav
```

Output goes to `test_out/` and includes a WAV file and a spectrum figure. With 30 seconds of the NorCal approach recording you should hear at least a few ATC transmissions.

---

### Install

```bash
# system-level library required by pyrtlsdr (Mac)
brew install librtlsdr

# Python dependencies
pip install -r requirements.txt
```

> **Windows/Linux:** install `librtlsdr` via your package manager or from the [rtl-sdr releases page](https://github.com/rtlsdrblog/rtl-sdr-blog/releases).

### Offline (from recorded data)

```bash
python process.py    # produces baseband/*.npy  (~few minutes per recording)
python demod.py      # produces check/*.wav
python figures.py    # produces figs/*.png
```

### Real-time (dongle plugged in)

```bash
python realtime.py
```

Edit the top two lines of `realtime.py` to tune to any channel:

```python
CENTER_MHZ  = 135.00    # dongle center frequency
CHANNEL_MHZ = 135.65    # channel to demodulate
```

The real-time pipeline is identical to the offline one — same frequency shift, same FIR filter, same AM envelope detection — but samples stream from the USB dongle via a callback instead of being read from a file, and audio goes directly to the speakers via `sounddevice`.

If the dongle isn't detected on Mac, try:
```bash
sudo kextunload -b com.apple.driver.usb.serial
```

---

## Channel Map

### `data/approach-002.u8` — center 135.0 MHz, gain 29.7, 10 min

| Channel (MHz) | Assignment | Activity | Baseband file |
|---|---|---|---|
| 135.65 | NorCal Approach (SFO arrivals) | 48 transmissions | `baseband/135.65.npy` |
| 135.275 | Palo Alto ATIS | continuous broadcast | `baseband/135.275.npy` |

### `data/tower_ground.u8` — center 121.15 MHz, gain 29.7, 5 min

| Channel (MHz) | Assignment | Activity | Baseband file |
|---|---|---|---|
| 120.5 | SFO Tower | 12 transmissions | `baseband/120.5.npy` |
| 121.8 | SFO Ground | faint / partial | `baseband/121.8.npy` |

### `data/paloalto.u8` — center 119.1 MHz, gain 29.7, 5 min

| Channel (MHz) | Assignment | Activity | Baseband file |
|---|---|---|---|
| 118.6 | Palo Alto Tower | 14 transmissions | `baseband/118.6.npy` |
| 118.85 | SFO ATIS | empty (bad location) | `baseband/118.85.npy` |
| 120.35 | NorCal 28R | empty (bad location) | `baseband/120.35.npy` |

### `data/tower_ground_g49_clipped.u8` — center 121.15 MHz, gain 49.6, 5 min

| Channel (MHz) | Assignment | Activity | Baseband file |
|---|---|---|---|
| 120.5 | SFO Tower (clipping demo) | 0.56% of samples clipped | `baseband/120.5_clipped.npy` |

Clipping occurs when the SDR gain is too high, causing ADC samples to saturate at 0 or 255. This introduces harmonic distortion visible in the spectrum and audible as harsh crackle.

---

## Data Format Reference

| File type | Format | Sample rate | Notes |
|---|---|---|---|
| `data/*.u8` | uint8, interleaved I/Q | 2.4 MS/s | Raw from RTL-SDR dongle |
| `baseband/*.npy` | complex64 | 48 kHz | Load with `np.load()` |
| `check/*.wav` | int16 mono PCM | 48 kHz | Standard audio file |

---

## Recording Details

- **Date:** November 30, 2026
- **Location:** Via Ortega Garage, 5th floor — 37°25′42″N 122°10′36″W, 113 ft elevation
- **Antenna:** RTL-SDR Blog V3 dipole, pointed 281° W
- **Weather:** Overcast
