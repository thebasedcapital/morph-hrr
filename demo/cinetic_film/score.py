#!/usr/bin/env python3
"""Synthesize minimalist stereo score + frame-accurate dry tactile foley for morph-hrr launch film.

Produces 48 kHz 24-bit/float-normalized stereo WAV at exact 24.000s (1,152,000 samples).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 48000
DUR = 24.0
N = int(round(SR * DUR))


def lowpass(sig: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, min(0.95, cutoff_hz / (0.5 * SR)), btype="low")
    return filtfilt(b, a, sig, axis=0)


def bandpass(sig: np.ndarray, lo_hz: float, hi_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    b, a = butter(order, [max(1e-4, lo_hz / nyq), min(0.95, hi_hz / nyq)], btype="band")
    return filtfilt(b, a, sig, axis=0)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def rhodes_voice(t_rel: np.ndarray, freq: float, dur: float, pan: float = 0.0) -> np.ndarray:
    """Warm electric-piano / soft analog pad voice with subtle detune and gentle decay."""
    mask = (t_rel >= 0.0) & (t_rel < dur + 0.8)
    out = np.zeros((len(t_rel), 2), dtype=np.float64)
    if not np.any(mask):
        return out
    tr = t_rel[mask]
    # Smooth attack (35ms), warm sustain + gentle exponential tail
    att = 1.0 - np.exp(-tr / 0.035)
    rel = np.where(tr > dur, np.exp(-(tr - dur) / 0.42), np.exp(-tr / 4.8))
    env = att * rel

    # Slight L/R detune (mono-safe because small Hz offset)
    ph_l = 2.0 * np.pi * (freq - 0.14) * tr
    ph_r = 2.0 * np.pi * (freq + 0.14) * tr
    # Warm fundamental + gentle 2nd + soft 3rd harmonic
    wave_l = np.sin(ph_l) + 0.19 * np.sin(2.0 * ph_l) * np.exp(-tr / 1.4) + 0.05 * np.sin(3.0 * ph_l) * np.exp(-tr / 0.6)
    wave_r = np.sin(ph_r) + 0.19 * np.sin(2.0 * ph_r) * np.exp(-tr / 1.4) + 0.05 * np.sin(3.0 * ph_r) * np.exp(-tr / 0.6)

    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    out[mask, 0] = env * wave_l * g_l
    out[mask, 1] = env * wave_r * g_r
    return out


def add_dry_tick(buf: np.ndarray, t_hit: float, amp: float, pan: float, seed: int, freq_hi: float = 2800.0, decay_s: float = 0.012) -> None:
    idx = int(round(t_hit * SR))
    length = int(round(decay_s * 6 * SR))
    if idx < 0 or idx + length >= len(buf):
        return
    rng = np.random.default_rng(seed)
    t_loc = np.arange(length, dtype=np.float64) / SR
    noise = rng.standard_normal(length)
    click = np.sin(2.0 * np.pi * 190.0 * t_loc) * np.exp(-t_loc / 0.008)
    raw = bandpass(noise, 900.0, freq_hi) * np.exp(-t_loc / decay_s) + 0.35 * click
    raw /= max(1e-6, np.max(np.abs(raw)))
    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    buf[idx : idx + length, 0] += amp * raw * g_l
    buf[idx : idx + length, 1] += amp * raw * g_r


def add_low_thump(buf: np.ndarray, t_hit: float, amp: float, f0: float = 96.0, f1: float = 54.0, decay_s: float = 0.055) -> None:
    idx = int(round(t_hit * SR))
    length = int(round(0.26 * SR))
    if idx < 0 or idx + length >= len(buf):
        return
    t_loc = np.arange(length, dtype=np.float64) / SR
    freq = f1 + (f0 - f1) * np.exp(-t_loc / 0.025)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    att = 1.0 - np.exp(-t_loc / 0.004)
    thump = att * np.sin(phase) * np.exp(-t_loc / decay_s)
    thump = lowpass(thump, 280.0)
    thump /= max(1e-6, np.max(np.abs(thump)))
    buf[idx : idx + length, 0] += amp * thump * 0.707
    buf[idx : idx + length, 1] += amp * thump * 0.707


def synthesize(out_path: Path) -> None:
    t = np.arange(N, dtype=np.float64) / SR
    bed = np.zeros((N, 2), dtype=np.float64)

    # Warm minimalist harmonic progression in D major / B minor (100 BPM = 0.6s/beat)
    chords = [
        # (start_s, dur_s, midi_notes, gain)
        (0.00, 4.10, [47, 54, 57, 61, 62], 0.16),      # Bm9 (Beat 1)
        (4.30, 2.30, [43, 50, 54, 57, 59], 0.18),      # Gmaj9 (Beat 2 lift)
        (6.60, 2.50, [50, 57, 61, 64, 66], 0.18),      # Dmaj9 (Beat 2 hold)
        (9.20, 1.95, [40, 52, 55, 59, 62], 0.16),      # Em9 (Beat 3 surgery setup)
        (11.20, 3.30, [45, 52, 57, 61, 64, 66], 0.18), # A13sus -> resolve (Beat 3 lock)
        (14.60, 2.20, [47, 54, 59, 61, 66], 0.19),     # Bm11 (Beat 4 dark-ink switch)
        (16.80, 2.35, [43, 50, 55, 59, 66], 0.19),     # Gmaj9 (Beat 4 bars)
        (19.20, 3.45, [38, 50, 57, 61, 64, 66], 0.21), # Dmaj9 (Beat 5 home + tail)
    ]

    for start_s, dur_s, notes, gain in chords:
        for i, m in enumerate(notes):
            pan = ((i / max(1, len(notes) - 1)) - 0.5) * 0.42
            bed += gain * rhodes_voice(t - start_s, midi_to_hz(m), dur_s, pan=pan)

    # Subtle muted pulse at 100 BPM (every 0.6s from 4.3s to 21.1s, skipping first & final tail)
    pulse_times = np.arange(4.30, 21.20, 0.60)
    pulse_pitches = [50, 54, 57, 61]
    for k, pt in enumerate(pulse_times):
        note = pulse_pitches[k % len(pulse_pitches)]
        bed += 0.065 * rhodes_voice(t - pt, midi_to_hz(note), 0.18, pan=((k % 2) * 2 - 1) * 0.18)

    # Smooth low-pass warmth + subtle early reflections
    bed = lowpass(bed, 1150.0)
    bed = np.tanh(1.15 * bed)

    # Subtle room reflection tail (short non-muddy taps)
    wet = np.zeros_like(bed)
    for delay_ms, g in [(19, 0.11), (34, 0.08), (53, 0.05)]:
        d = int(round(delay_ms * SR / 1000.0))
        wet[d:, 0] += g * bed[:-d, 1]
        wet[d:, 1] += g * bed[:-d, 0]
    bed += lowpass(wet, 1650.0)

    # Master musical fade-in (0.04s) and natural final decay (22.3s - 24.0s)
    fade_in = np.clip(t / 0.04, 0.0, 1.0)
    fade_out = np.where(t > 22.25, np.cos(np.clip((t - 22.25) / 1.75, 0.0, 1.0) * np.pi * 0.5) ** 1.6, 1.0)
    bed *= (fade_in * fade_out)[:, None]

    # --- Dry tactile foley (exact frame attacks, ~-18 dB under bed, ZERO SFX on ending!) ---
    foley = np.zeros((N, 2), dtype=np.float64)

    # 0.85s (frame 51): crisp dry paper/tick fracture (4 fragments)
    for i in range(4):
        add_dry_tick(foley, 0.850 + i * 0.014, amp=0.048 * (0.92 ** i), pan=-0.12 + i * 0.08, seed=101 + i, freq_hi=3400.0, decay_s=0.010)
    add_low_thump(foley, 0.850, amp=0.032, f0=140.0, f1=78.0, decay_s=0.028)

    # 5.50s (frame 330): soft low warm lock-in thump when "network" snaps onto baseline
    add_low_thump(foley, 5.500, amp=0.075, f0=102.0, f1=54.0, decay_s=0.065)

    # 11.20s (frame 672): subtle tactile mechanical click when "re" locks into "happy"
    add_dry_tick(foley, 11.200, amp=0.052, pan=0.0, seed=303, freq_hi=2400.0, decay_s=0.009)
    add_low_thump(foley, 11.200, amp=0.040, f0=128.0, f1=72.0, decay_s=0.032)

    # 14.60s (frame 876): soft low filtered pulse on dark-ink curtain crossing
    add_low_thump(foley, 14.600, amp=0.080, f0=86.0, f1=48.0, decay_s=0.095)

    # 19.45s (frame 1167): ultra-quiet dry cascaded micro-ticks across 33 Lean 4 proof ticks (0.70s)
    for i in range(33):
        t_tick = 19.450 + (i / 32.0) * 0.700
        pan = -0.35 + (i / 32.0) * 0.70
        add_dry_tick(foley, t_tick, amp=0.016, pan=pan, seed=500 + i, freq_hi=2600.0, decay_s=0.004)

    mix = bed + foley
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = mix * (0.85 / peak)

    pcm16 = np.clip(np.round(mix * 32767.0), -32768, 32767).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_path), SR, pcm16)
    print(f"Wrote {out_path} ({len(pcm16)} samples, {DUR:.2f}s, {SR} Hz stereo)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "score.wav")
    args = parser.parse_args()
    synthesize(args.out)


if __name__ == "__main__":
    main()
