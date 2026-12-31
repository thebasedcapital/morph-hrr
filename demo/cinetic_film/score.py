#!/usr/bin/env python3
"""Synthesize cinematic 3-layer stereo score + frame-locked tactile foley for morph-hrr v1.1 (30.0s).

Produces 48 kHz stereo WAV at exact 30.000s (1,440,000 samples) ready for two-pass EBU R128
loudnorm (-14.5 LUFS integrated, -1.5 dBTP). Zero foley during final 1.5s still hold.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 48000
DUR = 30.0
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


def rhodes_voice(t_rel: np.ndarray, freq: float, dur: float, pan: float = 0.0, brightness: float = 1.0) -> np.ndarray:
    """Warm stereo felt-electric piano voice with velocity tine bell and smooth decay."""
    mask = (t_rel >= 0.0) & (t_rel < dur + 1.1)
    out = np.zeros((len(t_rel), 2), dtype=np.float64)
    if not np.any(mask):
        return out
    tr = t_rel[mask]
    att = 1.0 - np.exp(-tr / 0.024)
    rel = np.where(tr > dur, np.exp(-(tr - dur) / 0.48), np.exp(-tr / 4.6))
    env = att * rel

    ph_l = 2.0 * np.pi * (freq - 0.16) * tr
    ph_r = 2.0 * np.pi * (freq + 0.16) * tr
    h2 = 0.24 * brightness * np.exp(-tr / 1.35)
    h3 = 0.075 * brightness * np.exp(-tr / 0.55)
    h4 = 0.028 * brightness * np.exp(-tr / 0.18)
    wave_l = np.sin(ph_l) + h2 * np.sin(2.0 * ph_l) + h3 * np.sin(3.0 * ph_l) + h4 * np.sin(4.0 * ph_l)
    wave_r = np.sin(ph_r) + h2 * np.sin(2.0 * ph_r) + h3 * np.sin(3.0 * ph_r) + h4 * np.sin(4.0 * ph_r)

    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    out[mask, 0] = env * wave_l * g_l
    out[mask, 1] = env * wave_r * g_r
    return out


def sub_bass_voice(t_rel: np.ndarray, freq: float, dur: float) -> np.ndarray:
    """Centered mono-compatible warm analog sub-bass foundation."""
    mask = (t_rel >= 0.0) & (t_rel < dur + 0.6)
    out = np.zeros((len(t_rel), 2), dtype=np.float64)
    if not np.any(mask):
        return out
    tr = t_rel[mask]
    att = 1.0 - np.exp(-tr / 0.045)
    rel = np.where(tr > dur, np.exp(-(tr - dur) / 0.35), np.exp(-tr / 5.5))
    env = att * rel
    ph = 2.0 * np.pi * freq * tr
    sig = (np.sin(ph) + 0.22 * np.sin(2.0 * ph) * np.exp(-tr / 2.2)) * env * 0.707
    out[mask, 0] = sig
    out[mask, 1] = sig
    return out


def glass_pluck(t_rel: np.ndarray, freq: float, pan: float = 0.0) -> np.ndarray:
    """Crystalline harmonic pluck for holographic & Clifford-torus arpeggios."""
    mask = (t_rel >= 0.0) & (t_rel < 0.65)
    out = np.zeros((len(t_rel), 2), dtype=np.float64)
    if not np.any(mask):
        return out
    tr = t_rel[mask]
    att = 1.0 - np.exp(-tr / 0.006)
    env = att * np.exp(-tr / 0.14)
    ph = 2.0 * np.pi * freq * tr
    sig = env * (np.sin(ph) + 0.18 * np.sin(2.0 * ph) * np.exp(-tr / 0.06))
    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    out[mask, 0] = sig * g_l
    out[mask, 1] = sig * g_r
    return out


def add_dry_tick(buf: np.ndarray, t_hit: float, amp: float, pan: float, seed: int, freq_hi: float = 3000.0, decay_s: float = 0.011) -> None:
    idx = int(round(t_hit * SR))
    length = int(round(decay_s * 6 * SR))
    if idx < 0 or idx + length >= len(buf):
        return
    rng = np.random.default_rng(seed)
    t_loc = np.arange(length, dtype=np.float64) / SR
    noise = rng.standard_normal(length)
    click = np.sin(2.0 * np.pi * 210.0 * t_loc) * np.exp(-t_loc / 0.007)
    raw = bandpass(noise, 850.0, freq_hi) * np.exp(-t_loc / decay_s) + 0.38 * click
    raw /= max(1e-6, np.max(np.abs(raw)))
    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    buf[idx : idx + length, 0] += amp * raw * g_l
    buf[idx : idx + length, 1] += amp * raw * g_r


def add_low_thump(buf: np.ndarray, t_hit: float, amp: float, f0: float = 98.0, f1: float = 52.0, decay_s: float = 0.060) -> None:
    idx = int(round(t_hit * SR))
    length = int(round(0.30 * SR))
    if idx < 0 or idx + length >= len(buf):
        return
    t_loc = np.arange(length, dtype=np.float64) / SR
    freq = f1 + (f0 - f1) * np.exp(-t_loc / 0.026)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    att = 1.0 - np.exp(-t_loc / 0.004)
    thump = att * np.sin(phase) * np.exp(-t_loc / decay_s)
    thump = lowpass(thump, 260.0)
    thump /= max(1e-6, np.max(np.abs(thump)))
    buf[idx : idx + length, 0] += amp * thump * 0.707
    buf[idx : idx + length, 1] += amp * thump * 0.707


def add_velvet_sweep(buf: np.ndarray, t_start: float, dur: float, amp: float, pan0: float, pan1: float, seed: int) -> None:
    idx = int(round(t_start * SR))
    length = int(round(dur * SR))
    if idx < 0 or idx + length >= len(buf):
        return
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, length)
    env = np.sin(np.pi * u) ** 1.4
    raw = bandpass(rng.standard_normal(length), 320.0, 1450.0)
    raw /= max(1e-6, np.max(np.abs(raw)))
    pan = pan0 + (pan1 - pan0) * u
    g_l = np.cos((pan + 1.0) * np.pi / 4.0)
    g_r = np.sin((pan + 1.0) * np.pi / 4.0)
    buf[idx : idx + length, 0] += amp * env * raw * g_l
    buf[idx : idx + length, 1] += amp * env * raw * g_r


def synthesize(out_path: Path) -> None:
    t = np.arange(N, dtype=np.float64) / SR
    bed = np.zeros((N, 2), dtype=np.float64)

    # 100 BPM cinematic harmonic progression (0.60s / beat) synchronized to the 5 film beats
    chords = [
        # (start_s, dur_s, bass_midi, chord_midis, gain, brightness)
        (0.00, 5.25, 35, [47, 54, 57, 61, 62], 0.145, 0.85),       # Beat 1: Bm9 tension (BPE fracture)
        (5.40, 2.85, 31, [43, 50, 54, 57, 62], 0.165, 1.05),       # Beat 2A: Gmaj9 lift (Holographic fusion)
        (8.30, 2.95, 38, [50, 57, 61, 64, 66], 0.175, 1.15),       # Beat 2B: Dmaj9 warmth ("network" healed)
        (11.40, 2.30, 28, [40, 52, 55, 59, 62], 0.155, 0.95),      # Beat 3A: Em9 precision (OSC carving)
        (13.75, 3.70, 33, [45, 52, 57, 61, 64, 66], 0.175, 1.15),  # Beat 3B: A13 -> resolve ("rebreakable")
        (17.60, 3.35, 35, [47, 54, 59, 61, 66], 0.185, 1.25),      # Beat 4A: Bm11 dark-ink Clifford torus
        (21.05, 3.25, 31, [43, 50, 55, 59, 64, 66], 0.195, 1.30),  # Beat 4B: Gmaj13#11 Rust AVX2 momentum
        (24.40, 2.85, 33, [45, 52, 55, 59, 64], 0.175, 1.10),      # Beat 5A: A9sus4 33 Lean 4 theorem wave
        (27.35, 2.35, 38, [38, 50, 57, 61, 64, 66], 0.205, 1.05),  # Beat 5B: Dmaj9 home lockup + natural tail
    ]

    for start_s, dur_s, bass_m, notes, gain, bright in chords:
        bed += gain * 0.95 * sub_bass_voice(t - start_s, midi_to_hz(bass_m), dur_s)
        for i, m in enumerate(notes):
            pan = ((i / max(1, len(notes) - 1)) - 0.5) * 0.48
            bed += gain * rhodes_voice(t - start_s, midi_to_hz(m), dur_s, pan=pan, brightness=bright)

    # Driving 100 BPM quarter/eighth pulse (5.4s -> 26.8s)
    pulse_times = np.arange(5.40, 26.90, 0.30)
    arp_scale = [62, 66, 69, 73, 74, 73, 69, 66]
    for k, pt in enumerate(pulse_times):
        # Quarter-note warm Rhodes pulse
        if k % 2 == 0:
            p_note = [50, 54, 57, 61][(k // 2) % 4]
            bed += 0.055 * rhodes_voice(t - pt, midi_to_hz(p_note), 0.18, pan=(((k // 2) % 2) * 2 - 1) * 0.20, brightness=0.8)
        # Eighth-note crystalline holographic shimmer during Beat 2 heal & Beat 4 dark-ink engine
        if (5.80 <= pt <= 10.80) or (17.80 <= pt <= 24.10):
            g_note = arp_scale[k % len(arp_scale)]
            pan = np.sin(k * 0.9) * 0.38
            bed += 0.036 * glass_pluck(t - pt, midi_to_hz(g_note), pan=pan)

    # Warm analog glue + subtle stereo room reflections
    bed = lowpass(bed, 1650.0)
    bed = np.tanh(1.12 * bed)

    wet = np.zeros_like(bed)
    for delay_ms, g in [(21, 0.12), (37, 0.085), (58, 0.055)]:
        d = int(round(delay_ms * SR / 1000.0))
        wet[d:, 0] += g * bed[:-d, 1]
        wet[d:, 1] += g * bed[:-d, 0]
    bed += lowpass(wet, 1900.0)

    fade_in = np.clip(t / 0.04, 0.0, 1.0)
    fade_out = np.where(t > 28.05, np.cos(np.clip((t - 28.05) / 1.95, 0.0, 1.0) * np.pi * 0.5) ** 1.65, 1.0)
    bed *= (fade_in * fade_out)[:, None]

    # --- Frame-locked dry tactile foley (zero foley after 27.45s for clean still hold!) ---
    foley = np.zeros((N, 2), dtype=np.float64)

    # Beat 1: 0.90s (frame 54) vermilion BPE fracture into 4 shards
    for i in range(4):
        add_dry_tick(foley, 0.900 + i * 0.016, amp=0.058 * (0.92 ** i), pan=-0.18 + i * 0.12, seed=101 + i, freq_hi=3600.0, decay_s=0.011)
    add_low_thump(foley, 0.900, amp=0.045, f0=145.0, f1=74.0, decay_s=0.035)
    # 1.85s: wrong completion "main" drop
    add_low_thump(foley, 1.850, amp=0.038, f0=82.0, f1=46.0, decay_s=0.048)

    # Beat 2: 5.45s holographic fusion + 5.85s..6.40s 30-layer cascade + 6.45s "network" lock
    add_velvet_sweep(foley, 5.400, 0.48, amp=0.024, pan0=-0.25, pan1=0.25, seed=201)
    for l_idx in range(0, 30, 2):
        tl = 5.850 + (l_idx / 29.0) * 0.520
        add_dry_tick(foley, tl, amp=0.013, pan=-0.35 + (l_idx / 29.0) * 0.70, seed=220 + l_idx, freq_hi=2900.0, decay_s=0.004)
    add_low_thump(foley, 6.450, amp=0.088, f0=108.0, f1=54.0, decay_s=0.072)
    add_dry_tick(foley, 6.450, amp=0.045, pan=0.18, seed=260, freq_hi=2700.0, decay_s=0.009)

    # Beat 3: 11.45s OSC expansion + 13.00s "un" lift + 13.75s "re" precision surgery lock
    add_velvet_sweep(foley, 11.420, 0.55, amp=0.022, pan0=0.0, pan1=0.0, seed=301)
    add_dry_tick(foley, 13.000, amp=0.042, pan=-0.16, seed=310, freq_hi=3100.0, decay_s=0.008)
    add_dry_tick(foley, 13.750, amp=0.062, pan=-0.12, seed=320, freq_hi=2600.0, decay_s=0.010)
    add_low_thump(foley, 13.750, amp=0.056, f0=124.0, f1=66.0, decay_s=0.042)

    # Beat 4: 17.60s dark-ink waveform curtain L->R + 21.12s / 21.42s Rust AVX2 & 4-bit bar launches
    add_low_thump(foley, 17.600, amp=0.092, f0=88.0, f1=46.0, decay_s=0.098)
    add_velvet_sweep(foley, 17.600, 0.56, amp=0.034, pan0=-0.65, pan1=0.65, seed=401)
    add_dry_tick(foley, 21.120, amp=0.048, pan=-0.20, seed=410, freq_hi=3400.0, decay_s=0.008)
    add_low_thump(foley, 21.120, amp=0.046, f0=116.0, f1=60.0, decay_s=0.038)
    add_dry_tick(foley, 21.420, amp=0.046, pan=0.20, seed=415, freq_hi=3200.0, decay_s=0.008)

    # Beat 5: 24.40s reverse wipe + 24.60s..25.30s 33 Lean 4 proof grid wave + 27.38s TBC emblem lock
    add_velvet_sweep(foley, 24.400, 0.50, amp=0.026, pan0=0.55, pan1=-0.55, seed=501)
    for i in range(33):
        t_tick = 24.600 + (i / 32.0) * 0.700
        pan = -0.45 + ((i % 11) / 10.0) * 0.90
        add_dry_tick(foley, t_tick, amp=0.019, pan=pan, seed=520 + i, freq_hi=2800.0, decay_s=0.0045)
    add_low_thump(foley, 27.380, amp=0.072, f0=96.0, f1=52.0, decay_s=0.068)

    mix = bed + foley
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = mix * (0.86 / peak)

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
