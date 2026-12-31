#!/usr/bin/env python3
"""
morph-hrr v1.1 — 1:45 (105.000s) Cinetic Studio 3.1 Score & Foley Synthesizer.
Generates a rich, evolving 48 kHz stereo PCM score synced to all 7 narrative acts.
Zero foley after 101.5s; clean musical tail fade before 105.0s.
"""
import math
import struct
import wave
import numpy as np

SR = 48000
DUR = 105.0
N = int(SR * DUR)


def add_stereo(buf, start_s, sig_l, sig_r=None, gain=1.0):
    if sig_r is None:
        sig_r = sig_l
    i0 = int(round(start_s * SR))
    if i0 >= N:
        return
    n = len(sig_l)
    if i0 < 0:
        sig_l = sig_l[-i0:]
        sig_r = sig_r[-i0:]
        i0 = 0
        n = len(sig_l)
    i1 = min(N, i0 + n)
    m = i1 - i0
    if m <= 0:
        return
    buf[i0:i1, 0] += sig_l[:m] * gain
    buf[i0:i1, 1] += sig_r[:m] * gain


def felt_note(freq, dur, vel=0.22, bright=0.4):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / (dur * 0.42))
    env *= np.clip((dur - t) / 0.04, 0.0, 1.0)
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.32 * bright * np.sin(2 * np.pi * freq * 2.0 * t + 0.15)
        + 0.12 * bright * np.sin(2 * np.pi * freq * 3.0 * t + 0.4)
        + 0.04 * bright * np.sin(2 * np.pi * freq * 4.0 * t)
    )
    # gentle felt thump
    thump = 0.08 * np.sin(2 * np.pi * 110 * t) * np.exp(-t / 0.015)
    return (sig * env + thump) * vel


def warm_pad(freqs, dur, amp=0.12, attack=0.9, release=1.4, detune=0.0025):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.clip(t / max(attack, 0.01), 0.0, 1.0) * np.clip((dur - t) / max(release, 0.01), 0.0, 1.0)
    env = env * env * (3.0 - 2.0 * env)
    l = np.zeros(n, dtype=np.float64)
    r = np.zeros(n, dtype=np.float64)
    for k, f in enumerate(freqs):
        ph = k * 0.7
        l += np.sin(2 * np.pi * f * (1.0 - detune) * t + ph)
        l += 0.25 * np.sin(2 * np.pi * f * 2.0 * (1.0 + detune * 0.5) * t + ph)
        r += np.sin(2 * np.pi * f * (1.0 + detune) * t + ph + 0.4)
        r += 0.25 * np.sin(2 * np.pi * f * 2.0 * (1.0 - detune * 0.5) * t + ph + 0.4)
    norm = max(len(freqs), 1)
    return (l / norm) * env * amp, (r / norm) * env * amp


def sub_bass(freq, dur, amp=0.18):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.clip(t / 0.04, 0.0, 1.0) * np.exp(-t / (dur * 0.65)) * np.clip((dur - t) / 0.05, 0.0, 1.0)
    sig = np.sin(2 * np.pi * freq * t) + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t)
    return sig * env * amp


def slice_click(rng, pitch=1400.0, amp=0.22):
    dur = 0.14
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    noise = rng.standard_normal(n) * np.exp(-t / 0.018)
    # simple high-pass via first diff
    hp = np.diff(noise, prepend=0.0)
    tone = np.sin(2 * np.pi * (pitch * np.exp(-t * 14.0)) * t) * np.exp(-t / 0.025)
    sig = (hp * 0.55 + tone * 0.65) * amp
    return sig


def shatter_impact(rng, amp=0.34):
    dur = 0.45
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    low = np.sin(2 * np.pi * (120 * np.exp(-t * 7.0) + 42) * t) * np.exp(-t / 0.11)
    crackle = rng.standard_normal(n) * np.exp(-t / 0.055)
    crackle = np.diff(crackle, prepend=0.0)
    shards = (
        np.sin(2 * np.pi * 1680 * t) * np.exp(-t / 0.04) * 0.35
        + np.sin(2 * np.pi * 2420 * t) * np.exp(-np.maximum(0, t - 0.02) / 0.045) * 0.28
        + np.sin(2 * np.pi * 3190 * t) * np.exp(-np.maximum(0, t - 0.045) / 0.035) * 0.22
    )
    l = (low * 0.8 + crackle * 0.45 + shards * 0.5) * amp
    r = (low * 0.8 + np.roll(crackle, 24) * 0.45 + np.roll(shards, 48) * 0.5) * amp
    return l, r


def chime_lock(freqs, dur=0.75, amp=0.18):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    l = np.zeros(n, dtype=np.float64)
    r = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        delay = idx * 0.028
        td = np.maximum(0.0, t - delay)
        mask = (t >= delay).astype(np.float64)
        env = mask * (1.0 - np.exp(-td / 0.005)) * np.exp(-td / 0.26)
        s = (np.sin(2 * np.pi * f * td) + 0.22 * np.sin(2 * np.pi * f * 2.0 * td)) * env
        pan = 0.5 + 0.22 * ((idx % 2) * 2 - 1)
        l += s * (1.0 - pan * 0.4)
        r += s * (0.6 + pan * 0.4)
    return l * (amp / max(len(freqs), 1)), r * (amp / max(len(freqs), 1))


def curtain_whoosh(rng, dur=0.95, amp=0.22, direction=1):
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    u = t / dur
    env = np.sin(np.pi * u) ** 1.6
    # smooth band-like sweep using cumulative moving avg diff
    raw = rng.standard_normal(n)
    k = 18
    smooth = np.convolve(raw, np.ones(k) / k, mode="same")
    swept = smooth * env
    sub = np.sin(2 * np.pi * (55 + 45 * np.sin(np.pi * u)) * t) * env * 0.55
    pan = u if direction > 0 else (1.0 - u)
    l = (swept * (1.1 - 0.5 * pan) + sub) * amp
    r = (swept * (0.6 + 0.5 * pan) + sub) * amp
    return l, r


def soft_kick(amp=0.18):
    dur = 0.18
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    f = 110 * np.exp(-t * 28.0) + 46.0
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.055) * amp


def soft_hat(rng, amp=0.05):
    dur = 0.045
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.diff(rng.standard_normal(n), prepend=0.0) * np.exp(-t / 0.011)
    return sig * amp


def main():
    rng = np.random.default_rng(20261230)
    buf = np.zeros((N, 2), dtype=np.float64)

    # Subtle archival air bed (fades out cleanly before end)
    air = np.convolve(rng.standard_normal(N), np.ones(32) / 32.0, mode="same") * 0.0045
    t_all = np.arange(N, dtype=np.float64) / SR
    air_env = np.clip(t_all / 1.0, 0.0, 1.0) * np.clip((103.5 - t_all) / 2.0, 0.0, 1.0)
    buf[:, 0] += air * air_env
    buf[:, 1] += np.roll(air, 37) * air_env

    # ==========================================================
    # ACT 1 (0.0s - 16.0s): The Hidden Flaw — intimate C minor
    # ==========================================================
    pl, pr = warm_pad([130.81, 196.00, 311.13], 15.8, amp=0.10, attack=1.4, release=2.0)
    add_stereo(buf, 0.2, pl, pr)
    act1_notes = [
        (0.5, 261.63, 2.4, 0.16), (2.2, 311.13, 2.2, 0.15), (3.8, 392.00, 2.4, 0.16),
        (5.5, 261.63, 2.0, 0.17), (7.2, 293.66, 2.0, 0.15), (8.9, 311.13, 2.2, 0.16),
        (10.8, 261.63, 2.4, 0.17), (12.2, 233.08, 2.2, 0.16), (13.8, 196.00, 2.6, 0.15),
    ]
    for st, fr, du, vl in act1_notes:
        s = felt_note(fr, du, vel=vl, bright=0.35)
        add_stereo(buf, st, s * 0.92, s * 1.08)

    # Slicing foley for "understanding" and "unbreakable"
    for ts in [6.35, 6.55, 8.15, 8.35]:
        c = slice_click(rng, pitch=1550, amp=0.18)
        add_stereo(buf, ts, c)
    # Fracture impact on "One typo shatters the word"
    sl, sr = shatter_impact(rng, amp=0.28)
    add_stereo(buf, 12.6, sl, sr)

    # ==========================================================
    # ACT 2 (16.0s - 33.0s): Watching It Break Live — tense pulse
    # ==========================================================
    pl, pr = warm_pad([130.81, 174.61, 233.08, 311.13], 17.0, amp=0.11, attack=0.8, release=1.5)
    add_stereo(buf, 16.0, pl, pr)
    for k in range(16):
        beat_t = 16.5 + k * 1.0
        if beat_t < 32.5:
            add_stereo(buf, beat_t, sub_bass(65.41 if k % 4 < 2 else 58.27, 0.75, amp=0.14))
            add_stereo(buf, beat_t + 0.5, soft_hat(rng, amp=0.035))
    # Prompt typing subtle taps
    for k in range(8):
        add_stereo(buf, 16.6 + k * 0.14, slice_click(rng, pitch=2100 + k * 60, amp=0.05))
    # 4-shard shatter at 21.0s
    sl, sr = shatter_impact(rng, amp=0.34)
    add_stereo(buf, 21.0, sl, sr)
    for idx, dt in enumerate([0.08, 0.16, 0.24]):
        add_stereo(buf, 21.0 + dt, slice_click(rng, pitch=1200 + idx * 240, amp=0.14))
    # Wrong guess "main" drops below baseline at 27.2s
    add_stereo(buf, 27.2, felt_note(220.0, 2.2, vel=0.20, bright=0.25))
    add_stereo(buf, 27.45, felt_note(174.61, 2.5, vel=0.19, bright=0.22))

    # ==========================================================
    # ACT 3 (33.0s - 50.0s): One Word, One Wave — Eb major bloom
    # ==========================================================
    wl, wr = curtain_whoosh(rng, dur=0.85, amp=0.14, direction=1)
    add_stereo(buf, 33.0, wl, wr)
    pl, pr = warm_pad([155.56, 233.08, 311.13, 392.00, 466.16], 17.0, amp=0.13, attack=1.2, release=1.6)
    add_stereo(buf, 33.2, pl, pr)
    arp3 = [311.13, 392.00, 466.16, 587.33, 622.25, 466.16, 392.00, 587.33]
    for i in range(20):
        t0 = 34.0 + i * 0.78
        if t0 < 49.4:
            n_sig = felt_note(arp3[i % len(arp3)], 1.6, vel=0.13, bright=0.55)
            pan_l = 0.85 if i % 2 == 0 else 1.12
            pan_r = 1.12 if i % 2 == 0 else 0.85
            add_stereo(buf, t0, n_sig * pan_l, n_sig * pan_r)
    # 4 shards fuse into ONE wave at 39.6s
    cl, cr = chime_lock([311.13, 466.16, 622.25, 932.33], dur=1.1, amp=0.22)
    add_stereo(buf, 39.6, cl, cr)
    # "network" snaps onto baseline at 45.4s
    cl, cr = chime_lock([392.00, 466.16, 622.25, 783.99], dur=1.2, amp=0.24)
    add_stereo(buf, 45.4, cl, cr)
    add_stereo(buf, 45.4, sub_bass(77.78, 1.8, amp=0.18))

    # ==========================================================
    # ACT 4 (50.0s - 67.0s): Composable Meaning — Ab major precision
    # ==========================================================
    pl, pr = warm_pad([207.65, 261.63, 311.13, 415.30], 17.0, amp=0.12, attack=0.9, release=1.4)
    add_stereo(buf, 50.0, pl, pr)
    arp4 = [415.30, 523.25, 622.25, 783.99, 622.25, 523.25]
    for i in range(22):
        t0 = 50.6 + i * 0.72
        if t0 < 66.2:
            s = felt_note(arp4[i % len(arp4)], 1.2, vel=0.12, bright=0.62)
            add_stereo(buf, t0, s * (0.9 if i % 2 else 1.1), s * (1.1 if i % 2 else 0.9))
    # "un" lifts at 57.2s
    wl, wr = curtain_whoosh(rng, dur=0.55, amp=0.14, direction=1)
    add_stereo(buf, 57.1, wl, wr)
    # "re" locks at 58.8s
    cl, cr = chime_lock([415.30, 523.25, 622.25, 830.61], dur=0.95, amp=0.25)
    add_stereo(buf, 58.8, cl, cr)
    add_stereo(buf, 58.8, sub_bass(103.83, 1.2, amp=0.17))

    # ==========================================================
    # ACT 5 (67.0s - 88.0s): Dark-Ink Real-World Scale — driving pulse
    # ==========================================================
    wl, wr = curtain_whoosh(rng, dur=1.05, amp=0.26, direction=1)
    add_stereo(buf, 66.9, wl, wr)
    pl, pr = warm_pad([130.81, 196.00, 261.63, 392.00], 21.0, amp=0.13, attack=0.7, release=1.2)
    add_stereo(buf, 67.4, pl, pr)

    beat = 60.0 / 112.0  # ~0.5357s
    t_b = 68.0
    step = 0
    bass_seq = [65.41, 65.41, 77.78, 87.31]
    while t_b < 87.5:
        if step % 2 == 0:
            add_stereo(buf, t_b, soft_kick(amp=0.19))
            b_f = bass_seq[(step // 4) % len(bass_seq)]
            add_stereo(buf, t_b, sub_bass(b_f, beat * 1.6, amp=0.17))
        else:
            add_stereo(buf, t_b, soft_hat(rng, amp=0.055))
        if step % 4 == 2:
            s = felt_note(523.25 if (step // 4) % 2 == 0 else 587.33, 0.55, vel=0.10, bright=0.7)
            add_stereo(buf, t_b, s)
        t_b += beat
        step += 1

    # Language morph pings
    for ts, f in [(69.4, 523.25), (71.6, 587.33), (73.8, 659.25)]:
        cl, cr = chime_lock([f, f * 1.5], dur=0.55, amp=0.18)
        add_stereo(buf, ts, cl, cr)
    # 100% Lossless lock
    cl, cr = chime_lock([523.25, 659.25, 783.99, 1046.5], dur=0.9, amp=0.22)
    add_stereo(buf, 75.0, cl, cr)
    # 5B dual cards + speed bar + under 1 ms radar lock
    wl, wr = curtain_whoosh(rng, dur=0.65, amp=0.16, direction=-1)
    add_stereo(buf, 76.6, wl, wr)
    cl, cr = chime_lock([587.33, 880.0, 1174.66], dur=0.7, amp=0.20)
    add_stereo(buf, 79.8, cl, cr)
    cl, cr = chime_lock([523.25, 783.99, 1046.5], dur=0.8, amp=0.21)
    add_stereo(buf, 83.2, cl, cr)

    # ==========================================================
    # ACT 6 (88.0s - 98.5s): Mathematically Proven — Lean 4 cascade
    # ==========================================================
    wl, wr = curtain_whoosh(rng, dur=0.95, amp=0.22, direction=-1)
    add_stereo(buf, 87.9, wl, wr)
    pl, pr = warm_pad([174.61, 261.63, 329.63, 392.00], 10.6, amp=0.12, attack=0.9, release=1.4)
    add_stereo(buf, 88.2, pl, pr)
    # 33 crystalline harmonic pings across 90.0s - 95.6s
    scale = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66, 1318.5]
    for i in range(33):
        ts = 90.0 + i * 0.165
        f = scale[i % len(scale)]
        s = felt_note(f, 0.45, vel=0.075, bright=0.75)
        pan = (i % 11) / 10.0
        add_stereo(buf, ts, s * (1.2 - 0.6 * pan), s * (0.6 + 0.6 * pan))
    cl, cr = chime_lock([349.23, 523.25, 659.25, 783.99], dur=1.2, amp=0.20)
    add_stereo(buf, 96.0, cl, cr)

    # ==========================================================
    # ACT 7 (98.5s - 105.0s): Monumental TBC Lockup & Still Hold
    # ==========================================================
    pl, pr = warm_pad([130.81, 196.00, 261.63, 329.63, 392.00, 587.33], 6.0, amp=0.15, attack=0.8, release=2.6)
    add_stereo(buf, 98.6, pl, pr)
    add_stereo(buf, 99.4, sub_bass(65.41, 3.8, amp=0.18))
    cl, cr = chime_lock([261.63, 392.00, 523.25, 659.25, 783.99], dur=2.2, amp=0.23)
    add_stereo(buf, 100.4, cl, cr)
    # Zero foley after 101.5s; clean fade to absolute silence by 104.7s
    fade_out = np.clip((104.7 - t_all) / 1.4, 0.0, 1.0)
    fade_out = fade_out * fade_out * (3.0 - 2.0 * fade_out)
    buf[:, 0] *= fade_out
    buf[:, 1] *= fade_out

    # Soft limiter & normalize peak to -2.0 dBFS before loudnorm in build.sh
    buf = np.tanh(buf * 1.15) * 0.88
    peak = float(np.max(np.abs(buf)))
    if peak > 0:
        buf *= 0.78 / peak

    pcm = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
    out_path = "/home/dell/Projects/morph-hrr/demo/cinetic_film/score.wav"
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"Wrote {out_path} ({DUR:.3f}s, {N} samples, peak={peak:.3f})")


if __name__ == "__main__":
    main()
