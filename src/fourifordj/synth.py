"""Synthetic demo track generator.

Builds a small stereo "electronic" track out of pure DSP primitives - bass
line, drum kit, center-panned lead "vocal", and a wide stereo arp - so the
demo (and the tests) need no external audio assets and run anywhere.
"""

from __future__ import annotations

import numpy as np

__all__ = ["synth_track"]


def _adsr(n: int, attack: float, decay: float, sr: int) -> np.ndarray:
    env = np.ones(n)
    a = min(int(attack * sr), n)
    d = min(int(decay * sr), n - a)
    if a:
        env[:a] = np.linspace(0.0, 1.0, a)
    if d:
        env[a : a + d] = np.linspace(1.0, 0.0, d) ** 2
    return env


def _tone(freq: float, dur: float, sr: int, n_harmonics: int = 6) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    out = np.zeros_like(t)
    for h in range(1, n_harmonics + 1):
        out += np.sin(2 * np.pi * freq * h * t) / h**1.5
    return out / max(1.0, np.log1p(n_harmonics))


def _kick(dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    pitch = 110.0 * np.exp(-t * 30.0) + 45.0  # fast downward pitch glide
    body = np.sin(2 * np.pi * np.cumsum(pitch) / sr)
    click = np.random.default_rng(0).normal(0, 0.4, len(t)) * np.exp(-t * 400)
    return (body + click) * np.exp(-t * 8.0)


def _snare(dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    noise = np.random.default_rng(1).normal(0, 1, len(t))
    noise = np.diff(noise, prepend=0.0)  # crude high-pass, makes it snappy
    tone = 0.4 * np.sin(2 * np.pi * 190 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)
    return (0.8 * noise + tone) * np.exp(-t * 18.0)


def _hat(dur: float, sr: int) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    noise = np.random.default_rng(2).normal(0, 1, len(t))
    for _ in range(3):  # cascade differences -> bright, hat-like
        noise = np.diff(noise, prepend=0.0)
    return noise * np.exp(-t * 60.0)


def _place(buf: np.ndarray, start: int, piece: np.ndarray, gain: float = 1.0) -> None:
    end = min(start + len(piece), len(buf))
    if start < len(buf):
        buf[start:end] += gain * piece[: end - start]


def synth_track(sr: int = 44100, seconds: float = 8.0, bpm: float = 120.0) -> np.ndarray:
    """Return a stereo demo track of shape ``(2, n_samples)``.

    Layout per 4-beat bar (120 BPM default):
      * kick on every beat, snare on beats 2 and 4, hats on 8ths
      * bassline: A1 - A1 - C2 - G1, one note per half bar
      * "vocal": vibrato tone around F4, dead center
      * "other": arpeggio (Am pentatonic) hard-panned L/R, plus a wide pad
    """
    rng = np.random.default_rng(7)
    n = int(seconds * sr)
    left = np.zeros(n)
    right = np.zeros(n)

    beat = 60.0 / bpm          # seconds per beat
    eighth = beat / 2          # seconds per 8th note
    n_beats = int(seconds * bpm / 60.0)

    # --- drums ------------------------------------------------------------
    kick, snare, hat = _kick(0.4, sr), _snare(0.3, sr), _hat(0.12, sr)
    for b in range(n_beats):
        _place(left, int(b * beat * sr), kick, 0.9)
        _place(right, int(b * beat * sr), kick, 0.9)
        if b % 4 in (1, 3):
            _place(left, int(b * beat * sr), snare, 0.5)
            _place(right, int(b * beat * sr), snare, 0.5)
        for e in range(2):
            g = 0.25 if e == 0 else 0.15
            _place(left, int((b + e / 2) * beat * sr), hat, g)
            _place(right, int((b + e / 2) * beat * sr), hat, g * 0.8)

    # --- bassline: A1 A1 C2 G1, one note per half bar ----------------------
    bass_notes = [55.0, 55.0, 65.41, 49.0]
    for half in range(int(n_beats * 2)):
        freq = bass_notes[half % len(bass_notes)]
        note = _tone(freq, eighth * 0.9, sr, n_harmonics=8)
        note *= _adsr(len(note), 0.005, 0.15, sr)
        _place(left, int(half * eighth * sr), note, 0.8)
        _place(right, int(half * eighth * sr), note, 0.8)

    # --- "vocal": vibrato tone, dead center --------------------------------
    t = np.arange(n) / sr
    vib = 8.0 * np.sin(2 * np.pi * 5.5 * t)  # +/-8 Hz vibrato at 5.5 Hz
    phrase = np.sin(2 * np.pi * np.cumsum(np.full(n, 349.23) + vib) / sr)  # F4
    phrase += 0.4 * np.sin(2 * np.pi * 2 * 349.23 * t + vib / 8)  # octave overtone
    phrase_env = _adsr(n, 0.4, 1.5, sr)
    breath = rng.normal(0, 0.05, n) * phrase_env  # slight breathiness
    vocal = (phrase + breath) * phrase_env
    # gate it into "phrases" so it reads as a lead line, not a drone
    gate = (np.sin(2 * np.pi * bpm / 60.0 / 8 * t - np.pi / 2) > -0.3).astype(float)
    vocal *= 0.35 * gate
    left += 0.5 * vocal
    right += 0.5 * vocal

    # --- "other": hard-panned arp + wide pad -------------------------------
    scale = [220.0, 261.63, 293.66, 329.63, 392.0]  # A minor pentatonic
    for step in range(int(n_beats * 4)):
        freq = scale[step % len(scale)]
        blip = _tone(freq, eighth * 0.5, sr, n_harmonics=3)
        blip *= _adsr(len(blip), 0.002, 0.08, sr)
        start = int(step * eighth / 2 * sr)
        if step % 2 == 0:
            _place(left, start, blip, 0.35)
        else:
            _place(right, start, blip, 0.35)
    pad = _tone(110.0, seconds, sr, n_harmonics=4) * 0.12
    left += pad * np.linspace(1.0, 0.4, n)
    right += pad * np.linspace(0.4, 1.0, n)  # pad drifts across the field

    mix = np.stack([left, right])
    return mix / np.max(np.abs(mix)) * 0.9
