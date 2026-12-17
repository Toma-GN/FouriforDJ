"""Beat-locked loop extraction — turn any stem into bar-length DJ loops.

The tempo is estimated from the *onset envelope* (spectral flux of the
magnitude spectrogram) via autocorrelation, so loops land on the beat grid
instead of on arbitrary sample boundaries.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .stft import STFTConfig, stft

__all__ = ["onset_envelope", "estimate_bpm", "extract_loops", "export_loops"]

_MIN_BPM = 70.0
_MAX_BPM = 180.0


def onset_envelope(y: np.ndarray, sr: int, config: STFTConfig | None = None) -> np.ndarray:
    """Half-wave rectified spectral flux, one value per hop frame."""
    config = config or STFTConfig(n_fft=2048, hop_length=512)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    mag = np.abs(stft(y, config))
    diff = np.diff(mag, axis=1)
    return np.clip(diff, 0.0, None).mean(axis=0)


def estimate_bpm(
    y: np.ndarray,
    sr: int,
    config: STFTConfig | None = None,
    min_bpm: float = _MIN_BPM,
    max_bpm: float = _MAX_BPM,
) -> float:
    """Estimate tempo in BPM by autocorrelating the onset envelope.

    Returns a float; on a clean 120 BPM signal this lands within ~1 BPM.
    """
    config = config or STFTConfig(n_fft=2048, hop_length=512)
    env = onset_envelope(y, sr, config)
    env = env - env.mean()
    if len(env) < 8 or np.allclose(env, 0):
        raise ValueError("signal is too short or has no rhythmic content")

    frames_per_sec = sr / config.hop_length
    env_ac = np.correlate(env, env, mode="full")[len(env) - 1 :]
    env_ac /= env_ac[0] + 1e-12

    lags = np.arange(len(env_ac))
    bpms = 60.0 * frames_per_sec / np.maximum(lags, 1)
    valid = (bpms >= min_bpm) & (bpms <= max_bpm)
    if not valid.any():
        raise ValueError("no autocorrelation peak inside the BPM search range")

    best_lag = int(lags[valid][np.argmax(env_ac[valid])])
    # Parabolic interpolation around the peak refines the lag to sub-frame
    # precision, which matters because one frame error = several BPM.
    if 1 <= best_lag < len(env_ac) - 1:
        y0, y1, y2 = env_ac[best_lag - 1 : best_lag + 2]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            best_lag = best_lag + 0.5 * (y0 - y2) / denom
    return float(60.0 * frames_per_sec / best_lag)


def _first_strong_onset(env: np.ndarray) -> int:
    """Frame index of the first onset that is at least 60% of the max."""
    threshold = 0.6 * env.max()
    hits = np.flatnonzero(env >= threshold)
    return int(hits[0]) if len(hits) else 0


def extract_loops(
    y: np.ndarray,
    sr: int,
    n_bars: int = 4,
    beats_per_bar: int = 4,
    n_loops: int = 2,
    skip_first_bars: int = 0,
) -> list[np.ndarray]:
    """Cut ``n_loops`` beat-aligned loops of ``n_bars`` bars from a signal.

    Loop boundaries are placed on the estimated beat grid, anchored at the
    strongest early onset, so each loop starts (almost) exactly on a beat —
    the property that makes a loop usable on a DJ deck.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    config = STFTConfig(n_fft=2048, hop_length=512)

    bpm = estimate_bpm(y, sr, config)
    env = onset_envelope(y, sr, config)
    hop_samples = config.hop_length
    beat_samples = 60.0 / bpm * sr

    anchor_frame = _first_strong_onset(env) + skip_first_bars * beats_per_bar
    anchor_sample = int(anchor_frame * hop_samples)

    loop_len = int(round(n_bars * beats_per_bar * beat_samples))
    loops = []
    for i in range(n_loops):
        start = anchor_sample + i * loop_len
        end = start + loop_len
        if end > len(y):
            break
        loops.append(y[start:end])
    if not loops:
        raise ValueError("track too short for even one loop at the estimated tempo")
    return loops


def export_loops(
    loops: list[np.ndarray],
    sr: int,
    out_dir: str | Path,
    stem_name: str = "mix",
) -> list[Path]:
    """Write loops as ``<out_dir>/loop_<stem>_<i>.wav`` (16-bit PCM)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, loop in enumerate(loops):
        data = loop.T if loop.ndim == 2 else loop
        path = out_dir / f"loop_{stem_name}_{i}.wav"
        sf.write(path, data, sr, subtype="PCM_16")
        written.append(path)
    return written
