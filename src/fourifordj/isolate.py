"""Full isolation pipeline: mix -> four DJ-friendly stems."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .masks import (
    apply_mask,
    center_channel_mask,
    fft_freqs,
    hpss_soft_masks,
    soft_band_mask,
)
from .stft import STFTConfig, istft, stft

__all__ = ["Stems", "isolate_stems", "export_stems"]

# Rough crossover points (Hz) used to steer the harmonic mask into stems.
BASS_HIGH = 250.0
VOCAL_LOW = 120.0
VOCAL_HIGH = 10_000.0


@dataclass
class Stems:
    """Four stems, each with the same shape/sample rate as the input mix."""

    bass: np.ndarray
    drums: np.ndarray
    vocals: np.ndarray
    other: np.ndarray

    def __iter__(self):
        return iter(
            (
                ("bass", self.bass),
                ("drums", self.drums),
                ("vocals", self.vocals),
                ("other", self.other),
            )
        )


def _to_float_stereo(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        return np.stack([y, y])  # mono: duplicate so masks stay shape-compatible
    if y.ndim == 2 and y.shape[0] == 2:
        return y
    raise ValueError("expected shape (n,) or (2, n)")


def isolate_stems(
    y: np.ndarray,
    sr: int,
    config: STFTConfig | None = None,
    vocal_sharpness: float = 3.0,
) -> Stems:
    """Split a track into bass / drums / vocals / other stems.

    Strategy (pure DSP, no neural networks):

    1. STFT each channel.
    2. Harmonic/percussive soft masks from the magnitude spectrogram.
       Drums ≈ percussive part.
    3. Bass  ≈ harmonic part restricted below ~250 Hz.
    4. Vocals ≈ harmonic part restricted to the vocal band *and* to
       center-panned (phase-coherent) bins — the classic mid-channel trick.
    5. Other = residual mask, so the four masks account for the whole mix.
    """
    config = config or STFTConfig()
    y = _to_float_stereo(y)
    n_samples = y.shape[1]

    S_L = stft(y[0], config)
    S_R = stft(y[1], config)
    magnitude = (np.abs(S_L) + np.abs(S_R)) / 2.0

    mask_harmonic, mask_percussive = hpss_soft_masks(magnitude)

    freqs = fft_freqs(config, sr)
    bass_band = soft_band_mask(freqs, 0.0, BASS_HIGH, softness=40.0)
    vocal_band = soft_band_mask(freqs, VOCAL_LOW, VOCAL_HIGH, softness=300.0)
    center = center_channel_mask(S_L, S_R, sharpness=vocal_sharpness)

    mask_bass = mask_harmonic * bass_band
    # Bass wins below ~250 Hz; multiplying by (1 - mask_bass) keeps the
    # harmonic part a clean partition, so the stems add back to the mix.
    mask_vocals = mask_harmonic * vocal_band * center * (1.0 - mask_bass)
    mask_drums = mask_percussive
    mask_other = np.clip(1.0 - (mask_bass + mask_drums + mask_vocals), 0.0, 1.0)

    def render(mask: np.ndarray) -> np.ndarray:
        left = istft(apply_mask(S_L, mask), config, length=n_samples)
        right = istft(apply_mask(S_R, mask), config, length=n_samples)
        return np.stack([left, right])

    return Stems(
        bass=render(mask_bass),
        drums=render(mask_drums),
        vocals=render(mask_vocals),
        other=render(mask_other),
    )


def export_stems(
    stems: Stems,
    sr: int,
    out_dir: str | Path,
    normalize: bool = True,
) -> list[Path]:
    """Write each stem to ``<out_dir>/stem_<name>.wav`` (16-bit PCM)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, stem in stems:
        data = stem.T  # soundfile wants (n_samples, n_channels)
        if normalize and np.max(np.abs(data)) > 0:
            data = data / np.max(np.abs(data)) * 0.89
        path = out_dir / f"stem_{name}.wav"
        sf.write(path, data, sr, subtype="PCM_16")
        written.append(path)
    return written
