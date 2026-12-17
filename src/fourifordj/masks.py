"""Frequency-domain masks used to isolate parts of a mix.

Every mask is an array of the same shape as the spectrogram with values in
[0, 1], where 1 means "keep this time-frequency bin". Soft (sigmoid) edges
are used everywhere instead of hard brick-wall cuts: hard cuts smear energy
across neighbouring bins and produce ringing / metallic artifacts.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .stft import STFTConfig

__all__ = [
    "fft_freqs",
    "soft_band_mask",
    "hpss_soft_masks",
    "center_channel_mask",
    "apply_mask",
]

_EPS = 1e-12


def fft_freqs(config: STFTConfig, sr: int) -> np.ndarray:
    """Center frequency (Hz) of every STFT bin."""
    return np.fft.rfftfreq(config.n_fft, d=1.0 / sr)


def soft_band_mask(
    freqs: np.ndarray,
    low: float,
    high: float,
    softness: float = 60.0,
) -> np.ndarray:
    """Soft pass-band mask over ``[low, high]`` Hz.

    ``softness`` is the transition width in Hz (a sigmoid ramp on each edge).
    Shape: ``(n_bins, 1)`` — broadcastable over the frame axis.
    """
    if not 0 <= low < high:
        raise ValueError("require 0 <= low < high")
    with np.errstate(over="ignore"):  # exp saturates to 0/inf at band extremes
        rise = 1.0 / (1.0 + np.exp(-(freqs - low) / max(softness, 1e-9)))
        fall = 1.0 / (1.0 + np.exp((freqs - high) / max(softness, 1e-9)))
    mask = rise * fall
    return mask[:, None]


def hpss_soft_masks(
    magnitude: np.ndarray,
    harmonic_size: tuple[int, int] = (1, 31),
    percussive_size: tuple[int, int] = (17, 1),
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic/percussive source separation (HPSS) via median filtering.

    Tonal content (basslines, pads, vocals) forms horizontal ridges in the
    spectrogram (stable across time) -> a *median filter along time* estimates
    it. Percussion forms vertical ridges (broadband bursts) -> a *median
    filter along frequency* estimates it. The two estimates are combined into
    soft Wiener-style masks ``H**p / (H**p + P**p)`` instead of binary picks,
    which keeps the separation smooth and artifact-light.

    Parameters
    ----------
    magnitude:
        Magnitude spectrogram ``(n_bins, n_frames)``.
    harmonic_size:
        Median-filter footprint along the time axis.
    percussive_size:
        Median-filter footprint along the frequency axis.
    power:
        Wiener exponent (2.0 ≈ energy ratio, higher = more aggressive).

    Returns
    -------
    ``(harmonic_mask, percussive_mask)``; they sum to 1 everywhere.
    """
    if magnitude.ndim != 2:
        raise ValueError("magnitude must be 2-D (bins, frames)")
    harm = median_filter(magnitude, size=harmonic_size, mode="reflect")
    perc = median_filter(magnitude, size=percussive_size, mode="reflect")
    harm_p = harm**power
    perc_p = perc**power
    mask_h = harm_p / (harm_p + perc_p + _EPS)
    return mask_h, 1.0 - mask_h


def center_channel_mask(
    S_left: np.ndarray,
    S_right: np.ndarray,
    sharpness: float = 3.0,
) -> np.ndarray:
    """Mask of phase-coherent (center-panned) content for stereo material.

    Lead vocals are almost always mixed dead-center and arrive identically in
    both channels, while wide elements (reverbs, arps, doubles) cancel in a
    mid/side difference. Bins where ``|L - R|`` is small relative to
    ``|L + R|`` are likely center-panned content.

    Returns a mask in [0, 1] of the same shape as the inputs. For mono input
    (or when called with equal channels) this is all ones.
    """
    mid = 0.5 * (S_left + S_right)
    side = 0.5 * (S_left - S_right)
    coherence = np.abs(mid) / (np.abs(mid) + np.abs(side) + _EPS)  # in [0, 1]
    return np.clip(coherence**sharpness, 0.0, 1.0)


def apply_mask(S: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a [0,1] mask to a complex spectrogram, keeping original phase.

    Masking while retaining the measured phase of each bin is the single most
    important trick for artifact-free iFFT reconstruction: resynthesising
    from magnitude alone (e.g. Griffin-Lim) is what produces the classic
    "underwater" sound.
    """
    if mask.shape[1:] != S.shape[1:]:
        raise ValueError(f"mask shape {mask.shape} incompatible with {S.shape}")
    return S * mask
