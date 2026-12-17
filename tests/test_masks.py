"""Mask sanity: values in range, HPSS complementarity, band edges."""

import numpy as np
import pytest

from fourifordj import (
    STFTConfig,
    center_channel_mask,
    fft_freqs,
    hpss_soft_masks,
    soft_band_mask,
)

RNG = np.random.default_rng(0)


def test_hpss_masks_are_complementary_and_bounded():
    mag = np.abs(RNG.normal(size=(257, 100))) + 0.1
    mask_h, mask_p = hpss_soft_masks(mag)
    assert mask_h.shape == mag.shape and mask_p.shape == mag.shape
    assert np.all((mask_h >= 0) & (mask_h <= 1))
    assert np.all((mask_p >= 0) & (mask_p <= 1))
    np.testing.assert_allclose(mask_h + mask_p, 1.0, atol=1e-9)


def test_hpss_separates_ridges_from_bursts():
    """A horizontal ridge -> harmonic; a vertical broadband burst -> percussive."""
    mag = np.zeros((129, 200))
    mag[40, :] = 1.0                      # stable tone across time
    mag[:, 100] = 5.0                     # broadband transient
    mask_h, mask_p = hpss_soft_masks(mag)
    assert mask_h[40, 50] > 0.9           # tone kept in harmonic mask
    assert mask_p[40, 100] > mask_h[40, 100]  # transient line -> percussive


def test_soft_band_mask_shape_and_passband():
    cfg = STFTConfig(n_fft=2048, hop_length=512)
    freqs = fft_freqs(cfg, sr=44100)
    mask = soft_band_mask(freqs, 100.0, 200.0, softness=5.0)
    assert mask.shape == (len(freqs), 1)
    inside = np.abs(freqs - 150.0).argmin()
    outside = np.abs(freqs - 8000.0).argmin()
    assert mask[inside, 0] > 0.99
    assert mask[outside, 0] < 1e-3


def test_center_mask_favors_identical_channels():
    """Rows identical in L/R (center) survive; anti-phase rows (wide) die."""
    A = np.ones((10, 10), dtype=complex)          # identical channels
    B = np.ones((10, 10), dtype=complex)
    B[::2] *= np.exp(1j * np.pi)                  # anti-phase rows = wide content
    mask = center_channel_mask(A, B)
    assert mask.shape == A.shape
    assert mask[1].mean() > 0.9                   # coherent row kept
    assert mask[0].mean() < 0.1                   # anti-phase row suppressed
