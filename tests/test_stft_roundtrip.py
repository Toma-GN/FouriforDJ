"""The artifact-free reconstruction guarantee: STFT -> iSTFT round trip."""

import numpy as np
import pytest

from fourifordj import STFTConfig, istft, stft

RNG = np.random.default_rng(42)


@pytest.mark.parametrize("n_fft,hop", [(2048, 512), (4096, 1024), (1024, 256)])
def test_roundtrip_matches_input(n_fft, hop):
    sr = 22050
    t = np.arange(2 * sr) / sr
    y = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.1 * RNG.normal(size=len(t))
    cfg = STFTConfig(n_fft=n_fft, hop_length=hop)
    recon = istft(stft(y, cfg), cfg, length=len(y))
    rel_err = np.linalg.norm(recon - y) / np.linalg.norm(y)
    assert rel_err < 1e-6


def test_roundtrip_of_masked_bins_is_exact_on_that_bin():
    """Masking out one *isolated* sinusoid's bin must remove exactly that tone."""
    sr = 22050
    t = np.arange(sr) / sr
    y = np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)
    cfg = STFTConfig(n_fft=4096, hop_length=1024)
    S = stft(y, cfg)
    freqs = np.fft.rfftfreq(cfg.n_fft, d=1.0 / sr)
    mask = np.ones_like(S, dtype=float)
    mask[np.abs(freqs - 440) < 25, :] = 0.0  # covers the Hann mainlobe
    kept = istft(S * mask, cfg, length=len(y))
    # the 440 Hz tone is gone (compare with a pure 1000 Hz reference)
    ref = 0.3 * np.sin(2 * np.pi * 1000 * t)
    # allow edge effects: compare the central half of the signal
    lo, hi = len(y) // 4, 3 * len(y) // 4
    assert np.linalg.norm(kept[lo:hi] - ref[lo:hi]) < 0.05 * np.linalg.norm(ref[lo:hi])


def test_config_validation():
    with pytest.raises(ValueError):
        STFTConfig(n_fft=0)
    with pytest.raises(ValueError):
        STFTConfig(n_fft=1023)
    with pytest.raises(ValueError):
        STFTConfig(n_fft=2048, hop_length=0)
