"""Audio ingestion, framing and the (inverse) Short-Time Fourier Transform.

Design notes
------------
* Frames are taken with a Hann window and 75% overlap (``hop = n_fft // 4``),
  which satisfies the Collected-OverLap-Add (COLA) condition for a Hann
  window, so a plain STFT -> iSTFT round trip reconstructs the input to
  within floating-point noise.
* Reconstruction normalises by the sum of *squared* windows (weighted
  overlap-add, WOLA). This also makes reconstruction of a *modified*
  spectrogram artifact-free apart from the unavoidable edge frames, because
  the normalisation term is the true synthesis envelope rather than an
  assumed constant.
* Everything is offline (no streaming), which keeps the transform simple and
  unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, rfft

__all__ = ["STFTConfig", "stft", "istft"]


@dataclass(frozen=True)
class STFTConfig:
    """Framing parameters for the STFT.

    ``n_fft`` trades frequency resolution against time smearing: larger is
    better for isolating bass notes, smaller keeps drum transients tight.
    """

    n_fft: int = 4096
    hop_length: int = 1024
    window: str = "hann"

    def __post_init__(self) -> None:
        if self.n_fft <= 0 or self.n_fft % 2 != 0:
            raise ValueError("n_fft must be a positive even number")
        if not 0 < self.hop_length <= self.n_fft:
            raise ValueError("hop_length must satisfy 0 < hop_length <= n_fft")

    @property
    def window_samples(self) -> np.ndarray:
        """The periodic analysis/synthesis window."""
        if self.window != "hann":
            raise ValueError(f"unsupported window: {self.window!r}")
        n = np.arange(self.n_fft)
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.n_fft)


def _frame(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Slice a 1-D signal into overlapping frames, reflect-padded at edges.

    Returns an array of shape ``(n_frames, n_fft)``.
    """
    pad = n_fft // 2
    if len(y) < 2:
        raise ValueError("signal too short to frame")
    y_padded = np.pad(y, (pad, pad), mode="reflect")
    n_frames = 1 + (len(y_padded) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return y_padded[idx]


def stft(y: np.ndarray, config: STFTConfig) -> np.ndarray:
    """Short-Time Fourier Transform.

    Parameters
    ----------
    y:
        1-D mono signal.
    config:
        Framing parameters.

    Returns
    -------
    Complex spectrogram of shape ``(1 + n_fft // 2, n_frames)``.
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    frames = _frame(y, config.n_fft, config.hop_length) * config.window_samples
    # (n_frames, bins) -> (bins, n_frames): time axis last, like librosa
    return rfft(frames, axis=1).T


def istft(
    S: np.ndarray,
    config: STFTConfig,
    length: int | None = None,
) -> np.ndarray:
    """Inverse STFT via weighted overlap-add.

    Parameters
    ----------
    S:
        Complex spectrogram of shape ``(1 + n_fft // 2, n_frames)`` — this may
        be a masked/modified version of an ``stft`` output.
    config:
        Must match the config used for the forward transform.
    length:
        Trim/pad the output to exactly this many samples (pass the original
        signal length to undo the transform's edge padding).
    """
    S = np.asarray(S)
    if S.shape[0] != config.n_fft // 2 + 1:
        raise ValueError(
            f"expected {config.n_fft // 2 + 1} frequency bins, got {S.shape[0]}"
        )
    win = config.window_samples
    frames = irfft(S.T, n=config.n_fft, axis=1) * win  # (n_frames, n_fft)

    hop = config.hop_length
    total = (frames.shape[0] - 1) * hop + config.n_fft
    y = np.zeros(total)
    envelope = np.zeros(total)
    window_sq = win * win
    for i in range(frames.shape[0]):
        start = i * hop
        y[start : start + config.n_fft] += frames[i]
        envelope[start : start + config.n_fft] += window_sq

    # WOLA normalisation; guard against silence at the extreme edges.
    y /= np.maximum(envelope, 1e-12)

    # Drop the leading analysis pad; the trailing pad is only trimmed as far
    # as the requested/default output length requires (the last frames
    # legitimately extend past the end of the input signal).
    pad = config.n_fft // 2
    out_len = length if length is not None else total - config.n_fft
    y = y[pad : min(pad + out_len, total)]
    if len(y) < out_len:
        y = np.pad(y, (0, out_len - len(y)))
    return y
