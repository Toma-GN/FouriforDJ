"""FouriforDJ — Fourier-based stem isolation for DJ workflows."""

from .stft import STFTConfig, stft, istft
from .masks import (
    fft_freqs,
    soft_band_mask,
    hpss_soft_masks,
    center_channel_mask,
    apply_mask,
)
from .isolate import isolate_stems, Stems, export_stems
from .loops import onset_envelope, estimate_bpm, extract_loops, export_loops

__version__ = "0.1.0"

__all__ = [
    "STFTConfig",
    "stft",
    "istft",
    "fft_freqs",
    "soft_band_mask",
    "hpss_soft_masks",
    "center_channel_mask",
    "apply_mask",
    "isolate_stems",
    "Stems",
    "export_stems",
    "onset_envelope",
    "estimate_bpm",
    "extract_loops",
    "export_loops",
]
