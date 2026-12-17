#!/usr/bin/env python3
"""End-to-end demo: synthesize a track, isolate stems, cut beat-locked loops.

Run from the repo root after ``pip install -e .``:

    python demo.py

Everything is written to ``demo_output/``:
    01_track.wav                    the synthetic input mix
    stems/stem_{bass,drums,vocals,other}.wav
    loops/loop_{stem}_{n}.wav       beat-aligned 4-bar loops
    spectrograms.png                before/after spectrogram figure (optional)

The console output includes sanity numbers: how much energy each stem
captured in its "home" frequency band vs. the mix.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from fourifordj import (
    STFTConfig,
    estimate_bpm,
    export_loops,
    export_stems,
    extract_loops,
    isolate_stems,
)
from fourifordj.synth import synth_track

OUT = Path("demo_output")
SR = 44100


def band_energy_ratio(stem: np.ndarray, low: float, high: float) -> float:
    """Fraction of a stem's energy that lies in [low, high] Hz."""
    spectrum = np.fft.rfft(stem.mean(axis=0))
    freqs = np.fft.rfftfreq(len(stem[0]), d=1.0 / SR)
    power = np.abs(spectrum) ** 2
    band = (freqs >= low) & (freqs < high)
    return float(power[band].sum() / (power.sum() + 1e-12))


def main() -> int:
    print("FouriforDJ demo - synthesizing a 12 s, 120 BPM test track...")
    track = synth_track(sr=SR, seconds=12.0, bpm=120.0)
    OUT.mkdir(exist_ok=True)
    sf.write(OUT / "01_track.wav", track.T, SR, subtype="PCM_16")

    bpm = estimate_bpm(track, SR)
    print(f"  detected tempo: {bpm:.1f} BPM (ground truth: 120.0)")

    print("Isolating stems (STFT -> masks -> iSTFT)...")
    config = STFTConfig(n_fft=4096, hop_length=1024)
    stems = isolate_stems(track, SR, config=config)

    stem_files = export_stems(stems, SR, OUT / "stems")
    print("  wrote: " + ", ".join(p.name for p in stem_files))

    # The four masks partition the time-frequency plane, so the stems should
    # add back to (approximately) the original mix.
    recon = sum(s for _, s in stems)
    rel_err = np.linalg.norm(recon - track) / np.linalg.norm(track)
    print(f"  stem-sum vs mix relative error: {rel_err:.4f}")

    print()
    print("Sanity: where did each source's energy end up?")
    checks = [
        ("bass", stems.bass, 20, 150, "bassline is < 150 Hz"),
        ("drums", stems.drums, 4000, 20000, "hats/cymbals are > 4 kHz"),
        ("vocals", stems.vocals, 300, 600, "the lead 'vocal' sits at ~349 Hz"),
    ]
    for name, stem, lo, hi, why in checks:
        print(f"  {name:7s} {band_energy_ratio(stem, lo, hi):6.1%} of energy in "
              f"{lo}-{hi} Hz  ({why})")

    print()
    print("Cutting beat-locked 4-bar loops from bass + drums...")
    stem_map = dict(stems)
    for name in ("bass", "drums"):
        loops = export_loops(
            extract_loops(stem_map[name], SR, n_bars=4, n_loops=1),
            SR,
            OUT / "loops",
            stem_name=name,
        )
        print("  wrote: " + ", ".join(p.name for p in loops))

    try:
        _spectrograms(track, stems)
        print(f"\nWrote {OUT / 'spectrograms.png'} - mix vs isolated stems.")
    except ImportError:
        print("\n(matplotlib not installed - skipping the spectrogram figure; "
              "pip install '.[demo]' to get it)")

    print(f"\nDone. Open {OUT}/ and listen to the stems, or run `python app.py` "
          "for the interactive version.")
    return 0


def _spectrograms(track: np.ndarray, stems) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True, sharey=True)
    mono = {**dict(stems), "mix": track}
    for ax, (name, sig) in zip(axes, mono.items()):
        data = sig.mean(axis=0)
        n_frames = len(data) // 2048
        frames = data[: n_frames * 2048].reshape(n_frames, 2048) * np.hanning(2048)
        spec = np.abs(np.fft.rfft(frames, axis=1)).T
        ax.imshow(20 * np.log10(spec + 1e-6), origin="lower", aspect="auto",
                  vmin=-100, vmax=0, cmap="magma")
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("frequency bins")
    axes[-1].set_xlabel("frames of 2048 samples")
    fig.tight_layout()
    fig.savefig(OUT / "spectrograms.png", dpi=120)


if __name__ == "__main__":
    sys.exit(main())
