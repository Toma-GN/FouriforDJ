# FouriforDJ 🎛️

**Fourier-based stem isolation for DJ workflows** — split any track into
`bass / drums / vocals / other` with pure DSP (no neural nets), verify the
reconstruction quality with unit tests, and export **beat-locked loops**
ready to drop on a deck.

```
track ──► STFT ──► time-frequency masks ──► iSTFT ──► stems ──► loops
                    ├─ harmonic/percussive (median-filter HPSS)
                    ├─ soft frequency bands (sigmoid edges)
                    └─ center-channel coherence (vocal pickup)
```

## Why this is artifact-light

Three decisions do most of the work (each one is the difference between
"clean stem" and "underwater gurgle"):

1. **COLA framing** — Hann window at 75% overlap, so the analysis/synthesis
   round trip is exact to float precision (asserted by a test: relative
   error < 1e-6).
2. **Original phase is kept** — masks scale the complex spectrum; we never
   resynthesise from magnitude alone (that's what Griffin-Lim-style
   pipelines need, and it sounds watery).
3. **Soft masks** — sigmoid band edges and Wiener-style harmonic/percussive
   masks (`H²/(H²+P²)`), never brick-wall 0/1 cuts, so no ringing or
   "musical noise".

## Quickstart (recruiter-friendly, ~60 seconds)

```bash
git clone https://github.com/Toma-GN/FouriforDJ.git
cd FouriforDJ
pip install -e '.[demo]'
python demo.py        # synthesizes a test track, isolates stems, cuts loops
pytest -q             # 17 checks incl. the reconstruction guarantee
python app.py         # optional: interactive browser demo (Gradio)
```

`demo.py` needs **no audio files** — it synthesizes a 12 s, 120 BPM stereo
track (kick/snare/hats, a sub bassline, a center-panned lead "vocal", and a
wide arp/pad), then prints sanity numbers like:

```
detected tempo: 120.1 BPM (ground truth: 120.0)
stem-sum vs mix relative error: 0.019
bass    98.1% of energy in 20-150 Hz  (bassline is < 150 Hz)
drums   39.3% of energy in 4000-20000 Hz  (hats/cymbals are > 4 kHz)
vocals  57.9% of energy in 300-600 Hz  (the lead 'vocal' sits at ~349 Hz)
```

All output lands in `demo_output/` — the mix, four stems, two beat-locked
4-bar loops, and a `spectrograms.png` comparing mix vs stems.

## How the isolation works

| Stem | Mask |
|---|---|
| **drums** | percussive half of an HPSS split: median filter along frequency (percussion = vertical broadband ridges) |
| **bass** | harmonic half (median filter along time) ∧ soft low-pass < 250 Hz |
| **vocals** | harmonic ∧ vocal band (120 Hz–10 kHz) ∧ **center-channel coherence** `\|L+R\|` vs `\|L−R\|` — lead vocals are mixed dead-center |
| **other** | residual mask, so the four masks partition the time-frequency plane (the stems add back to the mix — also tested) |

Tempo for the loops is estimated by autocorrelating the onset envelope
(spectral flux), with parabolic peak interpolation for sub-frame precision;
loops are then cut on the beat grid, anchored at the strongest onset.

## Project layout

```
src/fourifordj/
  stft.py      framing, STFT/iSTFT (weighted overlap-add, COLA-checked)
  masks.py     band / HPSS / center-channel masks
  isolate.py   mix -> 4 stems pipeline + WAV export
  loops.py     onset envelope, BPM estimate, beat-locked loop slicing
  synth.py     deterministic synthetic test track (no assets needed)
demo.py        one-command end-to-end demo
app.py         Gradio UI: upload a track, isolate a stem, get a loop
tests/         round-trip, mask, pipeline-quality and loop tests
.github/       CI: pytest + demo run on every push (artifacts uploaded)
```

## Honest limitations

This is classical masking, not a neural separator — on dense real-world
mixes expect some bleed between stems (the bass gets muddy when the kick
carries pitch, for example). For production-grade separation, the same
pipeline structure applies but you'd swap the hand-crafted masks for a
network's soft masks (e.g. Demucs). The STFT/iSTFT core, phase handling and
loop exporter here stay exactly the same.

## License

MIT
