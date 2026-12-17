#!/usr/bin/env python3
"""Interactive Gradio demo: upload a track, isolate a stem, listen + download.

Optional dependency - install with:

    pip install '.[demo]'
    python app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "gradio is not installed. Run:  pip install '.[demo]'"
    ) from exc

from fourifordj import STFTConfig, extract_loops, isolate_stems


def isolate(audio: tuple[int, np.ndarray], stem: str, n_bars: int):
    sr, data = audio
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = np.stack([data, data])
    else:
        data = data.T  # gradio gives (n_samples, channels)

    stems = isolate_stems(data, sr, config=STFTConfig(n_fft=4096, hop_length=1024))
    stem_map = dict(stems)

    chosen = stem_map[stem]
    peak = np.max(np.abs(chosen))
    if peak > 0:
        chosen = chosen / peak * 0.89

    # also cut one beat-locked loop from the chosen stem
    loop_path = None
    try:
        loop = extract_loops(chosen, sr, n_bars=int(n_bars), n_loops=1)[0]
        loop_path = Path(tempfile.mkdtemp()) / f"loop_{stem}.wav"
        sf.write(loop_path, loop.T if loop.ndim == 2 else loop, sr, subtype="PCM_16")
    except ValueError:
        pass  # clip too short for a loop - skip it rather than fail the UI

    return (sr, chosen.T), (str(loop_path) if loop_path else None)


with gr.Blocks(title="FouriforDJ - Fourier stem isolation") as demo:
    gr.Markdown(
        "## FouriforDJ\n"
        "STFT -> time-frequency masks (harmonic/percussive, band, center-channel) "
        "-> iSTFT. Pure DSP: upload any track and pull out a stem."
    )
    with gr.Row():
        audio_in = gr.Audio(label="Track", type="numpy")
        with gr.Column():
            stem = gr.Radio(
                ["bass", "drums", "vocals", "other"], value="vocals", label="Stem"
            )
            bars = gr.Slider(1, 8, value=4, step=1, label="Loop length (bars)")
            btn = gr.Button("Isolate", variant="primary")
    with gr.Row():
        audio_out = gr.Audio(label="Isolated stem")
        loop_out = gr.Audio(label="Beat-locked loop from that stem")
    btn.click(isolate, [audio_in, stem, bars], [audio_out, loop_out])

if __name__ == "__main__":
    demo.launch()
