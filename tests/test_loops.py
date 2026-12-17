"""Beat-locked loop extraction."""

import numpy as np
import pytest

from fourifordj import extract_loops, onset_envelope
from fourifordj.synth import synth_track

SR = 22050


def test_onset_envelope_peaks_on_beats():
    track = synth_track(sr=SR, seconds=4.0, bpm=120.0)
    env = onset_envelope(track, SR)
    beat_seconds = 60 / 120  # 0.5 s per beat at 120 BPM
    # the first strong flux jump must land within ~1.2 beats of t=0
    strong = np.flatnonzero(env >= 0.6 * env.max())
    first_onset_seconds = strong[0] * 512 / SR  # hop = 512
    assert first_onset_seconds < 1.2 * beat_seconds


def test_loops_are_bar_aligned():
    bpm_true = 120.0
    track = synth_track(sr=SR, seconds=12.0, bpm=bpm_true)
    loops = extract_loops(track, SR, n_bars=4, n_loops=1)
    assert len(loops) == 1
    expected = 4 * 4 * 60 / bpm_true * SR  # 4 bars * 4 beats * sec/beat * sr
    assert abs(len(loops[0]) - expected) < 0.02 * expected  # within 2%


def test_loop_short_track_raises():
    with pytest.raises(ValueError):
        extract_loops(np.zeros(1000), SR, n_bars=4, n_loops=1)
