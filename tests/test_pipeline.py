"""End-to-end isolation quality on the synthetic mix."""

import numpy as np
import pytest
import soundfile as sf

from fourifordj import STFTConfig, estimate_bpm, isolate_stems
from fourifordj.synth import synth_track

SR = 22050  # lower rate keeps tests fast


@pytest.fixture(scope="module")
def isolated():
    track = synth_track(sr=SR, seconds=6.0, bpm=120.0)
    stems = isolate_stems(track, SR, config=STFTConfig(n_fft=2048, hop_length=512))
    return track, stems


def _band_power(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x.mean(axis=0))) ** 2
    freqs = np.fft.rfftfreq(len(x[0]), d=1.0 / sr)
    band = (freqs >= lo) & (freqs < hi)
    return float(spec[band].sum())


def test_bass_stem_holds_the_low_end(isolated):
    track, stems = isolated
    bass_low = _band_power(stems.bass, SR, 40, 120)
    vocals_low = _band_power(stems.vocals, SR, 40, 120)
    assert bass_low > 3 * vocals_low


def test_vocals_stem_holds_the_lead_tone(isolated):
    track, stems = isolated
    lead = _band_power(stems.vocals, SR, 320, 380)   # F4 = 349 Hz
    lead_in_bass = _band_power(stems.bass, SR, 320, 380)
    assert lead > lead_in_bass


def test_stems_have_same_shape_and_finite(isolated):
    track, stems = isolated
    for _, stem in stems:
        assert stem.shape == track.shape
        assert np.all(np.isfinite(stem))


def test_tempo_detection_is_close():
    track = synth_track(sr=SR, seconds=6.0, bpm=120.0)
    bpm = estimate_bpm(track, SR)
    assert abs(bpm - 120.0) < 3.0


def test_export_roundtrip(tmp_path, isolated):
    from fourifordj import export_stems

    _, stems = isolated
    paths = export_stems(stems, SR, tmp_path, normalize=False)
    assert len(paths) == 4
    by_name = dict(stems)
    for path in paths:
        stem_name = path.stem.removeprefix("stem_")
        data, sr = sf.read(path)
        assert sr == SR
        assert data.shape == by_name[stem_name].T.shape
        np.testing.assert_allclose(data.T, by_name[stem_name], atol=1 / 32768 * 10)
