"""note_v2's per-window targets (``density.window_targets``)."""

from __future__ import annotations

import numpy as np
import pytest

from bsmapper.generation.density import (
    FLUX_COLUMN,
    WINDOW_SHAPE_RANGE,
    Loudness,
    window_targets,
)

W = 384  # ticks per window


def song(flux: list[float], silent: tuple[int, ...] = ()) -> tuple[np.ndarray, Loudness]:
    feats = np.zeros((len(flux) * W, 83), dtype=np.float32)
    rms = np.full(len(flux) * W, 0.6)
    for k, f in enumerate(flux):
        feats[k * W : (k + 1) * W, FLUX_COLUMN] = f
        if k in silent:
            rms[k * W : (k + 1) * W] = 0.0
    feats[:, -1] = rms
    return feats, Loudness(rms)


def test_targets_follow_flux_and_average_the_wanted_nps() -> None:
    flux = [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 5.0, 0.5]
    feats, loud = song(flux, silent=(0,))
    secs = np.full(len(flux), 8.0)  # 120 BPM: 16 beats = 8 s
    t = window_targets(feats, secs, 5.0, loud)
    assert t[0] == 0.0  # silence gets no notes
    notes = t * 16
    assert notes[1:].sum() / secs[1:].sum() == pytest.approx(5.0)  # the song averages 5 NPS
    order = np.argsort(np.array(flux[1:]), kind="stable")
    assert np.all(np.diff(notes[1:][order]) >= -1e-9)  # more flux, never fewer notes
    shape = notes[1:] / (5.0 * 8.0)
    assert shape.std() / shape.mean() == pytest.approx(0.26, abs=0.08)  # human-like spread
    assert shape.max() / shape.mean() <= WINDOW_SHAPE_RANGE[1] + 0.2


def test_flat_or_silent_songs() -> None:
    feats, loud = song([1.0] * 4)
    t = window_targets(feats, np.full(4, 8.0), 4.0, loud)
    assert t == pytest.approx(np.full(4, 4.0 * 8.0 / 16))
    feats, loud = song([1.0] * 3, silent=(0, 1, 2))
    assert not window_targets(feats, np.full(3, 8.0), 4.0, loud).any()
