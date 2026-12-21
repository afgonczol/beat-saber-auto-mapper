"""The conditioning prefix: ``CHAR DIFF NPS STYLE BOMBS WALLS ARCS CHAINS INTENSITY WDENS``.

``NPS`` buckets the difficulty's notes per second and ``STYLE`` buckets the
0 (flowy) .. 1 (technical) slider into ``STYLE_0..4``. ``INTENSITY`` buckets the
0..1 challenge within the difficulty label (0.5 = a typical human map, 1.0 = the
hardest 10%) into ``INTENSITY_0..4``. Each has a ``_NONE`` token for "no
preference": training drops them at random (``drop_style``) so the model works
without them and supports classifier-free guidance. The four flags say whether the
map uses (training) or may use (generation) each object type.

``WDENS`` (version 3, note_v2) buckets the colour notes per beat of this one window,
where ``NPS`` is the whole map's. A window's density mostly follows its music, so with
``NPS`` alone note_v1 treated the map's NPS as a weak hint and fell short at the top
of the Expert+ range (2026-10-29). Training drops it too (``drop_window_density``).

The prefix layout follows the tokenizer version (``vocab.TOKENIZER_VERSION``):
version 1 (note_v0) has no ``INTENSITY`` token, version 2 appends it, version 3 appends
``WDENS``. Pass the model's version to ``prefix_ids``.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass, replace

from bsmapper.interfaces import GenerationRequest
from bsmapper.schema import Beatmap, Characteristic, Difficulty, DifficultyMap
from bsmapper.tokenizer.grid import WINDOW_BEATS
from bsmapper.tokenizer.vocab import (
    INTENSITY_EDGES,
    NOTE_VOCAB,
    NPS_EDGES,
    STYLE_BUCKETS,
    TOKENIZER_VERSION,
    WDENS_EDGES,
    Vocab,
)

PREFIX_GROUPS_V1 = ("CHAR", "DIFF", "NPS", "STYLE", "BOMBS", "WALLS", "ARCS", "CHAINS")
PREFIX_GROUPS_V2 = (*PREFIX_GROUPS_V1, "INTENSITY")
PREFIX_GROUPS = (*PREFIX_GROUPS_V2, "WDENS")
_PREFIX_GROUPS = {1: PREFIX_GROUPS_V1, 2: PREFIX_GROUPS_V2, 3: PREFIX_GROUPS}
PREFIX_LEN = len(PREFIX_GROUPS)


def prefix_len(version: int = TOKENIZER_VERSION) -> int:
    return len(_PREFIX_GROUPS[version])


def nps_bucket(nps: float) -> int:
    return bisect.bisect_right(NPS_EDGES, nps)


def nps_bucket_value(bucket: int) -> float:
    """A representative NPS for a bucket (its midpoint, or the top edge + 1)."""
    lo = NPS_EDGES[bucket - 1] if bucket else 0.0
    hi = NPS_EDGES[bucket] if bucket < len(NPS_EDGES) else lo + 2.0
    return (lo + hi) / 2


def window_density_bucket(notes_per_beat: float) -> int:
    return bisect.bisect_right(WDENS_EDGES, notes_per_beat)


def window_density_bucket_value(bucket: int) -> float:
    """A representative notes per beat for a bucket (its midpoint, or 1.25x the top edge)."""
    lo = WDENS_EDGES[bucket - 1] if bucket else 0.0
    hi = WDENS_EDGES[bucket] if bucket < len(WDENS_EDGES) else lo * 1.5
    return (lo + hi) / 2


_NOTE_HEADS = frozenset(NOTE_VOCAB.ids("NOTE"))


def window_notes_per_beat(body: Sequence[int]) -> float:
    """Colour notes per beat of a 16-beat window body (the ``WDENS`` value in training)."""
    return sum(t in _NOTE_HEADS for t in body) / WINDOW_BEATS


def style_bucket(style: float) -> int:
    return min(int(max(0.0, style) * STYLE_BUCKETS), STYLE_BUCKETS - 1)


def intensity_bucket(intensity: float) -> int:
    return bisect.bisect_right(INTENSITY_EDGES, intensity)


def intensity_bucket_value(bucket: int) -> float:
    """A representative intensity for a bucket (its midpoint)."""
    edges = (0.0, *INTENSITY_EDGES, 1.0)
    return (edges[bucket] + edges[bucket + 1]) / 2


def notes_per_second(
    dmap: DifficultyMap, beatmap: Beatmap, duration_s: float | None = None
) -> float:
    """Colour notes per second, over ``duration_s`` or else from first to last note."""
    if not dmap.notes:
        return 0.0
    if duration_s is None:
        beats = [n.beat for n in dmap.notes]
        duration_s = beatmap.beat_to_seconds(max(beats)) - beatmap.beat_to_seconds(min(beats))
    return len(dmap.notes) / duration_s if duration_s > 0 else 0.0


@dataclass(frozen=True, slots=True)
class Conditioning:
    characteristic: Characteristic
    difficulty: Difficulty
    nps: float | None = None  # None = no preference
    style: float | None = None  # 0 flowy .. 1 technical; None = no preference
    bombs: bool = True
    walls: bool = True
    arcs: bool = True
    chains: bool = True
    intensity: float | None = None  # 0..1 within the label; None = no preference
    window_density: float | None = None  # colour notes per beat in this window (v3)

    @classmethod
    def from_request(cls, request: GenerationRequest) -> Conditioning:
        return cls(
            request.characteristic,
            request.difficulty,
            nps=request.target_nps,
            style=request.style,
            bombs=request.allow_bombs,
            walls=request.allow_obstacles,
            arcs=request.allow_arcs,
            chains=request.allow_chains,
            intensity=request.intensity,
        )

    @classmethod
    def from_map(
        cls,
        dmap: DifficultyMap,
        nps: float | None = None,
        style: float | None = None,
        intensity: float | None = None,
    ) -> Conditioning:
        """Ground-truth conditioning for training; flags say which objects the map uses."""
        return cls(
            dmap.characteristic,
            dmap.difficulty,
            nps=nps,
            style=style,
            bombs=bool(dmap.bombs),
            walls=bool(dmap.obstacles),
            arcs=bool(dmap.arcs),
            chains=bool(dmap.chains),
            intensity=intensity,
        )

    def drop_style(self) -> Conditioning:
        return replace(self, style=None)

    def drop_nps(self) -> Conditioning:
        return replace(self, nps=None)

    def drop_intensity(self) -> Conditioning:
        return replace(self, intensity=None)

    def drop_window_density(self) -> Conditioning:
        return replace(self, window_density=None)

    def prefix_ids(self, vocab: Vocab = NOTE_VOCAB, version: int = TOKENIZER_VERSION) -> list[int]:
        """The prefix in ``version``'s layout (1: no INTENSITY, as note_v0 was trained;
        2: no WDENS, as note_v1 was)."""
        ids = [
            vocab.id("CHAR", self.characteristic),
            vocab.id("DIFF", self.difficulty),
            vocab.id("NPS", None if self.nps is None else nps_bucket(self.nps)),
            vocab.id("STYLE", None if self.style is None else style_bucket(self.style)),
            vocab.id("BOMBS", self.bombs),
            vocab.id("WALLS", self.walls),
            vocab.id("ARCS", self.arcs),
            vocab.id("CHAINS", self.chains),
        ]
        if version >= 2:
            level = None if self.intensity is None else intensity_bucket(self.intensity)
            ids.append(vocab.id("INTENSITY", level))
        if version >= 3:
            wd = self.window_density
            ids.append(vocab.id("WDENS", None if wd is None else window_density_bucket(wd)))
        return ids

    @classmethod
    def from_prefix(cls, ids: Sequence[int], vocab: Vocab = NOTE_VOCAB) -> Conditioning:
        """Read a prefix (any version) back. NPS, style, intensity and window density come
        back as bucket midpoints."""
        groups = tuple(vocab.group(i) for i in ids)
        if groups not in _PREFIX_GROUPS.values():
            raise ValueError(f"not a conditioning prefix: {vocab.names(ids)}")
        values = [vocab.value(i) for i in ids]
        char, diff, nps, style, bombs, walls, arcs, chains = values[:8]
        level = values[8] if len(values) > 8 else None
        wd = values[9] if len(values) > 9 else None
        return cls(
            char,
            diff,
            nps=None if nps is None else nps_bucket_value(nps),
            style=None if style is None else (style + 0.5) / STYLE_BUCKETS,
            bombs=bombs,
            walls=walls,
            arcs=arcs,
            chains=chains,
            intensity=None if level is None else intensity_bucket_value(level),
            window_density=None if wd is None else window_density_bucket_value(wd),
        )
