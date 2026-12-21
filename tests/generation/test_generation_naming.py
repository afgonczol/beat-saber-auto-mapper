"""Details at the end of the song name (``naming``), in the pipeline and the config."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from gen_synthetic import FakeAnalyzer

from bsmapper.formats import write_map
from bsmapper.generation import GenerateOptions, Pipeline, naming
from bsmapper.schema import Difficulty

WHEN = datetime(2026, 12, 5, 9, 7)


def suffix(*details: str) -> str:
    return naming.name_suffix(
        details,
        environment="TheWeekndEnvironment",
        model="v2",
        intensity=0.8,
        seed=7,
        created=WHEN,
    )


def test_name_suffix_is_short_and_in_a_fixed_order() -> None:
    assert suffix() == ""
    assert suffix("date", "theme") == "[The Weeknd, Dec 5]"
    assert suffix("time") == "[09:07]"
    every = "[The Weeknd, Dec 5 09:07, v2, int 0.8, seed 7]"
    assert suffix(*naming.NAME_DETAILS) == every


def test_parse_name_details() -> None:
    parse = naming.parse_name_details
    assert parse("Date, theme") == parse(["theme", "date"]) == ("theme", "date")
    assert parse(True) == naming.DEFAULT_NAME_DETAILS
    assert parse(None) == parse(False) == parse("none") == parse("") == parse([]) == ()
    with pytest.raises(ValueError, match="mood"):
        parse("theme,mood")
    with pytest.raises(ValueError, match="list"):
        parse(3)  # type: ignore[arg-type]


def test_configured_name_details(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    assert naming.configured_name_details(cfg) == ()
    cfg.write_text('[generate]\nname_details = ["date", "seed"]\n', "utf-8")
    assert naming.configured_name_details(cfg) == ("date", "seed")
    cfg.write_text('[generate]\nname_details = ["mood"]\n', "utf-8")
    with pytest.raises(ValueError, match="name_details.*mood"):
        naming.configured_name_details(cfg)


def test_suffix_round_trip() -> None:
    text = suffix("theme", "date")
    assert naming.strip_suffix(naming.add_suffix("Song", text), text) == "Song"
    assert naming.add_suffix("Song", "") == naming.strip_suffix("Song", "") == "Song"
    assert naming.strip_suffix("Song [live]", text) == "Song [live]"
    assert naming.strip_suffix(text, text) == text  # never leaves an empty title


def test_model_label() -> None:
    assert naming.model_label(Path("checkpoints/note_v2/best.pt")) == "v2"
    assert naming.model_label(None, "stub") == "stub"


class MapOnlyPipeline(Pipeline):
    """Writes the map files only (no ffmpeg)."""

    def package(self, song, beatmap, map_dir, zip_path=None, version="v3"):
        write_map(beatmap, map_dir, version)
        return map_dir


def test_pipeline_names_the_map_and_its_folder(tmp_path: Path) -> None:
    song = tmp_path / "Justin Timberlake - SexyBack.mp3"
    song.write_bytes(b"not decoded")
    pipeline = MapOnlyPipeline(analyzer=FakeAnalyzer(duration=20.0))
    options = {"difficulties": [Difficulty.HARD], "seed": 3}

    plain = pipeline.run(song, tmp_path, GenerateOptions(**options), zip_output=False)
    assert plain.beatmap.song_name == "SexyBack" and pipeline.last_name_suffix == ""

    opts = GenerateOptions(**options, name_details=("theme", "model", "seed"))
    named = pipeline.run(song, tmp_path, opts, zip_output=False)
    label = naming.environment_label(named.beatmap.environment)
    assert named.beatmap.song_name == f"SexyBack [{label}, stub, seed 3]"
    assert named.song.title == "SexyBack"
    assert named.map_dir.name == f"SexyBack [{label}, stub, seed 3] - Justin Timberlake"
    # Only the name differs, and the plain version was not replaced.
    assert named.beatmap.environment == plain.beatmap.environment
    assert plain.map_dir.is_dir() and plain.map_dir != named.map_dir
