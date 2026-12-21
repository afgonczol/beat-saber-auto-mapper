"""Optional details at the end of a map's song name, to tell versions of a song apart.

``SexyBack`` becomes ``SexyBack [Lizzo, Dec 21]``. Which details to add comes from the CLI
(``--name-details``), the web UI, or ``[generate] name_details`` in ``~/.bsmapper/config.toml``;
none are added by default. The game lists maps by song name and bsmapper installs them in a
folder of that name, so versions with different details sit side by side.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

NameDetail = Literal["theme", "date", "time", "model", "intensity", "seed"]
NAME_DETAILS: tuple[NameDetail, ...] = get_args(NameDetail)  # also the order in the name
DEFAULT_NAME_DETAILS: tuple[NameDetail, ...] = ("theme", "date")


def parse_name_details(value: str | bool | Iterable[str] | None) -> tuple[NameDetail, ...]:
    """The chosen details in ``NAME_DETAILS`` order.

    Takes a list or a comma-separated string of names; true means ``DEFAULT_NAME_DETAILS``,
    and false, None, "" or "none" mean no details. Raises ValueError for anything else.
    """
    if value is None or isinstance(value, bool):
        return DEFAULT_NAME_DETAILS if value else ()
    if not isinstance(value, (str, list, tuple, set, frozenset)):
        raise ValueError(f"name details must be a list of names, not {value!r}")
    items = value.split(",") if isinstance(value, str) else value
    names = {str(item).strip().lower() for item in items} - {"", "none"}
    if unknown := sorted(names - set(NAME_DETAILS)):
        raise ValueError(
            f"unknown name detail {', '.join(unknown)}; choose from {', '.join(NAME_DETAILS)}"
        )
    return tuple(d for d in NAME_DETAILS if d in names)


def configured_name_details(path: Path | None = None) -> tuple[NameDetail, ...]:
    """``[generate] name_details`` from ``~/.bsmapper/config.toml``, or none."""
    from bsmapper.generation.install import config_path

    cfg = path or config_path()
    if not cfg.is_file():
        return ()
    with cfg.open("rb") as f:
        value = tomllib.load(f).get("generate", {}).get("name_details")
    try:
        return parse_name_details(value)
    except ValueError as exc:
        raise ValueError(f"{cfg}: [generate] name_details: {exc}") from exc


def environment_label(name: str) -> str:
    """``TheWeekndEnvironment`` -> ``The Weeknd``, ``Dragons2Environment`` -> ``Dragons 2``."""
    base = re.sub(r"Environment$", "", name) or name
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])", " ", base)


def model_label(checkpoint: Path | None, generator: str = "") -> str:
    """``checkpoints/note_v2/best.pt`` -> ``v2``; without a checkpoint, the generator's name."""
    if checkpoint is None:
        return generator
    return checkpoint.parent.name.removeprefix("note_") or checkpoint.stem


def name_suffix(
    details: Iterable[NameDetail],
    *,
    environment: str = "",
    model: str = "",
    intensity: float = 0.5,
    seed: int = 0,
    created: datetime | None = None,
) -> str:
    """The text to add to the song name, e.g. ``[Lizzo, Dec 21]``; "" for no details."""
    chosen = set(details)
    now = created or datetime.now()
    when = [f"{now:%b} {now.day}"] if "date" in chosen else []
    when += [f"{now:%H:%M}"] if "time" in chosen else []
    parts = [
        environment_label(environment) if "theme" in chosen else "",
        " ".join(when),
        model if "model" in chosen else "",
        f"int {round(intensity, 2):g}" if "intensity" in chosen else "",
        f"seed {seed}" if "seed" in chosen else "",
    ]
    text = ", ".join(p for p in parts if p)
    return f"[{text}]" if text else ""


def add_suffix(title: str, suffix: str) -> str:
    return f"{title} {suffix}" if suffix else title


def strip_suffix(title: str, suffix: str) -> str:
    """``title`` without the details ``add_suffix`` put there (a remake adds its own)."""
    if suffix and title.endswith(suffix):
        return title[: -len(suffix)].rstrip() or title
    return title
