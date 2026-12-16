"""Settings from mathsings.yml (project root, read from the current directory).

    defaults:        applied to every short
    shorts:
      ClassName:     applied to that short only (wins over everything)

Order, last wins: FrequencyShort's built-in values, `defaults`, anything set in
the short's class body, `shorts.<ClassName>`. Unknown names are an error, so a
typo can't be silently ignored.
"""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_FILE = Path("mathsings.yml")


def apply_config(scene, base: type, path: Path = CONFIG_FILE) -> None:
    """Set the scene's attributes from the config file (no file: nothing changes)."""
    if not path.exists():
        return
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    allowed = set(base.__annotations__)
    defaults = data.get("defaults") or {}
    name = type(scene).__name__
    own = (data.get("shorts") or {}).get(name) or {}
    for where, values in (("defaults", defaults), (f"shorts.{name}", own)):
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"{path}: unknown setting(s) {unknown} in {where}. "
                             f"Valid: {', '.join(sorted(allowed))}")
    # Names the short's own class body sets beat `defaults`.
    in_body = {k for cls in type(scene).__mro__
               if cls is not base and issubclass(cls, base) for k in vars(cls)}
    for key, value in defaults.items():
        if key not in in_body:
            setattr(scene, key, _convert(key, value))
    for key, value in own.items():
        setattr(scene, key, _convert(key, value))
    _check(scene, path)


def _convert(key: str, value):
    if key == "palette":   # YAML: list of {line: [colors new -> old], pen: color}
        return tuple((tuple(v["line"]), v["pen"]) for v in value)
    return value


def _check(scene, path: Path) -> None:
    if scene.tracker not in ("spectral", "piano"):
        raise ValueError(f"{path}: tracker must be 'spectral' or 'piano', not {scene.tracker!r}")
    if not (isinstance(scene.voices, int) and scene.voices >= 1):
        raise ValueError(f"{path}: voices must be a whole number >= 1, not {scene.voices!r}")


__all__ = ["apply_config", "CONFIG_FILE"]
