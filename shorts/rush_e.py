r"""Rush E: three voices (the tune on top, the inner part, the bass), each drawn by
its own pen ball in its own colors, with exact notes from the piano model.

Settings: mathsings.yml, under `shorts: RushE:`.

From the project root:
    preview:  .venv\Scripts\manimgl shorts/rush_e.py RushE -w -r 540x960 --fps 30
    final:    .venv\Scripts\manimgl shorts/rush_e.py RushE -w
"""
from mathsings import FrequencyShort


class RushE(FrequencyShort):
    pass
