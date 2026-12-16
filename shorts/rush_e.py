r"""Rush E: three voices (the tune on top, the inner part, the bass), each drawn by
its own pen ball in its own colors, with exact notes from the piano model.

Settings: mathsings.yml, under `shorts: RushE:`.

From the project root:
    preview:  .venv\Scripts\manimgl shorts/rush_e.py RushE -w -r 540x960 --fps 30
    final:    .venv\Scripts\manimgl shorts/rush_e.py RushE -w
    finale:   .venv\Scripts\manimgl shorts/rush_e.py RushEFinale -w   (59 s, for Shorts)
"""
from mathsings import FrequencyShort


class RushE(FrequencyShort):
    pass


class RushEFinale(RushE):
    """Under 60 s: the accelerating chords into the finale, the climax, the last chord."""
    pass
