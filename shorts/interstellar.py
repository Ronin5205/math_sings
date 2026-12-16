r"""Interstellar (Hans Zimmer) drawn by pen balls on black.

Put your copy of the track in ./audio/ named interstellar.mp3. Settings
(file name, start/end seconds, look): mathsings.yml, under `shorts: Interstellar:`.

From the project root:
    preview:  .venv\Scripts\manimgl shorts/interstellar.py Interstellar -w -r 540x960 --fps 30
    final:    .venv\Scripts\manimgl shorts/interstellar.py Interstellar -w
"""
from mathsings import FrequencyShort


class Interstellar(FrequencyShort):
    pass
