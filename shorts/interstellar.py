r"""Interstellar (Hans Zimmer) drawn by pen balls on black, once per note tracker,
so the trackers can be compared side by side (see the model gallery in the skill).

Put your copy of the track in ./audio/ (file name set in mathsings.yml). Settings:
mathsings.yml, under `shorts: Interstellar:`; each variant below inherits them
and only changes `tracker` (its own entry in mathsings.yml).

From the project root (any class name below):
    preview:  .venv\Scripts\manimgl shorts/interstellar.py InterstellarBasicPitch -w -r 540x960 --fps 30
    final:    .venv\Scripts\manimgl shorts/interstellar.py InterstellarBasicPitch -w
"""
from mathsings import FrequencyShort


class Interstellar(FrequencyShort):           # tracker: spectral (built-in)
    pass


class InterstellarSpectralSlow(Interstellar):  # built-in, tuned for slow sustained music
    pass


class InterstellarBasicPitch(Interstellar):    # Spotify Basic Pitch: notes, any instrument
    pass


class InterstellarDemucs(Interstellar):        # Demucs stems + Basic Pitch per stem
    pass


class InterstellarCrepe(Interstellar):         # CREPE: one precise melody line
    pass
