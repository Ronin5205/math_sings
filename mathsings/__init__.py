"""Math Sings kit: pen balls drawing each voice of a song as chalk lines on black.

    from mathsings import FrequencyShort
"""
from mathsings.pitch import hz, PitchTrack  # noqa: F401
from mathsings.contour import Contour  # noqa: F401

__all__ = ["hz", "PitchTrack", "Contour", "Gradient", "ChalkLine", "Pen", "Sparkles", "FrequencyShort"]


def __getattr__(name):
    """Audio analysis and standalone renderers need no ManimGL cache or window."""
    if name == "FrequencyShort":
        from mathsings.scene import FrequencyShort
        return FrequencyShort
    if name in {"Gradient", "ChalkLine", "Pen", "Sparkles"}:
        from mathsings import chalk
        return getattr(chalk, name)
    raise AttributeError(name)
