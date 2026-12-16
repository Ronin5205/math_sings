"""FrequencyShort: pen balls in the center column draw the music on black.

All settings below can be set in mathsings.yml (project root): `defaults` for
every short, `shorts: <ClassName>:` for one. See mathsings/config.py.

Each voice of the music (the tune on top, inner parts, the bass) gets its own pen
and its own color gradient. The pens sit on the vertical center line, at the
height of their pitch on one shared scale, and the drawing slides left behind
them. Each line is drawn as straight segments with softened corners, starts dark
at its pen and turns light as it ages and fades out, and breaks when its voice
goes quiet. When only one note is sounding, there is one line. Sparkles pop off
each pen, bursting on its new notes. Nothing else is drawn.

With `voices = 1` it draws only the highest note, and the view follows the pen so
it stays at the dead center.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from manimlib import Scene, Mobject, FullScreenRectangle, FRAME_WIDTH
from manimlib.utils.sounds import get_full_sound_file_path

from mathsings.chalk import ChalkLine, Gradient, Pen, Sparkles
from mathsings.config import apply_config
from mathsings.contour import Contour

# (line colors from just drawn to old, pen color), one per voice, top voice first.
PALETTE = (
    (("#A3170B", "#D9480F", "#FFC53D", "#FFC53D"), "#FFD43B"),   # ember -> gold
    (("#1849A9", "#1C7ED6", "#74E0FF", "#74E0FF"), "#A5EEFF"),   # deep blue -> ice
    (("#7B2CBF", "#C2368F", "#FFA8E8", "#FFA8E8"), "#FFC6F0"),   # violet -> pink
    (("#138A43", "#37B24D", "#C0FFA8", "#C0FFA8"), "#D8FFC8"),   # forest -> mint
)


class FrequencyShort(Scene):
    # Source: an audio file (name in ./audio, or a path) ... or a hand-written melody.
    audio: str | None = None
    notes: list | None = None       # [(start_beat, length_beats, "A4"), ...]
    bpm: float = 60.0
    start: float = 0.0              # part of the song to use, in seconds
    end: float | None = None
    voices: int = 3                 # lines at once; 1 = just the top note, view follows it
    tracker: str = "spectral"       # how notes are found; see the model gallery in the skill:
                                    # spectral, spectral_slow, piano, basic_pitch, demucs, crepe
    pitch_options: dict = {}        # spectral(_slow): fmin, fmax, ratio, window...; crepe: fmin, fmax, periodicity

    # Shape of the lines
    glide: float = 0.07             # seconds of straight ramp between notes
    corner: float = 0.02            # seconds of rounding at each angle
    quiet: float = 0.06             # below this loudness a line breaks
    bridge: float = 0.25            # silences shorter than this (s) don't break a line
    min_range: float | None = None  # semitones that fill `height` at least (None: 12 / 24)

    # Look
    seconds_visible: float = 3.0    # seconds of music from the left edge to the pens
    height: float | None = None     # pitch range in scene units (frame is 4.5 x 8; None: 3.6 / 6.4)
    palette: tuple = PALETTE        # per voice: (line colors new -> old, pen color)
    line_width: float = 6.0
    fade: float = 0.5               # share of the trail (oldest end) that fades out
    bloom: float = 1.0              # 0 = no glow around the lines
    sparkle: float = 1.0            # 0 = no sparkles, 2 = twice as many
    burst: int = 6                  # extra sparkles on each strike (x sparkle)
    sparkle_size: float = 1.0       # spark point size
    sparkle_glow: float = 0.0       # 0 = crisp points; e.g. 1.5 = soft glowing sparks
    pen_size: float = 1.0           # pen ball size (1 = a bit wider than the line)
    seed: int = 7
    fade_in: float = 0.0            # seconds at the start over which picture and sound fade up from black
    fade_out: float = 0.0           # seconds at the end over which picture and sound fade to black

    def setup(self):
        apply_config(self, FrequencyShort)

    def construct(self):
        contours = self.load_contours()
        single = len(contours) == 1
        height = self.height or (3.6 if single else 6.4)
        x_left = -FRAME_WIDTH / 2 - 0.2         # lines run off the left edge
        x_pen = 0.0                              # center column
        span = x_pen - x_left
        speed = span / self.seconds_visible      # scene units per second
        half_h = height / 2

        def age(x):      # 0 at the pen, 1 at the left edge
            return (x_pen - x) / span

        fade = min(max(self.fade, 1e-3), 1.0)

        def alpha(x):    # opaque near the pen, fading to 0 over the oldest `fade` share
            u = np.clip((1 - age(x)) / fade, 0, 1)
            return u * u * (3 - 2 * u)

        sparks = Sparkles(self.seed, self.sparkle_size, self.sparkle_glow)
        drift = -0.3 * speed
        parts = []
        for i, c in enumerate(contours):
            colors, pen_color = self.palette[i % len(self.palette)]
            gradient = Gradient(colors)
            parts.append(dict(
                c=c, line=ChalkLine(gradient, self.line_width, self.bloom),
                pen=Pen(pen_color, self.pen_size),
                sparks=Gradient([pen_color, colors[-1]]),     # the bright end only: crisp
                starts=iter(np.sort(c.note_starts)), next=-np.inf,
            ))
        lead = contours[0]
        state = {"view": None}
        total = max(c.duration for c in contours)
        curtain = FullScreenRectangle(fill_color="#000000", stroke_width=0,
                                      fill_opacity=1.0 if self.fade_in > 0 else 0.0)

        def ramp(u):     # 0 -> 1, eased at both ends
            u = float(np.clip(u, 0, 1))
            return u * u * (3 - 2 * u)

        def frame(_, dt):
            t = self.get_time()
            # Black curtain: lifts over the first `fade_in` s, falls over the last `fade_out` s.
            dark = 0.0
            if self.fade_in > 0:
                dark = max(dark, 1 - ramp(t / self.fade_in))
            if self.fade_out > 0:
                dark = max(dark, ramp((t - (total - self.fade_out)) / self.fade_out))
            curtain.set_fill(opacity=dark)
            # One voice: the view follows its pen, which stays at the dead center.
            view = half_h * float(np.nan_to_num(lead.pen(t))) if single else 0.0
            shift = 0.0 if state["view"] is None else state["view"] - view
            state["view"] = view

            for p in parts:
                c = p["c"]
                ts = np.arange(np.floor((t - self.seconds_visible) * c.rate),
                               np.floor(t * c.rate) + 1) / c.rate
                ys = half_h * c(ts) - view
                xs = x_pen - (t - ts) * speed
                pieces = [np.column_stack([xs[s:e], ys[s:e], np.zeros(e - s)])
                          for s, e in _finite_runs(ys) if e - s >= 2]
                p["line"].show(pieces, age, alpha)

                drawing = bool(np.isfinite(c(t)))
                loud = float(c.loudness(t)) if drawing else 0.0
                tip = np.array([x_pen, half_h * float(np.nan_to_num(c.pen(t))) - view, 0.0])
                p["pen"].place(tip, (0.6 + 0.4 * loud) if drawing else 0.0, dt)

                struck = False
                while p["next"] <= t:
                    struck = p["next"] > t - 0.1      # only fresh notes, not a backlog
                    p["next"] = next(p["starts"], np.inf)
                if drawing and struck:
                    p["pen"].flash()
                    sparks.emit(int(self.burst * self.sparkle), tip, drift, p["sparks"], power=1.2)
                rate = self.sparkle * (10 + 35 * loud) if drawing else 0.0
                sparks.stream(id(p), dt, tip, rate, drift, p["sparks"])
            sparks.step(dt, shift_y=shift)

        driver = Mobject()
        driver.add_updater(frame)
        self.add(driver, *(p["line"] for p in parts), sparks, *(p["pen"] for p in parts), curtain)
        if self.audio:
            self.add_sound(str(self.clipped_audio()))
        self.wait(total)

    def load_contours(self) -> list[Contour]:
        shape = dict(glide=self.glide, corner=self.corner, quiet=self.quiet, bridge=self.bridge)
        if self.notes and self.voices > 1:
            from mathsings.pitch import hz
            spb = 60.0 / self.bpm
            rows = [(b * spb, (b + l) * spb, 69 + 12 * np.log2((hz(n) if isinstance(n, str) else n) / 440), 100)
                    for b, l, n in self.notes]
            return Contour.voices_from_notes(rows, self.voices, min_range=self.min_range or 12,
                                             **shape)
        if self.notes:
            return [Contour.from_notes(self.notes, self.bpm, min_range=self.min_range or 12, **shape)]
        if not self.audio:
            raise ValueError("Set `audio` (a file in ./audio) or `notes` on the scene.")
        path = str(self.audio_path())
        exact_range = self.min_range or (12 if self.voices == 1 else 24)
        t = self.tracker
        if t in ("piano", "basic_pitch"):
            from mathsings import transcribe
            find = transcribe.piano_notes if t == "piano" else transcribe.basic_pitch_notes
            notes = find(path, self.start, self.end)
            return Contour.voices_from_notes(notes, self.voices, duration=self.clip_seconds(),
                                             min_range=exact_range, **shape)
        if t == "demucs":
            from mathsings.transcribe import demucs_notes
            bass, upper = demucs_notes(path, self.start, self.end)
            groups = [(upper, max(self.voices - 1, 1))] + ([(bass, 1)] if self.voices > 1 else [])
            return Contour.from_note_groups(groups, duration=self.clip_seconds(),
                                            min_range=exact_range, **shape)
        if t == "crepe":
            from mathsings.pitch import PitchTrack
            from mathsings.transcribe import crepe_pitch
            opts = {"fmin": 50.0, "fmax": 2000.0, "periodicity": 0.5, **self.pitch_options}
            rows = crepe_pitch(path, self.start, self.end, opts["fmin"], opts["fmax"])
            voiced = rows[:, 1] >= opts["periodicity"]
            track = PitchTrack(np.where(voiced, rows[:, 0], np.nan), 100.0,
                               level=np.where(voiced, rows[:, 1], 0.0))
            return [Contour(track, min_range=self.min_range or 12, **shape)]
        if t == "spectral_slow":
            opts = {"window": 8192, "min_note": 0.15, "ratio": 0.35, **self.pitch_options}
            return Contour.voices_from_audio(path, self.start, self.end, max(self.voices, 1), opts,
                                             min_range=self.min_range or 24, **shape)
        if self.voices == 1:
            return [Contour.from_audio(path, self.start, self.end, self.pitch_options,
                                       min_range=self.min_range or 12, **shape)]
        return Contour.voices_from_audio(path, self.start, self.end, self.voices,
                                         self.pitch_options, min_range=self.min_range or 24,
                                         **shape)

    def clip_seconds(self) -> float:
        from pydub.utils import mediainfo
        total = float(mediainfo(str(self.audio_path()))["duration"])
        return min(total, self.end or total) - self.start

    def audio_path(self) -> Path:
        return Path(get_full_sound_file_path(self.audio))

    def clipped_audio(self) -> Path:
        """The [start, end] slice of the soundtrack, so the sound lines up with t = 0,
        faded in over its first `fade_in` and out over its last `fade_out` seconds."""
        src = self.audio_path()
        if self.start == 0 and self.end is None and self.fade_in <= 0 and self.fade_out <= 0:
            return src
        from pydub import AudioSegment

        fade = (f"_in{self.fade_in:g}" if self.fade_in > 0 else "") + \
               (f"_fade{self.fade_out:g}" if self.fade_out > 0 else "")
        out = Path("renders", "_clips", f"{src.stem}_{self.start:g}_{self.end}{fade}.wav")
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            seg = AudioSegment.from_file(src)
            seg = seg[int(self.start * 1000): None if self.end is None else int(self.end * 1000)]
            if self.fade_in > 0:
                seg = seg.fade_in(int(self.fade_in * 1000))
            if self.fade_out > 0:
                seg = seg.fade_out(int(self.fade_out * 1000))
            seg.export(out, format="wav")
        return out


def _finite_runs(y: np.ndarray):
    ok = np.isfinite(y).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok, [0]])))
    return zip(edges[0::2], edges[1::2])


__all__ = ["FrequencyShort", "PALETTE"]
