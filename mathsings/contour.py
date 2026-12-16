"""Turn a PitchTrack into the drawn shape: straight lines with softened corners.

    - "something is playing" is decided by loudness; short breaths are bridged,
      so the line only breaks when the music actually goes quiet
    - inside a phrase the pitch is cut into notes (at struck onsets and at
      pitch changes); each note is one flat level
    - notes are joined by straight ramps, so the shape is a polyline: straight
      segments meeting at angles, with only the corners rounded off
    - values are normalized to about -1..1 (melody range -> line height); several
      voices share one scale, so higher parts are drawn higher
    - `pen(t)` glides smoothly across silences, toward the next phrase
"""
from __future__ import annotations

import numpy as np

from mathsings.pitch import PitchTrack


class Contour:
    def __init__(self, track: PitchTrack, glide: float = 0.07, corner: float = 0.02,
                 quiet: float = 0.06, bridge: float = 0.25, min_phrase: float = 0.15,
                 min_note: float = 0.05, min_range: float = 7.0, despike: bool = True,
                 scale: tuple[float, float] | None = None):
        """
        glide:      seconds the straight ramp from one note to the next takes
                    (capped at half the note, so short notes become pure slopes)
        corner:     seconds of rounding at each angle (0 = sharp corners)
        quiet:      loudness (fraction of the loud level) below which nothing is "going on"
        bridge:     silences shorter than this (s) don't break the line
        min_phrase: sounding stretches shorter than this (s) are ignored
        min_note:   notes shorter than this (s) are merged into their neighbour
        min_range:  semitones; a melody narrower than this isn't stretched to full height
        despike:    level lone short notes far from both neighbours (mis-read octaves);
                    turn off for exact (transcribed) notes
        scale:      (middle, half-range) in semitones from A4, to put several contours
                    on one shared scale; by default each fits its own range
        """
        rate = track.rate
        n = len(track.hz)
        self.rate, self.duration = rate, n / rate
        self.onsets = track.onsets
        self.level = np.clip(track.level / max(np.percentile(track.level, 95), 1e-9), 0, 1)

        active = track.level > quiet
        active = _close_gaps(active, int(bridge * rate))
        active = _drop_runs(active, int(min_phrase * rate))

        semis = 12 * np.log2(track.hz / 440.0)
        fallback = np.nanmedian(semis) if np.isfinite(semis).any() else 0.0
        onset_frames = np.round(track.onsets * rate).astype(int)
        y = np.full(n, np.nan)
        starts = []
        for s, e in _runs(active):
            # Through a bridged silence the line holds the last note until the next
            # one is struck, so every move starts exactly on a strike.
            seg = _hold(semis[s:e], fallback)
            cuts = onset_frames[(onset_frames > s) & (onset_frames < e)] - s
            notes = _notes(seg, cuts, max(1, int(min_note * rate)), despike)
            starts += [(s + a) / rate for a, _, _ in notes]
            y[s:e] = _round_corners(_polyline(notes, e - s, glide * rate), corner * rate)

        self.note_starts = np.array(starts)
        if scale is None:
            vals = y[np.isfinite(y)]
            lo, hi = np.percentile(vals, [2, 98]) if vals.size else (0.0, 1.0)
            scale = ((lo + hi) / 2, max(hi - lo, min_range) / 2)
        mid, half = scale
        self.y = (y - mid) / half
        self.pen_y = _glide(self.y)

    @classmethod
    def from_audio(cls, path: str, start: float = 0.0, end: float | None = None,
                   pitch_options: dict | None = None, **shape) -> "Contour":
        opts = {"onset_gap": 0, "min_note": 0.05, **(pitch_options or {})}
        return cls(PitchTrack.from_audio(path, start, end, **opts), **shape)

    @classmethod
    def voices_from_audio(cls, path: str, start: float = 0.0, end: float | None = None,
                          voices: int = 3, pitch_options: dict | None = None,
                          min_range: float = 24.0, **shape) -> list["Contour"]:
        """One contour per voice (highest first), all on one shared pitch scale."""
        tracks = PitchTrack.voices_from_audio(path, start, end, voices=voices,
                                              **(pitch_options or {}))
        return cls.shared(tracks, min_range, **shape)

    @classmethod
    def voices_from_notes(cls, notes, voices: int = 3, duration: float | None = None,
                          min_range: float = 24.0, **shape) -> list["Contour"]:
        """From exact notes (e.g. transcribe.piano_notes): every strike and pitch is
        kept as is (no merging of short notes, no spike removal)."""
        return cls.from_note_groups([(notes, voices)], duration, min_range, **shape)

    @classmethod
    def from_note_groups(cls, groups, duration: float | None = None, min_range: float = 24.0,
                         **shape) -> list["Contour"]:
        """Several exact-note lists, each dealt to its own voices, e.g. Demucs
        stems: [(upper notes, 2), (bass notes, 1)]. Voices in the order given
        (put the highest part first), all on one shared scale."""
        if duration is None:
            ends = [np.asarray(n).reshape(-1, 4)[:, 1].max() for n, _ in groups if len(n)]
            duration = max(ends) if ends else 0.0
        tracks = [t for notes, v in groups
                  for t in PitchTrack.voices_from_notes(notes, v, duration=duration)]
        shape = {"min_note": 0.0, "despike": False, "min_phrase": 0.0, **shape}
        return cls.shared(tracks, min_range, spread=(0, 100), **shape)

    @classmethod
    def shared(cls, tracks, min_range: float, spread=(1, 99), **shape) -> list["Contour"]:
        """Contours for several tracks on one pitch scale, so higher parts sit higher.
        `spread`: percentiles of all pitches that span the height (exact notes have
        no outliers, so they use the full range and never leave the frame)."""
        semis = np.concatenate([12 * np.log2(t.hz[np.isfinite(t.hz)] / 440.0) for t in tracks])
        lo, hi = np.percentile(semis, spread) if semis.size else (0.0, 1.0)
        scale = ((lo + hi) / 2, max(hi - lo, min_range) / 2)
        return [cls(t, scale=scale, min_range=min_range, **shape) for t in tracks]

    @classmethod
    def from_notes(cls, notes, bpm: float = 60.0, **shape) -> "Contour":
        return cls(PitchTrack.from_notes(notes, bpm), **shape)

    def _at(self, arr, t):
        i = np.floor(np.asarray(t, dtype=float) * self.rate).astype(int)
        ok = (i >= 0) & (i < len(arr))
        return np.where(ok, arr[np.clip(i, 0, len(arr) - 1)], np.nan)

    def __call__(self, t):
        """Line height at t (about -1..1), NaN where the line is broken."""
        return self._at(self.y, t)

    def pen(self, t):
        """Where the pen sits at t: on the line, or gliding between phrases."""
        return self._at(self.pen_y, t)

    def loudness(self, t):
        """0..1, follows every hit."""
        return np.nan_to_num(self._at(self.level, t))


def _hold(seg: np.ndarray, fallback: float) -> np.ndarray:
    """Fill NaNs with the last value before them (the first value at the start)."""
    ok = np.isfinite(seg)
    if not ok.any():
        return np.full(len(seg), fallback)
    idx = np.where(ok, np.arange(len(seg)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = seg[idx]
    out[:np.argmax(ok)] = seg[np.argmax(ok)]
    return out


def _notes(seg: np.ndarray, cuts: np.ndarray, min_len: int,
           despike: bool = True) -> list[tuple[int, int, float]]:
    """Split one phrase into (start, end, level) notes: at struck onsets and where
    the rounded semitone changes. Tiny notes merge into the previous one."""
    q = np.round(seg)
    bounds = set(np.flatnonzero(np.diff(q) != 0) + 1) | set(int(c) for c in cuts)
    edges = [0] + sorted(b for b in bounds if 0 < b < len(seg)) + [len(seg)]
    notes = []
    for a, b in zip(edges[:-1], edges[1:]):
        if notes and (b - a < min_len):
            pa, _, _ = notes.pop()
            a = pa
        notes.append((a, b, float(np.median(seg[a:b]))))
    return _despike(notes, 3 * min_len) if despike else notes


def _despike(notes, max_len: int, jump: float = 6.0):
    """A short note far above (or below) BOTH neighbours is almost always a
    mis-read octave or overtone: level it with the closer neighbour."""
    out = list(notes)
    for i in range(1, len(out) - 1):
        a, b, level = out[i]
        prev, nxt = out[i - 1][2], out[i + 1][2]
        d1, d2 = level - prev, level - nxt
        if b - a <= max_len and abs(d1) > jump and abs(d2) > jump and d1 * d2 > 0:
            out[i] = (a, b, prev if abs(d1) < abs(d2) else nxt)
    return out


def _polyline(notes, length: int, glide: float) -> np.ndarray:
    """Flat at each note's level, with a straight ramp (<= half the note) into it."""
    kx, ky = [notes[0][0]], [notes[0][2]]
    for a, b, level in notes:
        ramp = min(glide, 0.5 * (b - a))
        if a > notes[0][0]:
            kx.append(a + ramp)
            ky.append(level)
        kx.append(max(b - 1, a + ramp))  # knot times must not go backwards
        ky.append(level)
    return np.interp(np.arange(length), np.array(kx, float), np.array(ky))


def _round_corners(y: np.ndarray, sigma: float) -> np.ndarray:
    """A very short Gaussian: angles get a small round, straight runs stay straight."""
    if sigma < 0.3 or len(y) < 3:
        return y
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    num = np.convolve(y, k, mode="full")[r:r + len(y)]
    den = np.convolve(np.ones_like(y), k, mode="full")[r:r + len(y)]
    return num / den


def _runs(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[0::2], edges[1::2]))


def _close_gaps(mask: np.ndarray, max_len: int) -> np.ndarray:
    mask = mask.copy()
    for s, e in _runs(~mask):
        if s > 0 and e < len(mask) and e - s <= max_len:
            mask[s:e] = True
    return mask


def _drop_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    mask = mask.copy()
    for s, e in _runs(mask):
        if e - s < min_len:
            mask[s:e] = False
    return mask


def _glide(y: np.ndarray) -> np.ndarray:
    """Fill silences with an ease-in-out move from the last height to the next."""
    out = y.copy()
    ok = np.isfinite(y)
    if not ok.any():
        return np.zeros_like(y)
    for s, e in _runs(~ok):
        a = y[s - 1] if s > 0 else y[e] if e < len(y) else 0.0
        b = y[e] if e < len(y) else a
        u = (np.arange(e - s) + 1) / (e - s + 1)
        out[s:e] = a + (b - a) * (3 * u ** 2 - 2 * u ** 3)
    return out


__all__ = ["Contour"]
