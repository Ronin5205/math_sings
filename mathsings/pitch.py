"""Frequency over time, from an audio file or from a list of notes.

A PitchTrack is a fixed-rate series of frequencies in Hz, NaN where nothing
pitched is sounding. NaN is what makes the graph stop; a new note is what
makes it start again.
"""
from __future__ import annotations

import re
import warnings

import numpy as np

_NOTE = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}


def hz(note: str, a4: float = 440.0) -> float:
    """Equal-tempered frequency: hz("A4") = 440, hz("E5"), hz("C#3"), hz("Bb2")."""
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", note)
    if not m:
        raise ValueError(f"Bad note name {note!r}; use e.g. 'A4', 'C#5', 'Bb3'")
    letter, acc, octave = m.groups()
    semis = _NOTE[letter] + {"#": 1, "b": -1, "": 0}[acc] + 12 * (int(octave) - 4)
    return a4 * 2 ** (semis / 12)


class PitchTrack:
    """Frequency (Hz, NaN = silence) sampled `rate` times per second from t = 0.

    level:  loudness per frame (1 = the loud, 95th-percentile level)
    onsets: times (s) where notes are struck
    """

    def __init__(self, hz_values: np.ndarray, rate: float,
                 level: np.ndarray | None = None, onsets: np.ndarray | None = None):
        self.hz = np.asarray(hz_values, dtype=float)
        self.rate = rate
        self.duration = len(self.hz) / rate
        self.level = np.isfinite(self.hz).astype(float) if level is None else np.asarray(level, float)
        self.onsets = np.zeros(0) if onsets is None else np.asarray(onsets, float)

    def __call__(self, t):
        """Frequency at time(s) t; NaN outside the track. No smoothing across gaps."""
        i = np.floor(np.asarray(t, dtype=float) * self.rate).astype(int)
        ok = (i >= 0) & (i < len(self.hz))
        return np.where(ok, self.hz[np.clip(i, 0, len(self.hz) - 1)], np.nan)

    @classmethod
    def from_notes(cls, notes, bpm: float = 60.0, rate: float = 120.0) -> "PitchTrack":
        """Hand-written melody: [(start_beat, length_beats, "A4" or Hz), ...]."""
        spb = 60.0 / bpm
        end = max(s + l for s, l, _ in notes) * spb
        out = np.full(int(np.ceil(end * rate)) + 1, np.nan)
        for start, length, note in notes:
            f = hz(note) if isinstance(note, str) else float(note)
            out[int(round(start * spb * rate)):int(round((start + length) * spb * rate))] = f
        return cls(out, rate, onsets=np.array([s * spb for s, _, _ in notes]))

    @classmethod
    def from_audio(cls, path: str, start: float = 0.0, end: float | None = None,
                   rate: float = 60.0, fmin: float = 55.0, fmax: float = 1760.0,
                   silence: float = 0.06, tonality: float = 6.0,
                   min_note: float = 0.08, onset_gap: float = 1 / 60,
                   onset_sensitivity: float = 3.0, follow: str = "top",
                   top_ratio: float = 0.15) -> "PitchTrack":
        """Track the pitch of an audio file (anything ffmpeg reads).

        follow:    "top" = the highest note sounding (the tune on top of chords),
                   "dominant" = the strongest note
        top_ratio: for "top", how strong (vs the strongest) a note must be to count;
                   raise it if stray high notes or overtones get picked

        silence:   frames quieter than this fraction of the loud (95th pct) level are gaps
        tonality:  how far the pitch peak must stand above the spectrum's median;
                   raise it if noise/percussion draws lines, lower it if notes go missing
        min_note:  voiced runs shorter than this (seconds) are dropped as blips
        onset_gap: seconds of gap cut in front of every detected note onset, so a
                   note repeated at the same pitch still starts a new line (0 = off)
        onset_sensitivity: how far above the local average a spectral-flux peak must
                   be to count as an onset; raise it if lines are chopped too much
        """
        x, sr = load_mono(path, start, end)
        spec = _Spectra(x, sr, rate, fmin, fmax)
        freqs, band = spec.freqs, spec.band
        n_frames = spec.n_frames
        out = np.full(n_frames, np.nan)
        peak_ratio = np.zeros(n_frames)
        for idx, mag in spec:
            # Harmonic product spectrum: the fundamental is where f, 2f, 3f all line up,
            # which keeps a loud 2nd harmonic from being read as the note.
            hps = mag.copy()
            for h in (2, 3):
                dec = mag[:, ::h]
                hps[:, :dec.shape[1]] *= dec
                hps[:, dec.shape[1]:] = 0
            hb = hps[:, band]
            k = np.argmax(hb, axis=1)
            peak_ratio[idx] = hb[np.arange(len(idx)), k] / (np.median(hb, axis=1) + 1e-30)
            if follow == "top":
                first_bin = int(np.argmax(band))
                k = np.array([_top_peak(row, top_ratio, first_bin) for row in hb])
            # Parabolic interpolation around the peak bin for sub-bin accuracy.
            kk = np.clip(k, 1, hb.shape[1] - 2)
            a, b, c = (np.log(hb[np.arange(len(idx)), kk + d] + 1e-30) for d in (-1, 0, 1))
            shift = np.clip(0.5 * (a - c) / (a - 2 * b + c + 1e-30), -0.5, 0.5)
            out[idx] = freqs[band][kk] + shift * (freqs[1] - freqs[0])

        level = spec.level
        loud = np.percentile(level, 95) + 1e-12
        # peak_ratio is a product of three spectra, so compare on the same footing.
        voiced = (level > silence * loud) & (peak_ratio > tonality ** 3)
        out[~voiced] = np.nan
        out = _median_filter_log(out, 5)
        onsets = _onsets(spec.flux, rate, onset_sensitivity)
        gap = int(round(onset_gap * rate))
        if gap > 0:
            for i in onsets:
                out[max(0, i - gap):i] = np.nan
        out = _drop_short_runs(out, int(round(min_note * rate)))
        return cls(out, rate, level=np.clip(level / loud, 0, 1.5), onsets=onsets / rate)


    @classmethod
    def voices_from_audio(cls, path: str, start: float = 0.0, end: float | None = None,
                          voices: int = 3, rate: float = 60.0, fmin: float = 65.0,
                          fmax: float = 2100.0, silence: float = 0.06, ratio: float = 0.3,
                          min_note: float = 0.06, onset_sensitivity: float = 3.0,
                          window: int | None = None) -> list["PitchTrack"]:
        """Several notes at once, as up to `voices` tracks, highest voice first.

        Every frame, notes are found one at a time: the pitch whose harmonics add up
        to the most is taken, its harmonics are removed from the spectrum, and the
        search repeats on what is left. The highest note always gets a voice; the
        others go to the strongest. Notes are tied to voices by closeness to where
        each voice last was, so a voice follows one part. Voices never cross.

        ratio:   how strong (vs the strongest note of the frame) a note must be to
                 get a voice; raise it for fewer, surer lines
        silence: frames quieter than this fraction of the loud level have no notes
        min_note: a voice's runs shorter than this (s) are dropped as blips
        window:  analysis window in samples (default 4096 at 32 kHz+); larger
                 (8192) resolves close pitches in slow, sustained music better
        Each track's `level` is that voice's strength (1 = loud), 0 where it's silent.
        """
        x, sr = load_mono(path, start, end)
        spec = _Spectra(x, sr, rate, fmin, fmax, window)
        n = spec.n_frames
        m_lo, m_hi = int(round(_midi(fmin))), int(round(_midi(fmax)))
        harm = np.arange(1, 9)
        offs = np.round(12 * np.log2(harm)).astype(int)
        weight = harm ** -0.7
        top_m = min(m_hi + offs[-1], int(_midi(sr / 2 * 0.98)))
        # Semitone bands: each holds the strongest FFT bin within +-half a semitone.
        edges = np.ceil(_hz(np.arange(m_lo - 0.5, top_m + 1)) / spec.df).astype(int)
        n_m = top_m - m_lo + 1
        cand = m_hi - m_lo + 1
        picks = max(voices + 2, 4)
        found = np.full((n, picks), np.nan)    # midi of each note found, by strength
        sal = np.zeros((n, picks))
        for idx, mag in spec:
            # Only true spectral peaks count, so a window's spill into neighbouring
            # semitones (wide in the bass) doesn't look like more notes.
            peak = mag * ((mag >= np.roll(mag, 3, axis=1)) & (mag >= np.roll(mag, -3, axis=1))
                          & (mag >= np.roll(mag, 1, axis=1)) & (mag >= np.roll(mag, -1, axis=1)))
            S = np.maximum.reduceat(peak, edges, axis=1)[:, :n_m]
            S0 = S.copy()
            rows = np.arange(len(idx))
            blocked = np.zeros((len(idx), cand), bool)
            for k in range(picks):
                R = np.sqrt(S)   # compressed, so many modest partials beat one loud one
                score = sum(w * R[:, o:o + cand] for w, o in zip(weight, offs))
                score[blocked] = 0
                best = np.argmax(score, axis=1)
                # A pitch whose own fundamental was mostly used up by notes already
                # found is their overtone, not a note: skip it (but don't remove it).
                own = S[rows, best] >= 0.4 * S0[rows, best]
                sal[idx, k] = np.where(own, score[rows, best], 0)
                found[idx, k] = np.where(own, best + m_lo, np.nan)
                # Take the note out: each partial down to the lower of its two
                # neighbouring partials (what stands above that belongs to another
                # note sharing the frequency, and stays), and block its neighbours.
                cols = best[:, None] + offs[None, :]
                vals = S[rows[:, None], cols]
                padded = np.pad(vals, ((0, 0), (1, 1)), mode="edge")
                envelope = np.minimum(padded[:, :-2], padded[:, 2:])
                envelope[:, 0] = vals[:, 0]          # the fundamental is all this note's
                S[rows[:, None], cols] = np.where(own[:, None], vals - np.minimum(vals, envelope), vals)
                for d in (-1, 0, 1):
                    blocked[rows, np.clip(best + d, 0, cand - 1)] = True

        loud = np.percentile(spec.level, 95) + 1e-12
        strong = np.percentile(sal[:, 0], 95) + 1e-12
        keep = (sal >= ratio * sal.max(axis=1, keepdims=True)) & (sal > 0.08 * strong)
        keep &= (spec.level > silence * loud)[:, None]
        found[~keep] = np.nan
        vm, vs = _assign_voices(found, sal / strong, voices, int(1.5 * rate))
        onsets = _onsets(spec.flux, rate, onset_sensitivity) / rate
        tracks = []
        for v in range(voices):
            f = _median_filter_log(_hz(vm[:, v]), 5)
            f = _drop_short_runs(f, int(round(min_note * rate)))
            level = np.where(np.isfinite(f), np.clip(vs[:, v], 0, 1.5), 0.0)
            tracks.append(cls(f, rate, level=level, onsets=onsets))
        return tracks


    @classmethod
    def voices_from_notes(cls, notes: np.ndarray, voices: int = 3, rate: float = 120.0,
                          duration: float | None = None, fresh: float = 0.4) -> list["PitchTrack"]:
        """Voice tracks from exact notes ([onset s, offset s, midi, velocity] rows,
        e.g. from transcribe.piano_notes), highest voice first. Pitch and timing are
        kept exactly: each voice changes note on the very frame a note is struck.

        When more notes sound than there are voices, the highest always gets one,
        then the most recently struck and loudest (strength fades over `fresh` s
        after the strike), so lines follow what is moving rather than held chords.
        Each track's `onsets` are the strikes of its own notes."""
        notes = np.asarray(notes, float).reshape(-1, 4)
        duration = duration or (notes[:, 1].max() if len(notes) else 0.0)
        n = int(np.ceil(duration * rate)) + 1
        on = np.round(notes[:, 0] * rate).astype(int)
        off = np.maximum(np.round(notes[:, 1] * rate).astype(int), on + 1)
        width = max(voices + 2, 6)
        found = np.full((n, width), np.nan)
        strength = np.zeros((n, width))
        ids = np.full((n, width), -1)
        filled = np.zeros(n, int)
        for j in np.argsort(-notes[:, 3], kind="stable"):    # louder notes first
            a, b = on[j], min(off[j], n)
            if a >= n:
                continue
            fr = np.arange(a, b)
            free = filled[fr] < width
            fr = fr[free]
            col = filled[fr]
            found[fr, col] = notes[j, 2]
            strength[fr, col] = notes[j, 3] / 127 * np.exp(-(fr - a) / (fresh * rate))
            ids[fr, col] = j
            filled[fr] += 1
        # strongest first within each frame, as _assign_voices expects
        order = np.argsort(-np.where(np.isfinite(found), strength, -1), axis=1, kind="stable")
        found, strength, ids = (np.take_along_axis(a, order, axis=1) for a in (found, strength, ids))
        vm, vs, vid = _assign_voices(found, strength, voices, int(1.5 * rate), ids=ids)
        tracks = []
        for v in range(voices):
            starts = np.flatnonzero((vid[:, v] >= 0) & (vid[:, v] != np.concatenate([[-1], vid[:-1, v]])))
            level = np.where(np.isfinite(vm[:, v]), 0.4 + 0.6 * notes[np.maximum(vid[:, v], 0), 3] / 127, 0.0)
            tracks.append(cls(_hz(vm[:, v]), rate, level=level, onsets=starts / rate))
        return tracks


class _Spectra:
    """Magnitude spectra of an audio signal, `rate` frames per second, iterated in
    chunks as (frame indices, |FFT| rows). Also collects per-frame loudness (RMS)
    and spectral flux (new energy appearing: where notes are struck)."""

    def __init__(self, x: np.ndarray, sr: int, rate: float, fmin: float, fmax: float,
                 n_win: int | None = None):
        self.x, self.sr, self.hop = x, sr, sr / rate
        self.n_win = n_win or (4096 if sr >= 32000 else 2048)
        self.n_fft = 4 * self.n_win
        self.freqs = np.fft.rfftfreq(self.n_fft, 1 / sr)
        self.df = self.freqs[1]
        self.band = (self.freqs >= fmin) & (self.freqs <= fmax)
        self.n_frames = int(len(x) / self.hop)
        self.level = np.zeros(self.n_frames)
        self.flux = np.zeros(self.n_frames)

    def __iter__(self):
        pad = np.concatenate([np.zeros(self.n_win // 2), self.x, np.zeros(self.n_win)])
        window = np.hanning(self.n_win)
        prev = None
        for c0 in range(0, self.n_frames, 256):
            idx = np.arange(c0, min(c0 + 256, self.n_frames))
            frames = pad[(idx * self.hop).astype(int)[:, None] + np.arange(self.n_win)]
            self.level[idx] = np.sqrt(np.mean(frames ** 2, axis=1))
            mag = np.abs(np.fft.rfft(frames * window, self.n_fft, axis=1))
            logmag = np.log1p(mag[:, self.band] * 100)
            stacked = logmag if prev is None else np.vstack([prev, logmag])
            rise = np.maximum(np.diff(stacked, axis=0), 0).sum(axis=1)
            self.flux[idx[-len(rise):]] = rise
            prev = logmag[-1:]
            yield idx, mag


def _midi(f):
    return 69 + 12 * np.log2(np.asarray(f, float) / 440.0)


def _hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


def _assign_voices(found: np.ndarray, strength: np.ndarray, voices: int, memory: int,
                   ids: np.ndarray | None = None):
    """Give each frame's notes to voices (0 = top). The highest note always gets a
    voice, then the strongest others. Voices stay in pitch order and each note goes
    where it continues a voice best; a voice silent for over `memory` frames is
    free, and pulled toward its usual register. With `ids` (a note id per entry of
    `found`) it also returns each voice's note id per frame (-1 = none)."""
    from itertools import combinations

    n = len(found)
    allm = found[np.isfinite(found)]
    if allm.size == 0:
        return np.full((n, voices), np.nan), np.zeros((n, voices))
    home = np.percentile(allm, 100 - 100 * (np.arange(voices) + 0.5) / voices)
    last = np.full(voices, np.nan)
    since = np.full(voices, 10 ** 9)
    vm = np.full((n, voices), np.nan)
    vs = np.zeros((n, voices))
    vid = np.full((n, voices), -1)
    for i in range(n):
        ok = np.flatnonzero(np.isfinite(found[i]))
        if len(ok):
            top = ok[np.argmax(found[i, ok])]
            rest = [k for k in ok if k != top][:voices - 1]   # already strongest-first
            chosen = sorted([top, *rest], key=lambda k: -found[i, k])
            notes = found[i, chosen]
            known = since < memory
            best, best_cost = None, np.inf
            for slots in combinations(range(voices), len(notes)):
                cost = sum(abs(m - last[v]) if known[v] else 3 + 0.5 * abs(m - home[v])
                           for m, v in zip(notes, slots))
                if cost < best_cost:
                    best, best_cost = slots, cost
            for k, v in zip(chosen, best):
                vm[i, v], vs[i, v] = found[i, k], strength[i, k]
                last[v], since[v] = found[i, k], -1
                if ids is not None:
                    vid[i, v] = ids[i, k]
        since += 1
    return (vm, vs, vid) if ids is not None else (vm, vs)


def load_mono(path: str, start: float = 0.0, end: float | None = None):
    """(samples as float in -1..1, sample rate) for a slice of any audio file."""
    from pydub import AudioSegment

    seg = AudioSegment.from_file(path)
    seg = seg[int(start * 1000): None if end is None else int(end * 1000)].set_channels(1)
    x = np.array(seg.get_array_of_samples(), dtype=float) / (1 << (8 * seg.sample_width - 1))
    return x, seg.frame_rate


def _median_filter_log(f: np.ndarray, width: int) -> np.ndarray:
    """Median over a sliding window in log-frequency; NaNs stay NaN and are skipped."""
    lf = np.log2(f)
    pad = width // 2
    padded = np.concatenate([np.full(pad, np.nan), lf, np.full(pad, np.nan)])
    stack = np.lib.stride_tricks.sliding_window_view(padded, width)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows -> NaN, as wanted
        med = np.nanmedian(stack, axis=1)
    med[np.isnan(lf)] = np.nan
    return 2 ** med


def _top_peak(hps_row: np.ndarray, ratio: float, first_bin: int = 0) -> int:
    """Index of the highest note in one harmonic-product spectrum.

    Strengths are compared as the cube root of the product (the geometric mean of
    the three spectra, so on the same footing as loudness). A peak counts if it is
    at least `ratio` x the strongest. A peak at 2x or 3x of a stronger lower peak
    is taken as that note's overtone unless it is at least 0.72 x (at 2x) or 0.5 x
    (at 3x) as strong: bare overtones measure ~0.5 and ~0.33, and a real note
    sitting there adds to them."""
    g = np.cbrt(np.maximum(hps_row, 0))
    is_peak = (g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:]) & (g[1:-1] >= ratio * g.max())
    peaks = np.flatnonzero(is_peak) + 1
    if len(peaks) == 0:
        return int(np.argmax(g))
    for p in peaks[::-1]:
        lower = peaks[(peaks < p) & (g[peaks] > g[p])]
        rel = (p + first_bin) / (lower + first_bin)   # frequency ratio, in absolute FFT bins
        overtone = (((np.abs(rel - 2) < 0.06) & (g[p] < 0.72 * g[lower]))
                    | ((np.abs(rel - 3) < 0.09) & (g[p] < 0.5 * g[lower])))
        if not overtone.any():
            return int(p)
    return int(peaks[0])


def _onsets(flux: np.ndarray, rate: float, sensitivity: float) -> np.ndarray:
    """Frames where the spectral flux peaks above `sensitivity` x its local median
    (half-second window), at least 50 ms apart."""
    w = max(3, int(rate * 0.5)) | 1
    padded = np.pad(flux, w // 2, mode="edge")
    local = np.median(np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)
    thresh = sensitivity * local + 0.05 * np.percentile(flux, 95)
    peak = (flux > thresh) & (flux >= np.roll(flux, 1)) & (flux >= np.roll(flux, -1))
    picked, last = [], -np.inf
    for i in np.flatnonzero(peak):
        if i - last >= 0.05 * rate:
            picked.append(i)
            last = i
    return np.array(picked, dtype=int)


def _drop_short_runs(f: np.ndarray, min_len: int) -> np.ndarray:
    f = f.copy()
    voiced = np.isfinite(f).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], voiced, [0]])))
    for s, e in zip(edges[0::2], edges[1::2]):
        if e - s < min_len:
            f[s:e] = np.nan
    return f


__all__ = ["hz", "PitchTrack", "load_mono"]
