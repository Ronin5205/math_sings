"""Optional stereo arrangements for the Math Sings renderers. Audio is (2, samples)."""
from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

from mathsings.bounce import RATE


HZ = 120


def spectrum(stereo):
    mono = stereo.mean(axis=0)
    padded = np.pad(mono, 1024)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2048)[::RATE//HZ]
    return np.abs(np.fft.rfft(windows*np.hanning(2048), axis=1))


def envelope(values, seconds):
    smooth = gaussian_filter1d(values, HZ*seconds)
    lo, hi = np.percentile(smooth, [4, 97])
    return np.clip((smooth-.62*lo)/max(hi-.62*lo, 1e-6), 0., 1.12)


class Music:
    """Separate phrase, bass and attack envelopes, plus an integrated motion clock."""
    hz = HZ

    def __init__(self, mix, voice=None):
        band = spectrum(mix if voice is None else mix-voice)
        lead = band if voice is None else spectrum(voice)
        self.phrase = envelope(np.linalg.norm(lead[:, 7:94], axis=1), .046)
        self.bass = envelope(np.linalg.norm(band[:, 1:8], axis=1), .052)
        self.air = envelope(np.linalg.norm(lead[:, 94:290], axis=1), .084)
        rise = np.maximum(0., np.diff(np.sqrt(band[:, 5:330]), axis=0, prepend=0.))
        rise[0] = 0
        self.attack = envelope(rise.sum(1), .029)
        self.clock = np.cumsum(.31+.65*self.bass+.64*self.attack+.20*self.phrase)/HZ

    def at(self, t):
        i = min(len(self.clock)-1, max(0, round(t*HZ)))
        return self.clock[i], self.phrase[i], self.bass[i], self.air[i], self.attack[i]


def fade(mix, end_seconds=.4):
    """Apply only short edge fades to playback, after analysis."""
    half = mix.shape[1]//2
    intro, outro = min(480, half), min(round(end_seconds*RATE), half)
    mix[:, :intro] *= np.linspace(0, 1, intro)
    mix[:, -outro:] *= np.sin(np.linspace(np.pi/2, 0, outro))**2


def _amount(value):
    x = float(value)
    if not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("Mix must be between 0 and 1")
    return x


def options(parser, *, notes=False):
    names = ["original", "dive", "shimmer", "slice"]
    if notes:
        names.append("glass")
    parser.add_argument("--sound", choices=names, default="original")
    parser.add_argument("--mix", type=_amount, default=1., help="Effect strength 0 to 1")
    parser.add_argument("--bpm", type=float, help="Override the estimated or configured tempo")
    parser.add_argument("--wav", action="store_true", help="Also save the soundtrack as 24-bit WAV")


def output_suffix(args):
    suffix = "" if args.sound == "original" else "_"+args.sound.title()
    return suffix+("_preview" if args.preview else "")


def write_wav(path, audio):
    import soundfile as sf
    sf.write(path, audio.T, RATE, subtype="PCM_24")


def _filter(x, cutoff, kind="lowpass"):
    return sosfilt(butter(2, cutoff, btype=kind, fs=RATE, output="sos"), x)


def _level(x):
    return np.sqrt(np.mean(x*x))


def _match(wet, reference):
    # Bound the makeup gain, including for silence and very short excerpts.
    return wet*min(6., _level(reference)/max(1e-9, _level(wet)))


def _master(audio, dry):
    # Match level after a low cut. A stereo-linked peak envelope preserves panning.
    audio = audio*min(2., _level(_filter(dry, 85, "highpass")) /
                      max(1e-9, _level(_filter(audio, 85, "highpass"))))
    peak = maximum_filter1d(np.abs(audio).max(axis=0), size=1921)
    # Smooth a control point per millisecond, then interpolate at sample rate.
    control = np.arange(0, audio.shape[1], RATE//1000)
    gain = gaussian_filter1d(.83/np.maximum(.83, peak[control]), 5)
    audio *= np.interp(np.arange(audio.shape[1]), control, gain)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _tempo(music, bpm):
    if bpm is not None:
        if not 35 <= bpm <= 300:
            raise ValueError("Choose a tempo between 35 and 300 BPM")
        return 60/bpm
    x = music.attack - music.attack.mean()
    corr = fftconvolve(x, x[::-1])[len(x)-1:]
    lo, hi = round(.34*music.hz), min(len(corr)//2, round(.86*music.hz))
    if hi <= lo or corr[0] < 1e-9:
        return .5
    seconds = (lo+np.argmax(corr[lo:hi]))/music.hz
    return 2*seconds if seconds < .4 else seconds


def _control(music, values, n):
    return np.interp(np.arange(n), np.arange(len(values))*(RATE/music.hz), values)


def dive(x, music, beat):
    """Move from a dark mono interior to a wide, bright mix with alternating echoes."""
    n = x.shape[1]
    # The same travel coordinate drives the nested squares in Tunnel.
    depth = music.clock*2.7+.34*music.bass
    sweep = .5-.5*np.cos(2*np.pi*depth/8)
    opening = np.clip((sweep-.13)*1.19+.16*music.attack, 0., 1.)
    amount = _control(music, opening, n)
    mono = x.mean(axis=0)
    distant = _filter(mono, 490)
    middle = _filter(mono, 2100)
    signal = distant + (middle-distant)*np.sqrt(amount) + (x-middle)*amount**1.6
    # Alternating taps leave the centre clear when a new attack comes through.
    taps = _filter(_filter(mono, 240, "highpass"), 4400)
    delay = np.zeros_like(signal)
    for i in range(1, 6):
        k = round(beat*.75*i*RATE)
        if k >= n:
            break
        delay[(i-1)%2, k:] += .52**i*taps[:-k]
    return signal*(.91+.09*amount)+delay*(1.08-.73*amount)


def _room(signal, duration, seed):
    """Decorrelated, exponentially decaying room tails with a short pre-delay."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(duration*RATE))/RATE
    shape = np.exp(-6*t/duration)*(1-np.exp(-t/.04))
    ir = rng.normal(size=(2, len(t)))*shape
    ir = _filter(ir, 6400)
    ir[:, :round(.027*RATE)] = 0.
    ir /= np.linalg.norm(ir, axis=1, keepdims=True)
    return fftconvolve(signal, ir, axes=1)[:, :signal.shape[1]]


def shimmer(x, music, lead):
    """Diffuse overlapping double-speed grains into a pitched, stereo reverb."""
    source = x if lead is None else lead
    # Band-limit before octave transposition, and keep the dry attacks intact.
    clean = _filter(_filter(source, 190, "highpass"), 4200)
    n = x.shape[1]
    width = round(.096*RATE)
    grain = np.hanning(width)*.5
    padded = np.pad(clean, ((0, 0), (width, 2*width)))
    octave = np.zeros_like(clean)
    for start in range(0, n, width//4):
        length = min(n-start, width)
        octave[:, start:start+length] += padded[:, start:start+2*length:2]*grain[:length]
    high = _match(_room(octave, 2.9, 77), clean)
    low = _match(_room(clean, 2.25, 29), clean)
    # The aperture closes on rests, exposing more of the lingering harmony.
    tail = _control(music, 1.14-.49*music.phrase, n)
    return .79*x+tail*_match(.62*low+.48*high, source)*.73


def slice_beats(x, music, lead, beat):
    """Chop one beat in four, leaving the backing at its original speed."""
    source = x if lead is None else lead
    n = x.shape[1]
    # Choose the most active phase of the beat grid. A partial pickup is fine.
    phase = np.arange(len(music.attack))*2*np.pi/(beat*music.hz)
    phasor = (music.attack**2 @ np.exp(1j*phase))
    first = np.angle(phasor)*beat/(2*np.pi)
    if first < -.06:
        first += beat
    chopped = source.copy()
    for count, t in enumerate(np.arange(first+3*beat, n/RATE, 4*beat)):
        divisions = (4, 2, 4, 3)[count%4]
        width = round(beat*RATE/divisions)
        base = round(t*RATE)
        for k in range(1, divisions):
            start = base+k*width
            length = min(width, n-start)
            if length <= 0:
                break
            sample = source[:, base:base+width]
            if count%4 == 2 and k == 2:
                sample = sample[:, ::-1]
            # Brief crossfades at every join suppress clicks without moving the beat.
            pos = np.arange(length)
            edge = np.minimum(pos, width-1-pos)
            blend = np.sin(np.clip(edge/(.009*RATE), 0., 1.)*np.pi/2)**2
            pan = np.array([.96, .63] if k%2 else [.63, .96])[:, None]
            region = chopped[:, start:start+length]
            region += blend*(sample[:, :length]*pan-region)
    return x-source+chopped, chopped


def glass(x, notes, positions):
    """Strike tuned resonators at the same times and locations as the drops."""
    synth = np.zeros_like(x, dtype=np.float64)
    for (onset, release, midi, velocity), pan in zip(notes, positions):
        start = round(onset*RATE)
        length = min(x.shape[1]-start, round(RATE*np.clip(release-onset+.6, .72, 1.6)))
        t = np.arange(length)/RATE
        hz = 440*2**((midi-69)/12)
        tone = np.zeros(length)
        for ratio, level, decay in [(1., 1., .31), (2.006, .4, .16), (3.98, .3, .067),
                                    (5.43, .16, .043)]:
            if hz*ratio < RATE*.45:
                tone += level*np.sin(2*np.pi*hz*ratio*t)*np.exp(-t/decay)
        tone *= velocity*(1-np.exp(-t/.0018))*np.clip((length/RATE-t)/.055, 0., 1.)
        angle = (.12+.76*pan)*np.pi/2
        synth[:, start:start+length] += np.array([[np.cos(angle)], [np.sin(angle)]])*tone
    return .78*x+.57*_match(synth, x)


def arrange(x, style, mix, music, *, lead=None, bpm=None, notes=None, positions=None):
    """Return the stereo soundtrack and the corresponding lead for animation."""
    if style == "original" or not mix:
        return x.copy(), lead
    if style == "dive":
        wet = dive(x, music, _tempo(music, bpm))
    elif style == "shimmer":
        wet = shimmer(x, music, lead)
    elif style == "slice":
        wet, chopped = slice_beats(x, music, lead, _tempo(music, bpm))
        if lead is not None:
            lead = lead+mix*(chopped-lead)
    elif style == "glass":
        wet = glass(x, notes, positions)
    else:
        raise ValueError(f"Unknown sound style {style}")
    return _master(x+mix*(wet-x), x), lead
