"""Render piano or Basic Pitch notes as three kinetic shorts. Run python -m mathsings.motion."""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from math import cos, exp, pi, sin, sqrt
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import yaml
from numba import njit
from PIL import Image
from scipy.signal import resample_poly

from mathsings.bounce import RATE, encode
from mathsings import sound
from mathsings.light import curve, develop, dot, stroke
from mathsings.transcribe import basic_pitch_notes, piano_notes


def score(source, offset, duration, fps, *, fade_edges=True):
    """Keep the configured analysis window (and cache key) even for a short excerpt."""
    path = Path("audio") / source["audio"]
    start, end = source.get("start", 0.), source.get("end")
    track = {"piano": piano_notes, "basic_pitch": basic_pitch_notes}[source["tracker"]]
    duration = round(duration*fps)/fps
    with sf.SoundFile(path) as f:
        total = len(f)/f.samplerate
        if offset < 0 or duration <= 0 or start+offset+duration > min(end or total, total)+1e-6:
            raise ValueError("Choose a positive duration and offset within the source short")
        f.seek(round((start+offset)*f.samplerate))
        pcm = f.read(round(duration*f.samplerate), dtype="float32", always_2d=True)
        audio = resample_poly(pcm.T, RATE, f.samplerate, axis=1)[:, :round(duration*RATE)]
    audio = np.repeat(audio, 2, axis=0) if len(audio) == 1 else audio[:2]
    if fade_edges:
        sound.fade(audio, .48)
    notes = track(path, start, end).copy()
    notes[:, :2] -= offset
    notes = notes[(notes[:, 0] >= 0) & (notes[:, 0] < duration)]
    if not len(notes):
        raise ValueError("No notes detected in this excerpt")
    notes[:, 0] = np.minimum(np.rint(notes[:, 0]*fps)/fps, duration-1/fps)
    notes[:, 3] = np.clip(notes[:, 3]/max(1., np.percentile(notes[:, 3], 95)), .15, 1.15)
    return notes, audio


class Painter:
    def __init__(self, notes, size, seed):
        self.notes = notes
        self.buf = np.zeros((size[1], size[0], 3), dtype="f")
        self.rng = np.random.default_rng(seed)
        self.keys = np.unique(notes[:, 2])
        self.lo, self.hi = np.percentile(self.keys, [30, 63])

    def frame(self, t):
        self.buf.fill(0)
        self.paint(t)
        return develop(self.buf)


# Each register is a fixed-end string. Velocity impulses excite sinusoidal modes.
STRINGS = np.array([[.15, .76, 1.], [1., .19, .52], [1., .55, .09]])
WHITE = np.ones(3)


class Registers(Painter):
    """Split the pitch range and space notes evenly within each register."""
    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.row = np.searchsorted([self.lo, self.hi], notes[:, 2])
        self.x = np.full(len(notes), 540.)
        for row in range(3):
            mask = self.row == row
            keys, index = np.unique(notes[mask, 2], return_inverse=True)
            if len(keys) > 1:
                self.x[mask] = 172 + 736*index/(len(keys)-1)
        self.particles = self.rng.random((len(notes), 48, 4))


class Rain(Registers):
    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.bases = [1510., 1010., 510.]
        self.xs = np.linspace(68., 1012., 321)
        self.modes = np.arange(1., 32.)
        self.shape = np.sin(np.outer(self.modes*pi, (self.xs-68)/944))
        self.strikes = np.sin(np.outer((self.x-68)/944, self.modes*pi))
        # Strike the moving string, including residual motion from previous hits.
        self.contact = np.array([self.displacement(t, self.row[i]) @ self.strikes[i]
                                 for i, t in enumerate(notes[:, 0])])

    def displacement(self, t, row):
        ages = t-self.notes[:, 0]
        freq = (2.1+.64*row)*pi*self.modes
        waves = np.zeros_like(self.modes)
        for i in np.flatnonzero((ages > 0) & (ages < 2.5) & (self.row == row)):
            decay = np.exp(-ages[i]*(2.6+.035*self.modes**1.5))
            waves += self.notes[i, 3]*self.strikes[i]*decay*np.sin(freq*ages[i])/self.modes
        return 82*waves

    def paint(self, t):
        b = self.buf
        ages = t-self.notes[:, 0]
        live = np.flatnonzero((ages >= 0) & (ages < 2.5))
        for row, y in enumerate(self.bases):
            rgb = STRINGS[row]
            light = np.full_like(self.xs, .46)
            for i in live[self.row[live] == row]:
                age, strength = ages[i], self.notes[i, 3]
                light += 3.8*strength*exp(-6*age)*np.exp(-((self.xs-self.x[i])/113)**2)
            # Dim afterimages make the direction of travel visible.
            displacement = self.displacement(t, row) @ self.shape
            for factor, power in [(.42, .23), (.72, .45), (1., 1.8)]:
                curve(b, self.xs, y+factor*displacement, 2.6, rgb, light*power)
            for x in self.xs[[0, -1]]:
                dot(b, x, y, 7., rgb, 1.6)
                dot(b, x, y, 3.5, WHITE, 1.4)

        for i in np.flatnonzero((ages >= -.53) & (ages < 1.2)):
            age, row = ages[i], self.row[i]
            x, y, rgb = self.x[i], self.bases[row], STRINGS[row]
            y += self.contact[i]
            power = self.notes[i, 3]
            if age <= 0:
                u = (age+.53)/.53
                height = y-406*(1-u*u)
                for s in range(45):
                    f = 1-s/45
                    dot(b, x, height-s*4.6*u, (2+6*f)*power, rgb, f**3*u*.9)
                dot(b, x, height, 8+8*power, rgb, 3.5*min(1., u*5))
                dot(b, x, height, 4+5*power, WHITE, 2.*min(1., u*5))
            if age >= 0:
                flash = exp(-age*22)*power
                dot(b, x, y, 23., rgb, 3.*flash)
                dot(b, x, y, 14., WHITE, 6.*flash)
                for a, v, life, radius in self.particles[i]:
                    f = 1-age/(.26+.87*life)
                    if f <= 0:
                        continue
                    vx = (a-.5)*635*power
                    vy = -(160+v*835)*power
                    px, py = x+vx*age, y+vy*age+1080*age**2
                    if 55 < px < 1025 and py < y+100:
                        dot(b, px, py, (1.4+radius*4.2)*sqrt(f), rgb, 2.9*f)
                        if radius > .82:
                            dot(b, px, py, 2., WHITE, f)


@njit(cache=True)
def _pearl(buf, x, y, r, color, light):
    """Shade the bob with a softbox reflection and a bright refracted lower rim."""
    scale = buf.shape[1]/1080
    x, y, r = x*scale, y*scale, r*scale
    for j in range(max(0, int(y-r-1)), min(buf.shape[0], int(y+r+2))):
        for i in range(max(0, int(x-r-1)), min(buf.shape[1], int(x+r+2))):
            u, v = (i+.5-x)/r, (j+.5-y)/r
            d = u*u+v*v
            if d >= 1:
                continue
            z = sqrt(1-d)
            rim = exp(-30*(z-.35)**2)
            shine = 6*exp(-42*((u+.32)**2+(v+.46)**2)) + .75*exp(-15*(z-.22)**2)
            glow = .25 + .65*z + 2.8*rim*(.55+.42*v) + 1.4*max(0., v)
            for k in range(3):
                buf[j, i, k] = color[k]*(glow+light*2) + shine + light*.32


class Pendulum(Painter):
    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.count = 21
        self.index = np.rint(np.interp(notes[:, 2], self.keys,
                                      np.linspace(self.count-1, 0, len(self.keys))))
        self.colors = np.array([[1., .45, .06], [1., .105, .29], [.58, .12, 1.],
                                [.12, .45, 1.], [.08, 1., .86]])

    def paint(self, t):
        b = self.buf
        ages = t-self.notes[:, 0]
        active = (ages >= 0) & (ages <= 2.8)
        onsets = ages[active]
        strengths = self.notes[active, 3]
        dot(b, 540., 189., 12., WHITE, 3.)
        bobs = []
        for i in range(self.count):
            u = i/(self.count-1)
            rgb = np.array([np.interp(u*4, np.arange(5), c) for c in self.colors.T])
            # Equal frequency increments make the moving wave periodically line up.
            omega = (28-i)*2*pi/24
            length = 478+51*i
            weights = strengths*np.exp(-.68*(self.index[active]-i)**2)
            light = np.sum(weights*np.exp(-onsets*7))
            # Evaluate the entire trailing arc, including only hits already heard
            # at each sample. Every point stays on the bob's circle.
            dt = np.linspace(.34, 0., 28)
            age = onsets[None, :] - dt[:, None]
            impulses = np.where(age >= 0, np.exp(-age*2)*np.sin(omega*age), 0.) @ weights
            angle = (344*np.cos(omega*(t+.94-dt)) + 98*np.tanh(impulses))/length
            xs, ys = 540+length*np.sin(angle), 189+length*np.cos(angle)
            x, y = xs[-1], ys[-1]
            stroke(b, 540., 189., x, y, 1.7, rgb, .28+.64*light)
            curve(b, xs, ys, 5., rgb, np.linspace(0., 1., 28)**2*(.62+light))
            if light > .015:
                a = np.linspace(0., 2*pi, 96)
                r = 26+62*(1-min(1., light))
                curve(b, x+r*np.cos(a), y+r*np.sin(a), 2.2, rgb, np.full_like(a, 2*light))
            bobs.append((x, y, 18+5*u+8*light, rgb, light))
        for args in bobs:
            _pearl(b, *args)


@njit(cache=True)
def _move(grains, noise, modes, k, pulse):
    """Damped motion down the gradient of a squared polar standing-wave field."""
    for i in range(len(grains)):
        r, angle, vr, vt = grains[i, :4]
        radius = max(25., r)
        f = sin(k*r)
        dr = k*cos(k*r)
        dt = 0.
        for m in range(len(modes)):
            if modes[m] < .001:
                continue
            freq = 4+m
            f += modes[m]*cos(freq*angle)
            dt -= modes[m]*freq*sin(freq*angle)/radius
        # Limit acceleration near steep inner lobes. Noise keeps some dust airborne.
        force = -.30*f/(dr*dr+dt*dt+.0004)
        jitter = (.32+abs(f)*.62+pulse*.78)*grains[i, 4]
        vr = .64*vr+dr*force+noise[i, 0]*jitter
        vt = .64*vt+dt*force+noise[i, 1]*jitter
        r += vr
        if r < 16. or r > 485.:
            vr *= -.65
            r = max(16., min(485., r))
        grains[i, 0] = r
        grains[i, 1] = angle+vt/radius
        grains[i, 2], grains[i, 3] = vr, vt


@njit(cache=True)
def _dust(buf, grains, rotation, rings, palette):
    for i in range(len(grains)):
        r, theta, _, _, drift, size = grains[i]
        angle = theta+rotation
        wave = rings[int(r)]
        scale = .95+.035*wave
        x, y = 540+r*scale*cos(angle), 960+r*scale*sin(angle)
        power = (.26+.95*wave)*size/(.48+drift)
        dot(buf, x, y, size, palette[int(r)], power)


class Sand(Painter):
    """A stylized Chladni disc. Fixed 60 Hz steps keep preview and final in sync."""
    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.tick = -36
        self.grains = self.rng.random((30500, 6))
        self.grains[:, 0] = 16+466*np.sqrt(self.grains[:, 0])
        self.grains[:, 1] *= 2*pi
        self.grains[:, 2:4] = 0.
        self.grains[:, 4] **= 3
        self.grains[:, 4] = .22+3*self.grains[:, 4]
        self.grains[:, 5] = .73+1.53*self.grains[:, 5]**3
        self.bass = notes[notes[:, 2] <= self.lo]
        self.modes = np.zeros(7)
        self.k = .031
        self.rotation = 0.
        self.palette = np.array([[1., .69, .24], [1., .26, .043], [.94, .07, .02],
                                 [1., .34, .055], [1., .76, .26], [1., .24, .02]])
        self.palette = np.array([np.interp(np.arange(486), np.linspace(0, 485, 6), c)
                                 for c in self.palette.T]).T.copy()

    def step(self):
        t = self.tick/60
        index = max(0, np.searchsorted(self.bass[:, 0], t, side="right")-1)
        pitch = self.bass[index, 2]
        # New bass notes select angular symmetry. Melody changes radial spacing.
        self.modes *= .88
        self.modes[int(pitch)%7] += .12*1.07
        ages = t-self.notes[:, 0]
        active = (ages >= 0) & (ages < .65)
        weights = self.notes[active, 3]*np.exp(-ages[active]*8)
        pulse = weights.sum()
        treble = self.notes[active, 2] >= self.hi
        if treble.any():
            target = .024+.014*(self.notes[active, 2][treble][-1]-self.hi)/max(1, self.keys[-1]-self.hi)
            self.k += .077*(target-self.k)
        self.rotation += (.10+.12*pulse)/60
        _move(self.grains, self.rng.standard_normal((len(self.grains), 2)), self.modes,
              self.k, min(2., pulse))

    def paint(self, t):
        while self.tick < round(t*60):
            self.tick += 1
            self.step()
        r = np.arange(486)
        rings = np.zeros_like(r, dtype=float)
        for onset, _, key, power in self.notes:
            age = t-onset
            if 0 <= age < .68:
                rings += power*np.exp(-((r-age*930)/(72 if key <= self.lo else 39))**2)
        _dust(self.buf, self.grains, self.rotation, rings, self.palette)
        dot(self.buf, 540., 960., 7+9*rings[0], self.palette[0], 3.)


STYLES = {cls.__name__.lower(): cls for cls in (Rain, Pendulum, Sand)}


class Comparison:
    """Decode the three completed videos in lockstep, preserving one stereo mix."""
    def __init__(self, streams):
        self.streams = [stream.decode(video=0) for stream in streams]
        self.size = (540*len(streams), 960)

    def frame(self, t):
        strip = Image.new("RGB", self.size)
        for i, stream in enumerate(self.streams):
            im = next(stream).to_image(width=540, height=960)
            strip.paste(im, (540*i, 0))
        return strip


def compare(paths, output, audio, fps):
    with ExitStack() as stack:
        streams = [stack.enter_context(av.open(str(p))) for p in paths]
        painter = Comparison(streams)
        encode(output, painter, audio, painter.size, fps)


def main(styles=STYLES, collection="Motion", description=__doc__):
    config = yaml.safe_load(Path("mathsings.yml").read_text(encoding="utf-8"))
    opts = config["motion"]
    house = yaml.safe_load(Path("custom_config.yml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--style", choices=[*styles, "all"], default="all")
    parser.add_argument("--source", default=opts["source"], help="Configured piano or basic_pitch short")
    parser.add_argument("--offset", type=float, default=opts["offset"])
    parser.add_argument("--duration", type=float, default=opts["duration"])
    parser.add_argument("--preview", action="store_true")
    sound.options(parser, notes=True)
    args = parser.parse_args()
    source = config["shorts"].get(args.source, {})
    if source.get("tracker") not in ("piano", "basic_pitch") or "audio" not in source:
        parser.error("Choose a short with its own audio and a piano or basic_pitch tracker")
    size = ast.literal_eval(house["camera"]["resolution"])
    fps = house["camera"]["fps"]
    if args.preview:
        size, fps = (540, 960), 30
    out = Path(house["directories"]["subdirs"]["output"])
    out.mkdir(exist_ok=True, parents=True)
    notes, audio = score(source, args.offset, args.duration, fps, fade_edges=False)
    positions = None
    if args.sound == "glass":
        positions = Registers(notes, size, opts["seed"]).x/1080
    features = sound.Music(audio) if args.sound in ("dive", "shimmer", "slice") else None
    audio, _ = sound.arrange(audio, args.sound, args.mix, features, notes=notes,
                             positions=positions, bpm=args.bpm)
    sound.fade(audio, .48)
    paths = []
    suffix = sound.output_suffix(args)
    if args.wav:
        sound.write_wav(out / f"{args.source}_{collection}{suffix}.wav", audio)
    for key, style in styles.items():
        if args.style in (key, "all"):
            path = out / f"{args.source}_{style.__name__}{suffix}.mp4"
            encode(path, style(notes, size, opts["seed"]), audio, size, fps)
            paths.append(path)
    if args.style == "all":
        compare(paths, out / f"{args.source}_{collection}{suffix}.mp4", audio, fps)


if __name__ == "__main__":
    main()
