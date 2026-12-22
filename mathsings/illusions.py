"""Repeating geometry for instrumentals and vocals. Run python -m mathsings.illusions."""
from __future__ import annotations

import argparse
import ast
from math import cos, exp, pi, sin
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy.signal import resample_poly

from mathsings.bounce import RATE, encode
from mathsings.light import curve, develop
from mathsings.motion import compare
from mathsings import sound
from mathsings.sound import Music, fade
from mathsings.transcribe import _cached


def excerpt(path, start, duration):
    """Decode in sample order so MP4 priming and MP3 gapless metadata are honored."""
    first, n = round(start*RATE), round(duration*RATE)
    chunks = []
    pos = 0
    converter = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
    with av.open(str(path)) as src:
        for frame in src.decode(audio=0):
            for block in converter.resample(frame):
                if pos+block.samples > first:
                    chunks.append(block.to_ndarray()[:, max(0, first-pos):])
                pos += block.samples
            if pos >= first+n:
                break
        else:
            for block in converter.resample(None):
                if pos+block.samples > first:
                    chunks.append(block.to_ndarray()[:, max(0, first-pos):])
                pos += block.samples
    if pos < first+n:
        raise ValueError("Excerpt exceeds the recording")
    return np.ascontiguousarray(np.concatenate(chunks, axis=1)[:, :n])


def singing(path, start, mix):
    """Cache the vocal stem separately from the playback mix."""
    def separate():
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        model = get_model("htdemucs").eval()
        audio = torch.from_numpy(resample_poly(mix, model.samplerate, RATE, axis=1).copy())
        ref = audio.mean(0)
        std = ref.std().clamp_min(1e-7)
        with torch.inference_mode():
            out = apply_model(model, ((audio-ref.mean())/std)[None], shifts=0, split=True)
        voice = out[0, model.sources.index("vocals")]*std+ref.mean()
        return resample_poly(voice.numpy(), RATE, model.samplerate, axis=1)[:, :mix.shape[1]]
    return _cached(path, start, start+mix.shape[1]/RATE, "htdemucs_voice48", separate)


def palette(colors):
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    return np.array([np.interp(np.arange(512), np.linspace(0, 511, len(rgb)), channel)
                     for channel in rgb.T]).T / 255.


class Pattern:
    def __init__(self, music, size):
        self.music = music
        self.size = size


class Tunnel(Pattern):
    """Nested rounded squares with depth-dependent twist and moving edge highlights."""
    inks = palette(["4a27bc", "204ee5", "00c8ea", "89ffe4", "f3ded4", "ff785d",
                    "ed345e", "a21885", "4a27bc"])

    def __init__(self, music, size):
        super().__init__(music, size)
        self.scale = 2 if size[0] <= 540 else 1.5
        self.canvas = tuple(round(s*self.scale) for s in size)
        corners = np.arange(4)*pi/2
        angles = (corners[:, None]+np.linspace(0, pi/2, 22)).ravel()
        self.corner = np.repeat(np.exp(1j*(corners+pi/4))*2**.5, 22)
        self.arc = np.exp(1j*angles)
        self.center = complex(*self.canvas)/2

    def frame(self, t):
        clock, voice, bass, air, attack = self.music.at(t)
        image = Image.new("RGB", self.canvas, (5, 3, 17))
        draw = ImageDraw.Draw(image)
        depth = clock*2.7+.34*bass
        for layer in range(int(depth)-2, int(depth)+41):
            z = layer-depth
            radius = .99*self.canvas[0]*exp(-.143*z)
            delay = max(0., (22-z)*.026)
            _, phrase, low, treble, hit = self.music.at(t-delay)
            twist = .114*z+.39*clock+.54*sin(.33*z-.9*clock)+.21*phrase
            origin = self.center + self.canvas[0]*min(1., max(0., z/12))*complex(
                .115*sin(clock*.8), .15*cos(clock*.62))
            rounding = .17+.36*voice+.10*sin(z*.35+clock)
            shape = ((1-rounding)*self.corner+rounding*self.arc)*radius*np.exp(1j*twist)
            color = self.inks[int((layer*.052+.038*clock)%1*511)]
            glow = (.66+.29*phrase+.25*hit)*min(1., max(0., (38-z)/11))
            for scale, tint in [(1., color*.44), (.984, color*.92+.08), (.964, color*.75),
                                (.93+.025*low, color*.23), (.912, color*.053)]:
                ring = origin+scale*shape
                rgb = np.minimum(255, 255*tint*glow+np.array([4, 3, 13])).astype(int)
                draw.polygon(np.column_stack([ring.real, ring.imag]).ravel().tolist(), tuple(rgb))
        return image.resize(self.size, Image.Resampling.BOX if self.scale == 2 else Image.Resampling.BILINEAR)


class Lines(Pattern):
    def __init__(self, music, size):
        super().__init__(music, size)
        self.buf = np.zeros((size[1], size[0], 3), dtype=np.float32)

    def frame(self, t):
        self.buf.fill(0)
        self.paint(t)
        return develop(self.buf)


class Iris(Lines):
    """Counter-rotating sets of fine, interlaced petals with a moving aperture."""
    colors = palette(["ff7d2a", "f7d568", "22c6a3", "06aacc", "1642d4", "a577f7"])

    def __init__(self, music, size):
        super().__init__(music, size)
        self.theta = np.linspace(0., 2*pi, 881)

    def paint(self, t):
        clock, voice, bass, air, attack = self.music.at(t)
        # One continuous curve per layer. Phase offsets across the stack make
        # the intersections appear to weave over and under neighboring curves.
        a = self.theta
        hole = 37+60*voice
        for j in range(64):
            u = j/63
            _, v, low, bright, hit = self.music.at(t-.44*u)
            spin = .32*clock+.85*u+.25*sin(3.1*u+clock)+.15*air
            phase = 8*a+spin*8
            folded = .5+.5*np.cos(phase)
            radius = hole+u*172+(76+158*u+18*low)*folded
            angle = a+(.083+.046*v)*np.sin(phase+.7*u)+.065*np.sin(2*phase-2*u)
            gain = (.33+.48*hit+.25*v)*(.42+.8*folded)
            curve(self.buf, 540+radius*np.cos(angle), 960+radius*np.sin(angle),
                  1.65, self.colors[round(511*u)], gain)

        # The second family spirals the other way through the open centre.
        for j in range(23):
            u = j/22
            phase = 8*a-clock*2.1+u*3.6
            radius = hole*(.65+.35*u)+(31+77*u+24*air)*(.5+.5*np.cos(phase))
            angle = a-.107*np.sin(phase)
            curve(self.buf, 540+radius*np.cos(angle), 960+radius*np.sin(angle),
                  1.55, self.colors[round(185*u)], (.56+.3*np.cos(phase))*(.73+.7*voice))


class Choir(Lines):
    """A mirrored stack of contour lines. Syllables open the gap between two folds."""
    colors = palette(["ffde8e", "ff9947", "ff3946", "ef155a", "a62597", "5934bc", "192994"])

    def __init__(self, music, size):
        super().__init__(music, size)
        self.x = np.linspace(-1., 1., 361)

    def paint(self, t):
        clock, voice, bass, air, attack = self.music.at(t)
        x = self.x
        window = (1-x*x)**1.25
        for j in range(74):
            u = j/73
            _, v, low, bright, hit = self.music.at(t-.87*u)
            # Both edges meet at the sides. The opening at the center tracks
            # the singer now, the outer contours carry earlier syllables away.
            height = 14+610*u+window*(24+v*(136-56*u)+low*47)
            phase = 5.8*x-7*u+clock*1.4
            pleat = (30+50*u+40*low)*np.sin(phase)+27*np.sin(2*phase+.9*clock)
            ridge = 80*np.sin(x*3.2+clock*.61+u*4)+44*np.cos(7*x-clock*.61)
            gain = (.91+.42*hit+.64*bright)*np.maximum(0, 1-x**8)**.6
            gain *= (.6+.4*np.cos(phase+u*2))*(1-u**5)
            for s in (-1, 1):
                displace = (pleat*s+ridge)*window
                y = 960+s*height+displace*(.24+u*.71)
                xx = 540+475*x*(.87+.126*np.cos(7*u+clock*.63)) + s*55*sin(u*6)*window
                curve(self.buf, xx, y, 2.4, self.colors[round(511*u)], gain*(1+.42*s*np.sin(phase)))
        # Repeated partials make a fine luminous seam in the opening.
        for j in range(11):
            u = j/10
            ys = 960+window*(24*np.sin(x*5+clock)+voice*(32+24*air)*np.sin(8*x+4*u-clock*3))
            curve(self.buf, 540+390*x, ys, 1.5, self.colors[round(146*u)],
                  window*(.17+.95*voice)*(.8+.18*cos(5*u)))


STYLES = {cls.__name__.lower(): cls for cls in (Tunnel, Iris, Choir)}


def main():
    config = yaml.safe_load(Path("mathsings.yml").read_text(encoding="utf-8"))
    house = yaml.safe_load(Path("custom_config.yml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", help="Short with its own audio in mathsings.yml")
    source.add_argument("--audio", type=Path, help="Use an audio or video file directly")
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--vocals", action="store_true", help="Separate singing with HTDemucs")
    voice.add_argument("--voice-stem", type=Path, help="Aligned full-length isolated vocal")
    parser.add_argument("--offset", type=float, default=0., help="Seconds from source start")
    parser.add_argument("--duration", type=float, default=10.4)
    parser.add_argument("--style", choices=[*STYLES, "all"], default="all")
    parser.add_argument("--preview", action="store_true")
    sound.options(parser)
    args = parser.parse_args()
    size = ast.literal_eval(house["camera"]["resolution"])
    fps = house["camera"]["fps"]
    if args.preview:
        size, fps = (540, 960), 30
    duration = round(args.duration*fps)/fps
    if duration <= 0 or args.offset < 0:
        parser.error("Choose a positive duration and a nonnegative offset")
    start = args.offset
    bpm = args.bpm
    if args.audio:
        path, name = args.audio, args.audio.stem
    else:
        name = args.source or config["motion"]["source"]
        cfg = config["shorts"].get(name, {})
        if "audio" not in cfg:
            parser.error("Choose a source with its own audio or pass --audio")
        path = Path("audio")/cfg["audio"]
        if bpm is None:
            bpm = cfg.get("bpm")
        start += cfg.get("start", 0.)
        if cfg.get("end") is not None and start+duration > cfg["end"]+1e-6:
            parser.error("Excerpt exceeds the configured short")
    mix = excerpt(path, start, duration)
    lead = None
    if args.voice_stem:
        lead = excerpt(args.voice_stem, start, duration)
    elif args.vocals:
        lead = singing(path, start, mix)
    music = Music(mix, lead)
    mix, lead = sound.arrange(mix, args.sound, args.mix, music, lead=lead, bpm=bpm)
    if args.sound == "slice" and args.mix:
        music = Music(mix, lead)
    fade(mix)
    out = Path(house["directories"]["subdirs"]["output"])
    out.mkdir(exist_ok=True, parents=True)
    suffix = sound.output_suffix(args)
    if args.wav:
        sound.write_wav(out / f"{name}_Illusions{suffix}.wav", mix)
    paths = []
    for key, style in STYLES.items():
        if args.style in (key, "all"):
            target = out / f"{name}_{style.__name__}{suffix}.mp4"
            encode(target, style(music, size), mix, size, fps)
            paths.append(target)
    if args.style == "all":
        compare(paths, out / f"{name}_Illusions{suffix}.mp4", mix, fps)


if __name__ == "__main__":
    main()
