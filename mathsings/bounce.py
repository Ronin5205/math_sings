"""A gravity-driven bouncing ball short. Run from the project root with Python."""
from __future__ import annotations

import argparse
import ast
from bisect import bisect_right
from fractions import Fraction
from heapq import heappop, heappush
from math import atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import yaml
from PIL import Image
from scipy.signal import butter, sosfilt, resample_poly


PERIOD = 1370 / 60
RATE = 48000
# Positions and velocities are in 1080p pixels and physical seconds.
GRAVITY = 181.47848280361345
RING, WIDTH = 450, 5
BALL = .065 * 1920 / 8
GOLD = np.array([255, 212, 59], dtype=np.float32)
LIMIT = RING - BALL
CENTER = np.array([540, 925])
TAU = 2 * pi
TRAIL = ((18., 4., .56), (24., 2.5, .36), (28., 1.5, .21))


# A closed gradient from honey through coral, orchid and periwinkle to sea glass.
PALETTE = np.array([[255,207,83], [255,141,88], [255,97,134], [243,117,209],
                    [190,142,255], [124,162,255], [84,212,255], [73,236,202],
                    [144,234,142], [223,232,109]], dtype='f')
COMET = ((20., 8., .72), (33., 6., .58), (43., 4.5, .46),
         (51., 3.5, .36), (58., 2.5, .26), (64., 1.5, .18))


def rainbow(t):
    phase = (t*3/PERIOD % 1)*len(PALETTE)
    i = int(phase)
    u = phase-i
    return PALETTE[i]*(1-u) + PALETTE[(i+1) % len(PALETTE)]*u


def voices(path, start, dry):
    """Use the kit's full-track Demucs cache. New songs can use a three-band split."""
    import hashlib
    tag = hashlib.sha1(f"{path.resolve()}|{path.stat().st_mtime}|0.0|None".encode()).hexdigest()[:12]
    prefix = f"{path.stem[:40]}_{tag}_stem_"
    files = [Path("renders/_cache")/(prefix+name+".wav") for name in ("bass","other","drums")]
    if all(p.is_file() for p in files):
        stems = []
        for p in files:
            sr = sf.info(p).samplerate
            buf, _ = sf.read(p, start=round(start*sr), frames=round(PERIOD*sr)+4,
                             dtype="float32", always_2d=True)
            stems.append(resample_poly(buf, RATE, sr, axis=0)[:len(dry)])
        if all(s.shape == dry.shape for s in stems):
            print("Using cached bass, melodic and drum stems", flush=True)
            return stems
    low = sosfilt(butter(2, 170, fs=RATE, output="sos"), dry, axis=0)
    high = sosfilt(butter(2, 3200, btype="highpass", fs=RATE, output="sos"), dry, axis=0)
    return low, dry-low-high, high


def spectrum(stems):
    """Twelve frequency bands per frame, from bass at the hit to treble at the edges."""
    from scipy.ndimage import gaussian_filter1d
    window = np.hanning(4096).astype('f')
    curves = []
    for stem, edges in zip(stems, ((30,62,98,160), (155,280,490,850,1500,3200),
                                   (1700,3200,5400,8000,14000))):
        mono = np.pad(stem.mean(axis=1), len(window)//2)
        frames = np.lib.stride_tricks.sliding_window_view(mono, len(window))[::RATE//60]
        fft = np.abs(np.fft.rfft(frames*window))
        bins = np.rint(np.asarray(edges)*len(window)/RATE).astype(int)
        for left, right in zip(bins, bins[1:]):
            curve = np.linalg.norm(fft[:, left:right], axis=1)
            curves.append(np.sqrt(np.clip(curve/max(1e-5,np.percentile(curve,95)), 0, 1)))
    return gaussian_filter1d(np.stack(curves, axis=1), 1.1, axis=0)


def accent_voices(out, stems, start, env, volume):
    """Layer a tight bass attack, a stereo melody double and a short drum transient."""
    for index, (delay, decay, gain) in enumerate(((.003,.095,.45), (.024,.15,.88), (.009,.048,.52))):
        offset = round(delay*RATE)
        n = len(env)-offset
        if n <= 0:
            continue
        dt = np.arange(n)/RATE
        shape = env[offset:]*(1-np.exp(-dt*450))*np.exp(-dt/decay)
        layer = stems[index][start:start+n]
        if index == 1:
            layer = layer[:, ::-1]
        out[start+offset:start+len(env)] += layer*(shape*gain*volume)[:, None]


class Orbit:
    """Ballistic arcs between exact contacts with an energy-adding rim."""
    def __init__(self, gain, speed_limit):
        x, y, vx, vy = -250.85804865, -113.73542463, 68.48153105, 249.73737009
        t, g = 0., GRAVITY
        self.path = [(t, x, y, vx, vy)]
        self.hits, self.strength = [], []
        while True:
            # The center touches the wall at |p + v dt + g dtÂ²/2| = LIMIT.
            roots = np.roots([g*g/4, g*vy, vx*vx+vy*vy+g*y, 2*(x*vx+y*vy),
                              x*x+y*y-LIMIT*LIMIT])
            dt = min(r.real for r in roots if abs(r.imag)<1e-7 and r.real>1e-7)
            t += float(dt)
            if t >= PERIOD:
                break
            x, y = x+dt*vx, y+dt*vy+g*dt*dt/2
            vy += g*dt
            angle = atan2(y, x)
            nx, ny = cos(angle), sin(angle)
            normal = vx*nx + vy*ny
            # Reflect, then apply a boost that tapers off near the speed limit.
            boost = 1 + gain*max(0., 1-(vx*vx+vy*vy)/speed_limit**2)
            vx, vy = (vx-2*normal*nx)*boost, (vy-2*normal*ny)*boost
            self.hits.append((t, angle))
            self.strength.append(min(1., normal*(1+boost)/(1.65*speed_limit)))
            self.path.append((t, x, y, vx, vy))

    def state(self, t):
        k = bisect_right(self.path, (t, float('inf'))) - 1
        t0, x, y, vx, vy = self.path[k]
        dt = t-t0
        return x+vx*dt, y+vy*dt+.5*GRAVITY*dt*dt, vx, vy+GRAVITY*dt


def add_thumps(out, orbit, volume):
    """Short pitched membrane strike plus a dry attack, panned to the contact."""
    dt = np.arange(round(.17*RATE))/RATE
    attack = 1 - np.exp(-dt*2700)
    for (t, angle), strength in zip(orbit.hits, orbit.strength):
        start = round(t*RATE)
        # Integrate an exponentially falling frequency for the low knock.
        phase = (79-14*strength)*dt + 2.4*(1-np.exp(-dt*84))
        low = np.sin(TAU*phase)*np.exp(-dt*29)
        tap = np.sin(TAU*dt*683)*np.exp(-dt*156) + .48*np.sin(TAU*dt*1532)*np.exp(-dt*290)
        mono = attack*(low + .39*tap)*volume*(.56+.44*strength)
        pan = .24*cos(angle)
        chunk = out[start:start+len(dt)]
        chunk += mono[:len(chunk), None]*[1-pan, 1+pan]


class SplitOrbit:
    """Event-driven elastic disks. Only a hit on the ring creates a new disk."""
    def __init__(self, final_count=100):
        if not isinstance(final_count, int) or final_count < 2:
            raise ValueError("final_count must be an integer of at least 2")
        # Keep the original opening fall and the first hit on the music drop.
        self.paths = []
        self.events = []
        self.contacts = []
        self.add(0., -250.85804865, -113.73542463, 68.48153105, 249.73737009)
        while len(self.paths) < final_count:
            t, i, j, rev_i, rev_j = heappop(self.events)
            if len(self.paths[i]) != rev_i or (j >= 0 and len(self.paths[j]) != rev_j):
                continue  # another collision changed a predicted trajectory
            x, y, vx, vy = self.state(i, t)
            if j < 0:
                nx, ny = x/LIMIT, y/LIMIT
                dot = vx*nx + vy*ny
                vx, vy = vx-2*dot*nx, vy-2*dot*ny
                self.paths[i].append((t, x, y, vx, vy))
                self.predict(i)
                self.contacts.append((t, atan2(y, x)))
                self.split(i, t, x, y, vx, vy)
            else:
                u, v, ux, uy = self.state(j, t)
                nx, ny = (x-u)/(2*BALL), (y-v)/(2*BALL)
                dot = (vx-ux)*nx + (vy-uy)*ny
                self.paths[i].append((t, x, y, vx-dot*nx, vy-dot*ny))
                self.paths[j].append((t, u, v, ux+dot*nx, uy+dot*ny))
                self.predict(i)
                self.predict(j, skip=i)

        # Stretch the crowded part of the simulation, keeping the opening 1:1.
        # Stop between two impacts so every contact onscreen produces a copy.
        while True:
            t, i, j, ri, rj = self.events[0]
            if len(self.paths[i]) == ri and (j < 0 or len(self.paths[j]) == rj):
                break
            heappop(self.events)
        self.end = (self.contacts[-1][0]+t)/2
        self.ramp = min(3., .9*self.end)
        span = PERIOD-1/30-self.ramp
        self.factor = (span/(self.end-self.ramp)-1)/span
        self.hits = [(self.screen_time(t), a) for t, a in self.contacts]

    def physical_time(self, t):
        dt = max(0., t-self.ramp)
        return min(self.end, min(t, self.ramp) + dt/(1+self.factor*dt))

    def screen_time(self, t):
        dt = max(0., t-self.ramp)
        return min(t, self.ramp) + dt/(1-self.factor*dt)

    def add(self, t, x, y, vx, vy):
        self.paths.append([(t, x, y, vx, vy)])
        self.predict(len(self.paths)-1)

    def state(self, i, t):
        path = self.paths[i]
        k = bisect_right(path, (t, float('inf'))) - 1
        t0, x, y, vx, vy = path[k]
        dt = t-t0
        return x+vx*dt, y+vy*dt+.5*GRAVITY*dt*dt, vx, vy+GRAVITY*dt

    def predict(self, i, skip=None):
        path = self.paths[i]
        t, x, y, vx, vy = path[-1]
        g = GRAVITY
        roots = np.roots([g*g/4, g*vy, vx*vx+vy*vy+g*y, 2*(x*vx+y*vy),
                          x*x+y*y-LIMIT*LIMIT])
        dt = min(r.real for r in roots if abs(r.imag)<1e-7 and r.real>1e-7)
        heappush(self.events, (float(t+dt), i, -1, len(path), 0))
        for j, other in enumerate(self.paths):
            if j == i or j == skip:
                continue
            # Relative motion is linear since gravity is the same for both.
            u, v, ux, uy = self.state(j, t)
            dx, dy, du, dv = x-u, y-v, vx-ux, vy-uy
            b = dx*du+dy*dv
            if b >= 0:
                continue
            a = du*du+dv*dv
            c = dx*dx+dy*dy-(2*BALL)**2
            disc = b*b-a*c
            if disc > 0 and c > 1e-6:
                heappush(self.events, (t+c/(-b+sqrt(disc)), i, j, len(path), len(other)))

    def split(self, i, t, x, y, vx, vy):
        angle = atan2(y, x)
        tangential = (x*vy-y*vx)/LIMIT
        side = -1 if tangential > 0 else 1
        occupied = [self.state(j, t)[:2] for j in range(len(self.paths)) if j != i]
        # Place the duplicate just beside the parent, with a small inward gap.
        for step in range(1, 60):
            for sign in (side, -side):
                theta = angle + sign*step*(2*BALL+1)/LIMIT
                nx, ny = cos(theta), sin(theta)
                px, py = (LIMIT-1)*nx, (LIMIT-1)*ny
                if all((px-u)**2+(py-v)**2 > (2*BALL+.1)**2 for u,v in occupied):
                    speed = hypot(vx, vy)
                    tangent = sign*.46*speed
                    inward = sqrt(speed*speed-tangent*tangent)
                    self.add(t, px, py, -inward*nx-tangent*ny, -inward*ny+tangent*nx)
                    return
        raise ValueError("No room on the ring for another ball")


def soundtrack(cfg, orbit):
    """Keep one stereo playhead. Crossfade between covered and dry at each impact."""
    path = Path("audio") / cfg["audio"]
    count = round(PERIOD * RATE)
    head = round(.12 * RATE)
    with sf.SoundFile(path) as song:
        sr = song.samplerate
        start = round(cfg["start"] * sr)
        lead = min(round(.12 * sr), start)
        song.seek(start - lead)
        data = song.read(lead + round(PERIOD * sr) + 1, always_2d=True, dtype="float32")
    data = resample_poly(data, RATE, sr, axis=0)
    head = min(head, round(lead * RATE / sr))
    dry = data[head:head+count, :2].copy()
    if len(dry) != count:
        raise ValueError(f"Need {PERIOD:.2f} seconds of music after start")
    if dry.shape[1] == 1:
        dry = np.repeat(dry, 2, axis=1)
    if head:
        # Ease into the pre-roll on the last beat, so replay has no hard cut.
        w = np.sin(np.linspace(0, pi/2, head))[:, None]**2
        dry[-head:] += (data[:head, :2] - dry[-head:]) * w
    return mix_track(cfg, orbit, dry)


def mix_track(cfg, orbit, dry):
    count = len(dry)
    path = Path("audio") / cfg["audio"]
    filt = butter(2, cfg["cutoff_hz"], fs=RATE, output="sos")
    covered = sosfilt(filt, np.vstack((dry[-RATE//4:], dry)), axis=0)[-count:]
    covered *= cfg["covered_gain"]
    solo = isinstance(orbit, Orbit)
    bands = None
    if solo:
        stems = voices(path, cfg["start"], dry)
        bands = spectrum(stems)
    # Overlap the clear windows without adding the music to itself.
    seconds = cfg["clear_seconds"] if solo else 1.
    length = round(seconds*RATE)
    attack, release = min(288, length//4), min(6720 if solo else 8640, length//3)
    env = np.ones(length)
    env[:attack] = np.sin(np.linspace(0, pi/2, attack))**2
    env[-release:] = np.cos(np.linspace(0, pi/2, release))**2
    mix = np.zeros(count)
    starts = [round(t*RATE) for t, _ in orbit.hits]
    for start in starts:
        section = mix[start:start+length]
        np.maximum(section, env[:len(section)], out=section)
    out = covered + (dry-covered)*mix[:, None]
    if solo:
        for start in starts:
            accent_voices(out, stems, start, env[:count-start], cfg["voice_level"])
        add_thumps(out, orbit, cfg["impact_level"])
    out[-RATE//25:] *= np.cos(np.linspace(0, pi/2, RATE//25))[:, None]**2
    out *= .89 / max(1., np.max(np.abs(out)))
    return np.ascontiguousarray(out.T, dtype=np.float32), bands


class Painter:
    """Solid pen on black. The two color accents stay within the stroke."""
    def __init__(self, orbit, clear):
        self.orbit, self.clear = orbit, clear
        self.bg = np.zeros((1920, 1080, 3), dtype=np.uint8)
        y, x = np.ogrid[:1920, :1080]
        x, y = x - CENTER[0], y - CENTER[1]
        d = np.hypot(x, y) - RING
        coverage = np.clip((WIDTH+1)/2 - abs(d - WIDTH/2), 0, 1)
        self.pixels = iy, ix = np.nonzero(coverage)
        self.alpha = coverage[iy, ix, None]
        self.angle = np.arctan2(iy - CENTER[1], ix - CENTER[0])
        blend = (.5 + .5*np.cos(self.angle + 2.45))[:, None]
        self.color = blend * [69, 129, 155] + (1-blend) * [109, 91, 159]
        self.bg[self.pixels] = self.color * self.alpha

        self.angles = np.linspace(-pi, pi, 4096, endpoint=False)
        self.bin = np.rint((self.angle+pi)*4096/TAU).astype(int) % 4096
        self.grids = {}
        for radius in {BALL, *(r for _, r, _ in TRAIL+COMET)}:
            pad = int(np.ceil(radius))+1
            self.grids[radius] = np.ogrid[-pad:pad+1, -pad:pad+1]

    def disk(self, data, cx, cy, radius, opacity, color=GOLD):
        # Only the outer pixel is antialiased. The rest is flat color.
        y, x = self.grids[radius]
        rx, ry = round(cx), round(cy)
        pad = y.size // 2
        alpha = np.clip(radius+.5-np.hypot(x+(rx-cx), y+(ry-cy)), 0, 1)
        patch = data[ry-pad:ry+pad+1, rx-pad:rx+pad+1]
        np.maximum(patch, color*(opacity*alpha[..., None]), out=patch, casting="unsafe")

    def frame(self, t):
        data = self.bg.copy()
        # Combine simultaneous highlights on the stroke without adding brightness.
        accent = np.zeros_like(self.angles)
        for hit, angle in self.orbit.hits:
            age = t-hit
            if age < -1e-8:
                break
            if age >= self.clear:
                continue
            phase = age / self.clear
            distance = np.abs((self.angles-angle+pi) % TAU - pi)
            offset = np.abs(distance - pi*phase)
            wave = np.clip((.14-offset)/.12, 0, 1) * min(1., (1-phase)*5)
            np.maximum(accent, wave, out=accent)
        data[self.pixels] = (self.color + (GOLD-self.color)*accent[self.bin, None]) * self.alpha

        now = self.orbit.physical_time(t)
        for i, path in enumerate(self.orbit.paths):
            if path[0][0] > now+1e-8:
                break
            x, y, vx, vy = self.orbit.state(i, now+1e-9)
            self.disk(data, x+CENTER[0], y+CENTER[1], BALL, 1.)
            # Three tiny dots along the actual path, ending 14 px past the ball.
            speed = max(hypot(vx, vy), 180.)
            for dist, radius, opacity in TRAIL:
                past = now-dist/speed
                if past >= path[0][0]:
                    px, py, _, _ = self.orbit.state(i, past)
                    self.disk(data, px+CENTER[0], py+CENTER[1], radius, opacity)
        return Image.fromarray(data)


class ImpactPainter(Painter):
    """Displace a short section of the ring, then let it spring back."""
    def __init__(self, orbit, bands):
        super().__init__(orbit, None)
        # Pool adjacent frequency bands in pairs. The center is shared by both sides.
        self.bands = np.sqrt(np.mean(bands.reshape(len(bands), 6, 2)**2, axis=2))
        self.bar_lifetime = .68
        self.bar_radius = 8.
        y, x = np.ogrid[:1920, :1080]
        x, y = x-CENTER[0], y-CENTER[1]
        r = np.hypot(x, y)-RING
        iy, ix = np.where((r > -16) & (r < 80))
        a = np.arctan2(iy-CENTER[1], ix-CENTER[0])
        indices = np.rint((a+pi)*4096/TAU).astype(int) % 4096
        order = np.argsort(indices)
        self.iy, self.ix = iy[order], ix[order]
        self.index = indices[order]
        self.offset = np.searchsorted(self.index, np.arange(4097))
        self.radial = r[self.iy, self.ix].astype('f')
        mix = (.5+.5*np.cos(self.angles+2.45))[:, None]
        self.rim = mix*[69, 129, 155]+(1-mix)*[109, 91, 159]

    def strike(self, data, age, angle, strength):
        # A damped local deflection splits into two smaller traveling ripples.
        delta = (self.angles-angle+pi) % TAU - pi
        d = abs(delta)
        peak = 18 + 20*strength
        decay = np.exp(-age*13)
        bend = peak*1.55*decay*sin(41*age)*np.exp(-(d/(.165+.4*age))**2)
        ripple = d - 4.9*age
        envelope = min(1., (.34-age)/.075)
        bend += peak*.34*sin(min(pi/2, age*27))*np.exp(-age*6)*np.exp(-(ripple/.095)**2)
        bend *= envelope
        ink = np.maximum(np.exp(-d*3.8-age*8), np.exp(-(ripple/.18)**2-age*3))*envelope
        width = WIDTH + 7*ink
        color = self.rim + (GOLD-self.rim)*np.minimum(1., ink*1.8)[:, None]
        # Redraw only the affected arc, including both sides of the angle seam.
        active = d < .58+4.9*age
        edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for left, right in edges.reshape(-1, 2):
            s = slice(self.offset[left], self.offset[right])
            bins = self.index[s]
            z = self.radial[s] - bend[bins]
            w = width[bins]
            alpha = np.clip((w+1)/2 - abs(z-w/2), 0, 1)
            data[self.iy[s], self.ix[s]] = color[bins]*alpha[:, None]

        return bend + width

    def pillars(self, data, age, angle, strength, edge, t):
        # Follow the moving outer edge. Mirror the frequency bands across the hit.
        u = age/self.bar_lifetime
        level = self.bands[round(t*60)]
        attack = .5+.5*min(1., age/.04)
        fade = attack*(1-u**2)
        radius = self.bar_radius
        pad = int(np.ceil(radius+1))
        for j in range(-5, 6):
            a = angle + j*.063
            nx, ny = cos(a), sin(a)
            index = round((a+pi)*4096/TAU) % 4096
            base = RING + (edge[index] if edge is not None else WIDTH) + radius + 5
            # Allow extra reach at the top and bottom, within the portrait crop.
            room = min(94., (535-radius)/max(.01,abs(nx))-base)
            taper = 1 - .64*(abs(j)/5)**1.7
            length = room*(.18+.82*level[abs(j)])*taper*fade*(.83+.17*strength)
            x0, y0 = CENTER + base*np.array([nx, ny])
            x1, y1 = x0+nx*length, y0+ny*length
            l, r = int(min(x0,x1))-pad, int(max(x0,x1))+pad+1
            b, h = int(min(y0,y1))-pad, int(max(y0,y1))+pad+1
            y, x = np.ogrid[b:h, l:r]
            along = np.clip((x-x0)*nx+(y-y0)*ny, 0., length)
            dist = np.hypot(x-x0-along*nx, y-y0-along*ny)
            weight = np.clip(radius+.5-dist, 0., 1.) * min(1., 1.6*fade)
            color = rainbow(t-age+j*.238)
            data[b:h, l:r] = np.maximum(data[b:h, l:r], color*weight[..., None])

    def boundary(self, t):
        data = self.bg.copy()
        i = bisect_right(self.orbit.hits, (t+1e-8, float('inf'))) - 1
        # Bars have their own decay. A later hit must not cut the previous fan short.
        edge = None
        while i >= 0:
            hit, angle = self.orbit.hits[i]
            age = max(0., t-hit)
            if age >= self.bar_lifetime:
                break
            strength = self.orbit.strength[i]
            if age < .34:
                edge = self.strike(data, age, angle, strength)
            self.pillars(data, age, angle, strength, edge, t)
            i -= 1
        return data

    def frame(self, t):
        data = self.boundary(t)
        x, y, vx, vy = self.orbit.state(t)
        self.disk(data, x+CENTER[0], y+CENTER[1], BALL, 1., rainbow(t))
        for dist, radius, opacity in COMET:
            past = t-dist/max(180., hypot(vx, vy))
            if past >= 0:
                px, py, _, _ = self.orbit.state(past)
                self.disk(data, px+CENTER[0], py+CENTER[1], radius, opacity, rainbow(past))
        return Image.fromarray(data)


def render(preview, multiply=False):
    settings = yaml.safe_load(Path("mathsings.yml").read_text(encoding="utf-8"))["shorts"]["Bounce"]
    house = yaml.safe_load(Path("custom_config.yml").read_text(encoding="utf-8"))
    size = ast.literal_eval(house["camera"]["resolution"])
    fps = house["camera"]["fps"]
    if preview:
        size, fps = (540, 960), 30
    name = "Bounce_multiply" if multiply else "Bounce"
    if preview:
        name += "_preview"
    path = Path(house["directories"]["subdirs"]["output"]) / (name + ".mp4")
    path.parent.mkdir(exist_ok=True, parents=True)
    if multiply:
        orbit = SplitOrbit(settings["final_count"])
    else:
        orbit = Orbit(settings["boost"], settings["speed_limit"])
    print(f"{len(orbit.hits)} ring hits", flush=True)
    audio, bands = soundtrack(settings, orbit)
    painter = Painter(orbit, 1.) if multiply else ImpactPainter(orbit, bands)
    encode(path, painter, audio, size, fps)


def encode(path, painter, audio, size=(1080, 1920), fps=60):
    tmp = path.with_suffix(".part.mp4")
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as container:
        video = container.add_stream("libx264", rate=fps)
        video.cctx.width, video.cctx.height = size
        video.cctx.pix_fmt = "yuv420p"
        video.cctx.options = {"crf": "16", "preset": "veryfast"}
        music = container.add_stream("aac", rate=RATE)
        music.cctx.layout = "stereo"
        music.cctx.bit_rate = 256000
        pos = 0
        for i in range(round(audio.shape[1]*fps/RATE)):
            im = painter.frame(i/fps)
            if im.size != size:
                im = im.resize(size, Image.Resampling.LANCZOS)
            vf = av.VideoFrame.from_image(im)
            vf.pts, vf.time_base = i, Fraction(1, fps)
            container.mux(video.encode(vf))
            while pos < min(audio.shape[1], round((i+1)*RATE/fps)):
                buf = np.ascontiguousarray(audio[:, pos:pos+1024])
                af = av.AudioFrame.from_ndarray(buf, format="fltp", layout="stereo")
                af.sample_rate, af.pts, af.time_base = RATE, pos, Fraction(1, RATE)
                container.mux(music.encode(af))
                pos += buf.shape[1]
            if i % (fps*4) == 0:
                print(f"{i/fps:.0f} s rendered", flush=True)
        container.mux(video.encode(None))
        container.mux(music.encode(None))
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--multiply", action="store_true", help="Render the earlier split-ball version")
    args = parser.parse_args()
    render(args.preview, args.multiply)
