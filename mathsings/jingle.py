"""Beat-synced Jingle Bells Shorts. Run from the project root."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from math import atan2, cos, hypot, sin, sqrt
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image

from bounce import (BALL, CENTER, COMET, GRAVITY, LIMIT, RATE, ImpactPainter,
                    Orbit, encode, mix_track, rainbow)

FPS = 60
FRAMES = 1600
DURATION = FRAMES / FPS
FIRST = 1.93842587724


def music(cfg):
    """Read only the requested MP4's audio, preserving its original tempo."""
    with av.open(str(Path("audio") / cfg["audio"])) as src:
        conv = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        samples = [f.to_ndarray() for frame in src.decode(audio=0) for f in conv.resample(frame)]
        samples.extend(f.to_ndarray() for f in conv.resample(None))
    start = round(cfg["start"]*RATE)
    length = round(DURATION*RATE)
    clip = np.concatenate(samples, axis=1)[:, start:start+length].T.copy()
    if len(clip) != length:
        raise ValueError("Jingle Bells excerpt exceeds source duration")
    clip[:960] *= np.sin(np.linspace(0, np.pi/2, 960))[:, None]**2
    return clip


def grid(bpm, multiply):
    # Two pickup beats, then the accented quarter notes. The fast version
    # doubles again on the final refrain. Snap contacts to the nearest frame.
    ticks = list(range(2, 18, 2))
    if multiply:
        ticks += list(range(18, 46))
    else:
        ticks += list(range(18, 34)) + list(np.arange(34., 45.25, .5))
    return [round(beat*60*FPS/bpm)/FPS for beat in ticks]


def fall(dt):
    x, y = -251., -189.
    vx = (LIMIT*cos(FIRST)-x)/dt
    vy = (LIMIT*sin(FIRST)-y)/dt - .5*GRAVITY*dt
    return (0., x, y, vx, vy)


class Fast(Orbit):
    """Solve for the launch speed needed to reach the rim on the next beat."""
    def __init__(self, bpm):
        times = grid(bpm, False)
        self.path = [fall(times[0])]
        self.hits, self.strength = [], []
        for t, end in zip(times, times[1:]+[DURATION+.32]):
            x, y, vx, vy = self.state(t)
            a = atan2(y, x)
            nx, ny = cos(a), sin(a)
            radial = vx*nx + vy*ny
            assert radial > 0 and abs(hypot(x,y)-LIMIT) < 1e-5
            magnitude = hypot(vx, vy)
            dx, dy = (vx-2*radial*nx)/magnitude, (vy-2*radial*ny)/magnitude
            dt = end-t
            h = y + .5*GRAVITY*dt*dt
            b = x*dx + h*dy
            speed = (sqrt(b*b+LIMIT*LIMIT-x*x-h*h)-b)/dt
            self.path.append((t, x, y, speed*dx, speed*dy))
            self.hits.append((t, a))
            self.strength.append(min(1., .24+radial/3150))


class Duplicating(Orbit):
    """Schedule one new disk per musical contact in a shared slow-motion clock."""
    @staticmethod
    def clock(t):
        return 2.7*np.log1p(t/1.85)

    def __init__(self, bpm, seed=3):
        hits = grid(bpm, True)
        # Contact k launches two arcs, landing at contacts 2k and 2k+1.
        # Extend the schedule beyond the cut so all disks keep moving.
        n = len(hits)
        schedule = [0.] + hits + [hits[-1]+(i+1)*60/bpm for i in range(1,n+2)]
        self.at = self.clock(np.array(schedule))
        self.paths = [[fall(self.at[1])]]
        self.hits, self.strength = [], []
        who = {1: 0}
        self.rng = np.random.default_rng(seed)
        self.clearances = []
        for k, t in enumerate(hits, 1):
            parent = who[k]
            now = self.at[k]
            x, y, vx, vy = self.state_at(parent, now)
            a = atan2(y,x)
            assert abs(hypot(x,y)-LIMIT)<1e-4
            self.hits.append((t, a))
            self.strength.append(min(.93, .30+.017*k))
            # Each active path has a fixed landing time. Compare candidates
            # only over the interval before the other disk bounces again.
            active = [(self.state_at(who[j],now), min(self.at[j],self.clock(DURATION))-now)
                      for j in range(k+1,2*k)]
            nx, ny = cos(a), sin(a)
            vn = vx*nx+vy*ny
            rx, ry = vx-2*vn*nx, vy-2*vn*ny
            dt = self.at[2*k]-now
            u,v = self.launch(x,y,dt,atan2(ry,rx),active)
            self.paths[parent].append((now,x,y,u,v))
            who[2*k] = parent
            active.append(((x,y,u,v),min(dt,self.clock(DURATION)-now)))
            side = -1 if x*v-y*u>0 else 1
            # Spawn tangent to the parent on the open side of its rebound.
            for shift in (1,-1,2,-2,3,-3,4,-4,5,-5):
                theta = a+side*shift*(2*BALL+2)/LIMIT
                px, py = (LIMIT-1)*cos(theta), (LIMIT-1)*sin(theta)
                if all(hypot(px-s[0],py-s[1])>2*BALL+1 for s,_ in active):
                    break
            direction = theta + np.pi - np.sign(shift)*side*.53
            u,v = self.launch(px,py,self.at[2*k+1]-now,direction,active)
            who[2*k+1] = len(self.paths)
            self.paths.append([(now, px, py, u, v)])

    def launch(self, x, y, dt, direction, active):
        # Ballistic candidates ending on the ring. Reject arcs that cross
        # the rim early, or get close to another ball before its next hit.
        a = np.linspace(-np.pi,np.pi,720,endpoint=False)
        u = (LIMIT*np.cos(a)-x)/dt
        v = (LIMIT*np.sin(a)-y)/dt-.5*GRAVITY*dt
        speed = np.hypot(u,v)
        score = (u*cos(direction)+v*sin(direction))/speed + self.rng.uniform(0,.024,len(a))
        score += .00045*speed
        worst = np.full(len(a), 1e6)
        for (px,py,vx,vy), span in active:
            dx,dy,du,dv = x-px,y-py,u-vx,v-vy
            # Equal gravity cancels in relative motion, so closest approach is exact.
            s = np.clip(-(du*dx+dv*dy)/(du*du+dv*dv+1e-9),0,min(span,dt))
            worst = np.minimum(worst,(dx+du*s)**2+(dy+dv*s)**2)
        for z in np.linspace(0,dt,11)[1:-1]:
            score[(x+z*u)**2+(y+z*v+.5*GRAVITY*z*z)**2 >= LIMIT**2] -= 1000
        score[(x*u+y*v >= -1) | ((x+dt*u)*u+(y+dt*v+.5*GRAVITY*dt*dt)*(v+GRAVITY*dt)<=1)] -= 10000
        sep = np.sqrt(worst)
        score -= 3*np.maximum(0., 2*BALL+1-sep)
        j = np.argmax(score)
        self.clearances.append(sep[j])
        return u[j], v[j]

    def state_at(self, i, now):
        path = self.paths[i]
        j = bisect_right(path,(now,float('inf')))-1
        t0,x,y,u,v = path[j]
        dt = now-t0
        return x+u*dt,y+v*dt+.5*GRAVITY*dt*dt,u,v+GRAVITY*dt


class ChoirPainter(ImpactPainter):
    def frame(self, t):
        data = self.boundary(t)
        now = self.orbit.clock(t)
        for i,path in enumerate(self.orbit.paths):
            if now+1e-9 < path[0][0]:
                break
            x,y,vx,vy = self.orbit.state_at(i,now)
            phase = t+i*2.907
            for dist,radius,opacity in COMET:
                age = dist/max(180.,hypot(vx,vy))
                if now-age >= path[0][0]:
                    px,py,_,_ = self.orbit.state_at(i,now-age)
                    self.disk(data, px+CENTER[0], py+CENTER[1], radius, opacity, rainbow(phase-age))
            self.disk(data,x+CENTER[0],y+CENTER[1],BALL,1.,rainbow(phase))
        return Image.fromarray(data)


def render(multiply):
    cfg = yaml.safe_load(Path("mathsings.yml").read_text(encoding="utf-8"))["shorts"]["JingleBells"]
    orbit = Duplicating(cfg["bpm"]) if multiply else Fast(cfg["bpm"])
    audio, bands = mix_track(cfg, orbit, music(cfg))
    painter = ChoirPainter(orbit, bands) if multiply else ImpactPainter(orbit, bands)
    name = "JingleBells_Duplicating" if multiply else "JingleBells_Speeding"
    target = Path("renders") / (name+".mp4")
    target.parent.mkdir(exist_ok=True)
    print(name, len(orbit.hits), "contacts", flush=True)
    encode(target, painter, audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiply", action="store_true")
    render(parser.parse_args().multiply)


