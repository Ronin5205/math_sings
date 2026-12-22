"""Rain Harp variations. Run python -m mathsings.harps from the project root."""
from math import cos, exp, pi, sin, sqrt

import numpy as np
from numba import njit

from mathsings.light import curve, dot, stroke
from mathsings.motion import Rain, Registers, WHITE, main


@njit(cache=True)
def comet(b, x, y, color, radius, gain):
    """Taper from a hairline into a white-hot head along the actual flight."""
    for j in range(1, len(x)):
        u = j/(len(x)-1)
        stroke(b, x[j-1], y[j-1], x[j], y[j], 1+radius*.74*u, color, gain*1.6*u*u)
    dot(b, x[-1], y[-1], radius, color, 3.8*gain)
    dot(b, x[-1], y[-1], radius*.58, WHITE, 2.4*gain)


@njit(cache=True)
def glint(b, x, y, size, color, gain):
    for j in range(1, 10):
        f = j/10.
        for sign in (-1., 1.):
            dot(b, x+sign*size*f, y, 3.*(1-f)+1, color, gain*(1.-f)**2)
            dot(b, x, y+sign*size*f*1.7, 3.*(1-f)+1, color, gain*(1.-f)**2)
    dot(b, x, y, 3., WHITE, gain*1.8)


@njit(cache=True)
def water_ring(b, x, y, radius, color, gain, phase):
    # Clip expanding wavefronts at the elliptical lip of the pool.
    n = max(48, int(1.8*radius))
    for j in range(n+1):
        a = j*2*pi/n
        px, py = x+radius*cos(a), y+.23*radius*sin(a)
        edge = 1-((px-540)/472)**2-((py-y)/109)**2
        if edge > 0:
            shine = .5+.33*sin(7*a+phase)+.17*cos(19*a-2*phase)
            dot(b, px, py, 1.65, color, gain*(.15+shine)*min(1., edge*6))


class Pools(Registers):
    """Droplets fall into three pools. Their waves cross on the surface."""
    colors = np.array([[.03, .82, 1.], [.62, .18, 1.], [1., .42, .065]])

    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.water = self.rng.uniform(0, 1, (3, 400, 4))
        self.angle = np.linspace(0, 2*pi, 360)
        self.delay = np.linspace(.21, 0, 36)

    def paint(self, t):
        b = self.buf
        ages = t-self.notes[:, 0]
        for row, color in enumerate(self.colors):
            y = 1570-540*row
            xs = 540+472*np.cos(self.angle)
            ys = y+109*np.sin(self.angle)
            light = .4+.22*np.sin(self.angle)+.09*np.sin(7*self.angle+2*t)
            curve(b, xs, ys, 2.6, color, light)
            curve(b, xs, ys+9, 1.4, color, light*.4)
            # Small horizontal highlights suggest the surface even during rests.
            for u, v, a, p in self.water[row]:
                dx = 451*(u*2-1)
                py = y+(v*2-1)*101*sqrt(1-(dx/451)**2)
                strength = .2*(.5+.5*sin(8*t+p*80))**3
                stroke(b, 540+dx, py, 544+dx+15*a, py, 1.6, color, strength)

            for i in np.flatnonzero((self.row == row) & (ages >= -.58) & (ages < 1.45)):
                age, x, power = ages[i], self.x[i], self.notes[i, 3]
                if age <= 0:
                    u = np.maximum(0., 1+(age-self.delay)/.58)
                    heights = 419*(1-u*u)
                    gain = min(1., u[-1]*5)
                    comet(b, x+0*u, y-heights, color, 9+8*power, gain)
                    # A broken reflection converges on the contact point.
                    for k in range(24):
                        dy = heights[-1]*.20+3*k
                        if ((x-540)/472)**2+(dy/109)**2 < 1.:
                            dx = (6+.25*k)*sin(2.1*k+16*t)
                            stroke(b, x-10+dx, y+dy, x+10+dx, y+dy, 2., color,
                                   .92*gain*(1-k/24)**2)
                if age < 0:
                    continue
                for lag, amp in [(0., 1.), (.075, .6), (.16, .33)]:
                    s = age-lag
                    if s > 0:
                        water_ring(b, x, y, 16+440*s, color, amp*power*2.9*exp(-2.15*s), 7*s)
                flash = exp(-age*12)*power
                glint(b, x, y, 85., color, 8*flash)
                dot(b, x, y, 16., color, 4.*flash)
                # The centre jet jumps higher than the surrounding crown.
                for a, v, p, radius in self.particles[i]:
                    vx = (a-.5)*465*power
                    vy = (330+580*v)*(1-.55*abs(2*a-1))*power
                    height = age*(vy-age*1020)
                    if height < 0:
                        continue
                    px = x+vx*age
                    py = y-height+28*(p-.5)
                    if 70 < px < 1010:
                        dot(b, px, py, 1.4+radius*3.6, color, 2.*power)
                        if radius > .88:
                            dot(b, px, py, 2., WHITE, 1.5)
                h = power*286*(age/.14)*exp(1-age/.14)
                if h > 1:
                    for j in range(24):
                        f = j/24
                        dot(b, x, y-.71*h*f, 3.+13*(1-f)**4, color, .95*exp(-4*age))
                    dot(b, x, y-.71*h, 8.*power, color, 3*exp(-2*age))
                    dot(b, x, y-.71*h, 4.*power, WHITE, 2*exp(-2*age))


class Cascade(Registers):
    """Follow bouncing marbles down a scroll of tuned glass steps."""
    colors = np.array([[.035, 1., .79], [1., .11, .34], [1., .62, .08]])
    speed = 670.

    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.x = 212+328*self.row+(self.x-540)*.32
        self.y = 1050.-92*self.row
        self.flights = []
        # Simultaneous pitches get separate marbles. Rejoin the main path after rests.
        for row in range(3):
            previous = []
            for i in np.flatnonzero(self.row == row):
                for lane, j in enumerate(previous):
                    if notes[i, 0]-notes[j, 0] > .085:
                        previous[lane] = i
                        break
                else:
                    previous.append(i)
                    j = None
                if j is None or notes[i, 0]-notes[j, 0] > 1.24:
                    self.flights.append((i, i, notes[i, 0]-.52, notes[i, 0]))
                else:
                    self.flights.append((j, i, notes[j, 0], notes[i, 0]))

    def paint(self, t):
        b = self.buf
        ages = t-self.notes[:, 0]
        for i in np.flatnonzero(np.abs(ages) < 1.65):
            age = ages[i]
            x, y, power = self.x[i], self.y[i]-self.speed*age, self.notes[i, 3]
            color = self.colors[self.row[i]]
            # Spring travel after the marble hits the step.
            if age > 0:
                y += 26*power*sin(34*age)*exp(-10*age)
            light = exp(-3.3*abs(age))
            gain = (.40+light*1.75)*max(0., min(1., (y-90)/470, (1810-y)/320))
            gain *= exp(-max(0., age-.065)*11)
            half = 28+11*power
            for dy, width, amp in [(0., 6., 1.), (6., 9., .16), (12., 2., .55)]:
                stroke(b, x-half, y+dy, x+half, y+dy, width, color, amp*gain)
            for sign in (-1., 1.):
                stroke(b, x+sign*half, y, x+sign*half, y+12, 2., color, gain)
                dot(b, x+sign*half, y, 3., WHITE, .6*gain)
            if 0 <= age < .78:
                glint(b, x, y, 52., color, 6.*power*exp(-14*age))
                for a, v, p, radius in self.particles[i, :29]:
                    f = 1-age/(.22+p*.54)
                    if f > 0:
                        px = x+age*565*(a-.5)
                        py = y+age*(1470*age-220-565*v)
                        dot(b, px, py, 1+radius*3, color, 2.7*power*f)
        for j, i, start, end in self.flights:
            if not start <= t < end:
                continue
            dt = end-start
            lag = np.linspace(min(.22, t-start), 0., 42)
            u = np.clip((t-start-lag)/dt, 0., 1.)
            x = self.x[j]+(self.x[i]-self.x[j])*u
            color = self.colors[self.row[i]]
            radius = 16+5*self.notes[i, 3]
            if i == j:
                rise = 440*(1-u*u)
            else:
                # Solve a parabola between two scheduled contacts. Increase
                # effective gravity on fast runs so even short hops read clearly.
                rise = min(346., 550*dt)*4*u*(1-u)
            y = self.y[i]-radius-rise-self.speed*lag
            comet(b, x, y, color, radius, min(1., u[-1]*6) if i == j else 1.)


class Halo(Rain):
    """Bend the two outer strings into semicircles, with bass impacts from below."""
    colors = np.array([[.04, .63, 1.], [1., .12, .58], [1., .46, .046]])

    def __init__(self, notes, size, seed):
        super().__init__(notes, size, seed)
        self.stars = self.rng.random((320, 3))
        self.delay = np.linspace(.19, 0., 40)

    @staticmethod
    def project(row, x, displacement):
        if row == 1:
            return x, 960+displacement
        theta = pi*(x-540)/944
        radius = 472-.72*displacement
        return 540+radius*np.sin(theta), 960+(1-row)*radius*np.cos(theta)

    def paint(self, t):
        b = self.buf
        ages = t-self.notes[:, 0]
        for u, v, s in self.stars:
            r, a = 438*sqrt(u), 2*pi*v+.075*t
            x, y = 540+r*cos(a), 960+r*sin(a)
            dot(b, x, y, 1.+1.7*s, self.colors[2 if y < 960 else 0],
                .42*(.55+.45*sin(5*t+31*s)))
        for row, color in enumerate(self.colors):
            wave = self.displacement(t, row) @ self.shape
            light = np.full_like(self.xs, .44)
            for i in np.flatnonzero((self.row == row) & (ages >= 0) & (ages < 1.3)):
                light += 4*exp(-5*ages[i])*np.exp(-((self.xs-self.x[i])/88)**2)
            for f, gain in ((.0, .21), (.55, .48), (1., 1.55)):
                xs, ys = self.project(row, self.xs, wave*f)
                curve(b, xs, ys, 3., color, light*gain)
            if row != 1:
                # Tiny points on the undisturbed rim mark the pitch positions.
                for key in np.unique(self.x[self.row == row]):
                    x, y = self.project(row, key, 0.)
                    dot(b, x, y, 6., color, 2.)
                    dot(b, x, y, 2.8, WHITE, 1.3)
        for x in (68., 1012.):
            glint(b, x, 960., 48., WHITE, 1.6)
            dot(b, x, 960., 8., WHITE, 3.)
        for i in np.flatnonzero((ages >= -.63) & (ages < .95)):
            age, row, strength = ages[i], self.row[i], self.notes[i, 3]
            color = self.colors[row]
            x, y = self.project(row, self.x[i], self.contact[i])
            sign = -1 if row == 0 else 1
            if age <= 0:
                u = np.maximum(0., 1.+(age-self.delay)/.63)
                if row == 1:
                    distance = sqrt(max(0., 410**2-(x-540)**2))
                else:
                    distance = min(y, 1920-y)-75
                # Aim along curved paths from the poles to the sounding pitch.
                xs = x+(540-x)*(.13 if row == 1 else .82)*(1-u)**2
                ys = y-sign*distance*(1-u*u)
                comet(b, xs, ys, color, 10.+8*strength, min(1., u[-1]*5))
            if age >= 0:
                flash = exp(-age*15)*strength
                glint(b, x, y, 78., color, 10*flash)
                dot(b, x, y, 16., color, 4*flash)
                for u, v, s, size in self.particles[i]:
                    left = 1-age/(.28+.65*s)
                    if left <= 0:
                        continue
                    dx = (u-.5)*650*strength*age
                    dy = (100+790*v)*strength*age-810*age**2
                    px, py = x+dx, y-sign*dy
                    if 25 < px < 1055:
                        dot(b, px, py, 1.6+size*3., color, 3.*left)
                        if size > .94:
                            glint(b, px, py, 17., color, 1.6*left)


HARPS = {cls.__name__.lower(): cls for cls in (Pools, Cascade, Halo)}


if __name__ == "__main__":
    main(HARPS, "Harps", __doc__)
