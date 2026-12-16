"""The look: chalk lines with bloom, solid pen balls, and sparkles flying off them."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from manimlib import VMobject, Group, DotCloud, GlowDots
from manimlib.utils.color import color_to_rgb

STROKE_UNIT = 0.01  # scene units per stroke-width unit (ManimGL's stroke shader)


class Gradient:
    """Colors spread evenly over 0..1; `at(u)` gives an (n, 3) array of RGB."""

    def __init__(self, colors: Sequence[str]):
        self.rgb = np.array([color_to_rgb(c) for c in colors])
        self.stops = np.linspace(0, 1, len(colors))

    def at(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 0, 1)
        return np.column_stack([np.interp(u, self.stops, self.rgb[:, k]) for k in range(3)])


class ChalkLine(Group):
    """Polylines drawn as chalk: a solid round-ended core, a thin halo stroke, and a
    wide bloom of overlapping glow dots (dots can't fold on tight bends the way a
    wide stroke does). Color runs along `gradient` by age (0 = just drawn), and the
    old end fades out."""

    def __init__(self, gradient: Gradient, width: float = 6.0, bloom: float = 1.0):
        self.gradient = gradient
        self.bloom_alpha = 0.055 * bloom
        self.bloom_spacing = 0.035
        self.glow = GlowDots(np.zeros((1, 3)), radius=0.22, glow_factor=2.0)
        self.strokes = []
        for w, a in ((2.6 * width, 0.13 * bloom), (width, 1.0)):
            layer = VMobject().set_stroke(width=w, opacity=a).set_fill(opacity=0)
            layer.set_joint_roundness(1.0)
            layer.base_alpha = a
            self.strokes.append(layer)
        # Round chalk ends: a dot of the core's width at both ends of every piece.
        self.caps = DotCloud(np.zeros((1, 3)), radius=0.5 * width * STROKE_UNIT)
        parts = ([self.glow] if bloom > 0 else []) + self.strokes + [self.caps]
        super().__init__(*parts)

    def show(self, pieces: list[np.ndarray], age_of_x, alpha_of_x):
        """age_of_x / alpha_of_x: x -> 0..1 age along the gradient / opacity."""
        if not pieces:
            for mob in (self.glow, *self.strokes, self.caps):
                mob.set_points(np.zeros((1, 3)))
                mob.set_opacity(0)
            return
        pts = _subpaths_to_points(pieces)
        rgb = self.gradient.at(age_of_x(pts[:, 0]))
        alpha = alpha_of_x(pts[:, 0])
        for layer in self.strokes:
            layer.set_points(pts)
            layer.set_rgba_array(np.column_stack([rgb, layer.base_alpha * alpha]), "stroke_rgba")
        ends = np.array([p for piece in pieces for p in (piece[0], piece[-1])])
        _set_dots(self.caps, ends, self.gradient.at(age_of_x(ends[:, 0])), alpha_of_x(ends[:, 0]))
        beads = np.vstack([_resample(p, self.bloom_spacing) for p in pieces])
        _set_dots(self.glow, beads, self.gradient.at(age_of_x(beads[:, 0])),
                  self.bloom_alpha * alpha_of_x(beads[:, 0]))


class Pen(DotCloud):
    """The pen tip: a plain solid ball, no glow. It swells a little with loudness,
    pops on each strike and fades out when its voice is silent."""

    def __init__(self, color: str = "#FFD43B", size: float = 1.0, radius: float = 0.065):
        self.rgb = np.array(color_to_rgb(color))
        self.base_radius = radius * size
        self.energy = 0.0
        super().__init__(np.zeros((1, 3)), radius=self.base_radius, glow_factor=0.0)

    def place(self, point: np.ndarray, energy: float, dt: float):
        """`energy` 0..1: how strongly it is drawing. Eased: quick to light up,
        slower to fade, so fast repeated notes don't flicker."""
        tau = 0.04 if energy > self.energy else 0.18
        k = 1 - np.exp(-dt / tau) if dt > 0 else 1.0
        self.energy += (energy - self.energy) * k
        e = self.energy
        self.set_points(np.array([point]))
        self.set_radius(self.base_radius * (0.7 + 0.3 * e))
        self.set_rgba_array(np.array([[*self.rgb, min(e, 1.0)]]))

    def flash(self):
        """A note was struck: a short pop that settles back over ~0.2 s."""
        self.energy = max(self.energy, 1.35)


class Sparkles(DotCloud):
    """Glitter thrown off the pens: small crisp points (no glow by default) in a
    tight fan, twinkling in brightness, fading quickly. Each spark takes a color
    from the gradient it was emitted with. Deterministic (seeded).

    size: scales the points (1 = 3-7 px at 1080 wide); glow: 0 = sharp points,
    raise it (e.g. 1.5) for soft glowing ones."""

    FIELDS = ("pos", "vel", "age", "life", "size", "phase", "rgb")

    def __init__(self, seed: int = 7, size: float = 1.0, glow: float = 0.0,
                 max_count: int = 1200):
        super().__init__(np.zeros((1, 3)), radius=0.02, glow_factor=glow, anti_alias_width=1.5)
        self.rng = np.random.default_rng(seed)
        self.size_scale = size
        self.max_count = max_count
        self.pos, self.vel, self.rgb = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 3))
        self.age, self.life, self.size, self.phase = (np.zeros(0) for _ in range(4))
        self.carry = {}  # per emitter: fractional particles owed to the next frame

    def emit(self, n: int, at: np.ndarray, drift: float, gradient: Gradient, power: float = 1.0):
        if n <= 0:
            return
        rng = self.rng
        ang = np.pi + rng.normal(0, 0.7, n)          # flung back (left), in a tight fan
        speed = rng.uniform(0.6, 1.8, n) * power
        vel = np.column_stack([np.cos(ang), np.sin(ang)]) * speed[:, None]
        vel[:, 0] += drift
        new = dict(
            pos=np.tile(at[:2], (n, 1)) + rng.normal(0, 0.01, (n, 2)), vel=vel,
            age=np.zeros(n), life=rng.uniform(0.25, 0.8, n),
            size=rng.uniform(0.012, 0.028, n) * self.size_scale,
            phase=rng.uniform(0, 2 * np.pi, n), rgb=gradient.at(rng.uniform(0, 1, n)),
        )
        for name in self.FIELDS:
            setattr(self, name, np.concatenate([getattr(self, name), new[name]])[-self.max_count:])

    def stream(self, key, dt: float, at: np.ndarray, rate: float, drift: float, gradient: Gradient):
        """Emit `rate` particles per second at `at` (call once per frame per emitter)."""
        owed = self.carry.get(key, 0.0) + rate * dt
        n = int(owed)
        self.carry[key] = owed - n
        self.emit(n, at, drift, gradient)

    def step(self, dt: float, shift_y: float = 0.0):
        """Advance all sparks by dt. `shift_y` moves them with the paper when the
        view follows the pen."""
        if len(self.age):
            self.pos[:, 1] += shift_y
        if dt > 0 and len(self.age):
            self.vel *= np.exp(-2.2 * dt)          # air drag
            self.vel[:, 1] -= 0.4 * dt             # a little gravity
            self.pos += self.vel * dt
            self.age += dt
            alive = self.age < self.life
            for name in self.FIELDS:
                setattr(self, name, getattr(self, name)[alive])
        self.redraw()

    def redraw(self):
        if not len(self.age):
            self.set_points(np.zeros((1, 3)))
            self.set_opacity(0)
            return
        u = self.age / self.life
        twinkle = 0.65 + 0.35 * np.sin(self.phase + 30 * self.age)   # brightness only
        self.set_points(np.column_stack([self.pos, np.zeros(len(self.pos))]))
        self.set_radii(self.size * (1 - 0.35 * u))
        self.set_rgba_array(np.column_stack([self.rgb, (1 - u) ** 2 * twinkle]))


def _set_dots(cloud: DotCloud, points: np.ndarray, rgb: np.ndarray, alphas: np.ndarray):
    """Move a dot cloud to `points` keeping its radius, with per-dot color and opacity."""
    radius = cloud.radius
    cloud.set_points(points)
    cloud.set_radius(radius)
    cloud.set_rgba_array(np.column_stack([rgb, alphas]))


def _resample(path: np.ndarray, spacing: float) -> np.ndarray:
    """Points every `spacing` units of arc length along a polyline."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    at = np.arange(0, s[-1] + 1e-9, spacing)
    return np.column_stack([np.interp(at, s, path[:, k]) for k in range(3)])


def _subpaths_to_points(pieces: list[np.ndarray]) -> np.ndarray:
    """Quadratic-bezier points for several polylines; a handle sitting on the previous
    end anchor starts a new subpath (VMobject.start_new_path's convention)."""
    out = []
    for i, anchors in enumerate(pieces):
        pts = np.empty((2 * len(anchors) - 1, 3))
        pts[0::2] = anchors
        pts[1::2] = 0.5 * (anchors[:-1] + anchors[1:])
        if i > 0:
            out.append(out[-1][-1:])
        out.append(pts)
    return np.vstack(out)


__all__ = ["Gradient", "ChalkLine", "Pen", "Sparkles"]
