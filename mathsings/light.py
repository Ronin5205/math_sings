"""Additive drawing in 1080 x 1920 coordinates, with soft highlights and bloom."""
from math import ceil, sqrt

import numpy as np
from numba import njit
from PIL import Image, ImageFilter


@njit(cache=True)
def dot(buf, x, y, r, rgb, gain=1.0):
    scale = buf.shape[1] / 1080
    x, y, r = x * scale, y * scale, r * scale
    if r < .65:
        gain *= (r/.65)**2
        r = .65
    for j in range(max(0, int(y-r-1)), min(buf.shape[0], int(y+r+2))):
        for i in range(max(0, int(x-r-1)), min(buf.shape[1], int(x+r+2))):
            d = sqrt((i+.5-x)**2 + (j+.5-y)**2)
            a = gain * min(1., max(0., r+.5-d))
            for k in range(3):
                buf[j, i, k] += a * rgb[k]


@njit(cache=True)
def stroke(buf, x, y, x2, y2, width, rgb, gain):
    """Integrate small discs along the line so diagonal hairs stay smooth."""
    length = sqrt((x2-x)**2 + (y2-y)**2)
    n = max(1, ceil(length * buf.shape[1] / 1080))
    r = max(width/2, .7 * 1080/buf.shape[1])
    power = gain * length/n * width / (3.14159*r*r)
    for i in range(n):
        u = (i+.5)/n
        dot(buf, x+(x2-x)*u, y+(y2-y)*u, r, rgb, power)


@njit(cache=True)
def curve(buf, xs, ys, width, rgb, gains):
    for i in range(1, len(xs)):
        stroke(buf, xs[i-1], ys[i-1], xs[i], ys[i], width, rgb, gains[i])


@njit(cache=True)
def _pool(buf, step):
    h, w, _ = buf.shape
    small = np.zeros((h//step, w//step, 3), np.uint8)
    for y in range(h//step):
        for x in range(w//step):
            for k in range(3):
                energy = 0.
                for j in range(y*step, (y+1)*step):
                    for i in range(x*step, (x+1)*step):
                        energy += buf[j, i, k]
                small[y, x, k] = min(255, 145*energy/(step*step))
    return small


@njit(cache=True)
def _expose(buf, halo):
    im = np.empty(buf.shape, np.uint8)
    for j in range(buf.shape[0]):
        for i in range(buf.shape[1]):
            for k in range(3):
                v = buf[j, i, k] + halo[j, i, k]/145.
                im[j, i, k] = 255 * (1 - 1/(1+v+.45*v*v))
    return im


def develop(buf):
    step = 4 if buf.shape[1] >= 1080 else 2
    img = Image.fromarray(_pool(buf, step))
    near = img.filter(ImageFilter.GaussianBlur(2.2))
    wide = img.filter(ImageFilter.GaussianBlur(10))
    halo = Image.blend(near, wide, .48).point([min(255, i*2) for i in range(256)] * 3)
    halo = halo.resize((buf.shape[1], buf.shape[0]), Image.Resampling.BILINEAR)
    return Image.fromarray(_expose(buf, np.asarray(halo)))
