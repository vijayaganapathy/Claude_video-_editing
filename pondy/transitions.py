"""Transition functions: f(a, b, p) -> frame, p in [0,1], cut point at p=0.5.
Add one: write a function, decorate it, and list its duration/SFX in registry.py."""
import cv2
import numpy as np

FUNCS = {}


def transition(name):
    def deco(fn):
        FUNCS[name] = fn
        return fn
    return deco


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def bell(p):
    return max(0.0, 1.0 - abs(p - 0.5) * 2)


def mix(a, b, m):
    return cv2.addWeighted(a, 1 - m, b, m, 0)


def zoom(img, z, angle=0, dx=0, dy=0):
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, z)
    mat[0, 2] += dx
    mat[1, 2] += dy
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def dir_blur(img, amount, vertical=False):
    k = int(amount)
    if k < 2:
        return img
    return cv2.blur(img, (1, k) if vertical else (k, 1))


def zoom_blur(img, amount):
    out = img.astype(np.float32)
    for i in range(1, 5):
        out += zoom(img, 1 + amount * i / 4)
    return (out / 5).astype(np.uint8)


@transition('dissolve')
def dissolve(a, b, p):
    return mix(a, b, ease(p))


def _zoom(a, b, p, sign):
    if p < 0.5:
        q = (p * 2) ** 3
        return zoom_blur(zoom(a, 1 + sign * 0.35 * q if sign > 0 else 1 - 0.18 * q), 0.12 * q)
    q = (2 - p * 2) ** 3
    return zoom_blur(zoom(b, 1 - 0.18 * q if sign > 0 else 1 + 0.35 * q), 0.12 * q)


transition('zoom_in')(lambda a, b, p: _zoom(a, b, p, 1))
transition('zoom_out')(lambda a, b, p: _zoom(a, b, p, -1))


def _slide(a, b, p, direction, vertical=False, blur=0.0):
    h, w = a.shape[:2]
    size = h if vertical else w
    off = int(round(ease(ease(p)) * size))
    axis = 0 if vertical else 1
    strip = np.concatenate([a, b] if direction < 0 else [b, a], axis=axis)
    start = off if direction < 0 else size - off
    out = strip[start:start + h] if vertical else strip[:, start:start + w]
    return dir_blur(out, size * blur * bell(p), vertical)


transition('whip_left')(lambda a, b, p: _slide(a, b, p, -1, blur=0.22))
transition('whip_right')(lambda a, b, p: _slide(a, b, p, 1, blur=0.22))
transition('swipe_up')(lambda a, b, p: _slide(a, b, p, -1, vertical=True, blur=0.10))


@transition('push')
def push(a, b, p):
    """Cinematic push: incoming slides over while outgoing drifts and darkens."""
    w = a.shape[1]
    e = ease(p)
    back = (zoom(a, 1 - 0.05 * e, dx=-0.3 * w * e) * (1 - 0.5 * e)).astype(np.uint8)
    x = int(round(w * (1 - e)))
    back[:, x:] = b[:, :w - x]
    return back


@transition('blur')
def blur(a, b, p):
    src = mix(a, b, ease((p - 0.3) / 0.4))
    sigma = a.shape[1] * 0.035 * bell(p)
    return cv2.GaussianBlur(src, (0, 0), sigma) if sigma > 0.5 else src


@transition('flash')
def flash(a, b, p):
    src = a if p < 0.5 else b
    return cv2.addWeighted(src, 1, np.full_like(src, 255), 0.85 * bell(p) ** 2, 0)


@transition('rgb_glitch')
def rgb_glitch(a, b, p):
    src = (a if p < 0.5 else b).copy()
    h, w = src.shape[:2]
    amount = bell(p)
    rng = np.random.default_rng(int(p * 1000) + 3)
    for _ in range(7):
        y, hh = int(rng.integers(0, h - 2)), int(rng.integers(h // 60 + 1, h // 14 + 2))
        src[y:y + hh] = np.roll(src[y:y + hh], int(rng.integers(-w // 8, w // 8) * amount), axis=1)
    shift = int(w * 0.03 * amount)
    src[..., 2] = np.roll(src[..., 2], shift, axis=1)
    src[..., 0] = np.roll(src[..., 0], -shift, axis=1)
    return src


@transition('shake')
def shake(a, b, p):
    src = a if p < 0.5 else b
    w = src.shape[1]
    k = bell(p)
    return zoom(src, 1 + 0.08 * k, angle=2.5 * k * np.sin(p * 23),
                dx=w * 0.04 * k * np.sin(p * 41), dy=w * 0.03 * k * np.cos(p * 33))


def _masked(a, b, mask):
    m = mask[..., None]
    return (a * (1 - m) + b * m).astype(np.uint8)


@transition('mask_circle')
def mask_circle(a, b, p):
    h, w = a.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    feather = w * 0.08
    r = ease(p) * (np.hypot(w, h) / 2 + feather * 2) - feather
    return _masked(a, b, np.clip((r - dist) / feather + 0.5, 0, 1).astype(np.float32))


@transition('mask_diagonal')
def mask_diagonal(a, b, p):
    h, w = a.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    pos = (xx / w + yy / h) / 2
    edge = ease(p) * 1.2 - 0.1
    mask = np.clip((edge - pos) / 0.06 + 0.5, 0, 1).astype(np.float32)
    out = _masked(a, b, mask)
    glow = np.clip(1 - np.abs(edge - pos) / 0.02, 0, 1) * bell(p)
    return np.clip(out + glow[..., None] * 160, 0, 255).astype(np.uint8)
