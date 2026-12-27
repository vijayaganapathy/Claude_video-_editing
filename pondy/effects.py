"""Frame effects and colour grade."""
import cv2
import numpy as np

# name: (contrast, saturation, shadow BGR tint, highlight BGR tint)
GRADES = {
    'teal_orange': (1.08, 1.08, (10, 3, -6), (-9, 1, 9)),
    'warm_film': (1.04, 1.02, (-2, 0, 6), (-12, 2, 10)),
    'clean': (1.05, 1.10, (0, 0, 0), (0, 0, 0)),
    'none': (1.0, 1.0, (0, 0, 0), (0, 0, 0)),
}


class Look:
    def __init__(self, width, height, grade='teal_orange', grain=0.035, vignette=0.22):
        contrast, self.sat, shadows, highs = GRADES.get(grade, GRADES['teal_orange'])
        x = np.arange(256) / 255.0
        s = x + (contrast - 1) * 2.2 * (x - 0.5) * x * (1 - x) * 4
        self.lut = np.stack([np.clip(s * 255 + shadows[c] * (1 - x) ** 2 + highs[c] * x ** 2, 0, 255)
                             for c in range(3)], axis=1).astype(np.uint8).reshape(256, 1, 3)
        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        d = np.sqrt(((xx / width - 0.5) * 1.4) ** 2 + ((yy / height - 0.5) * 1.4) ** 2)
        v = 1 - vignette * np.clip((d - 0.35) / 0.65, 0, 1) ** 1.5
        self.vig = cv2.merge([(v * 255).astype(np.uint8)] * 3)
        rng = np.random.default_rng(5)
        self.grain = []
        for _ in range(6):
            n = rng.normal(128, 255 * grain, (height // 2, width // 2)).clip(0, 255).astype(np.uint8)
            self.grain.append(cv2.cvtColor(cv2.resize(n, (width, height)), cv2.COLOR_GRAY2BGR))

    def grade(self, img):
        out = cv2.LUT(img, self.lut)
        if self.sat != 1.0:
            grey = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, self.sat, grey, 1 - self.sat, 0)
        return out

    def finish(self, img, frame_no):
        out = cv2.multiply(img, self.vig, scale=1 / 255)
        return cv2.addWeighted(out, 1.0, self.grain[frame_no % 6], 1.0, -128)


def glow(img, amount):
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 6, h // 6))
    small = cv2.GaussianBlur(cv2.subtract(small, (150, 150, 150, 0)), (0, 0), w / 200)
    big = cv2.resize(small, (w, h))
    return cv2.add(img, cv2.convertScaleAbs(big, alpha=amount * 2.2))


def chroma(img, amount):
    h, w = img.shape[:2]
    out = img.copy()
    for ch, z in ((2, 1 + 0.018 * amount), (0, 1 - 0.012 * amount)):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
        out[..., ch] = cv2.warpAffine(img[..., ch], m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return out


def light_leak(img, p):
    """Warm soft light sweeping across the frame, p 0..1."""
    h, w = img.shape[:2]
    sw, sh = 90, 160
    yy, xx = np.mgrid[:sh, :sw].astype(np.float32)
    cx = -20 + p * 130
    g = np.exp(-(((xx - cx) / 28) ** 2 + ((yy - 35 - 30 * p) / 65) ** 2)) * np.sin(np.pi * p) * 0.75
    leak = np.dstack([g * 60, g * 140, g * 255]).astype(np.uint8)
    leak = cv2.resize(leak, (w, h))
    return 255 - cv2.multiply(255 - img, 255 - leak, scale=1 / 255)
