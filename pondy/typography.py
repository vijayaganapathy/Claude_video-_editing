"""Animated titles and captions drawn with Pillow."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
STYLES = ('rise', 'pop', 'kinetic', 'lower_third')
ACCENT = (255, 196, 84)


def find_font(choice):
    """`choice` is a file path or file name; falls back to the bundled fonts, then Windows fonts."""
    places = [ROOT / 'fonts', Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts',
              Path(os.environ.get('LOCALAPPDATA', '.')) / 'Microsoft/Windows/Fonts']
    for name in (choice, 'Anton-Regular.ttf', 'Poppins-Bold.ttf', 'arialbd.ttf'):
        if not name:
            continue
        if Path(name).is_file():
            return str(name)
        for folder in places:
            if (folder / name).is_file():
                return str(folder / name)
    raise RuntimeError('No usable font found. Put a .ttf file in the fonts folder.')


def out_back(x):
    x = min(1.0, max(0.0, x))
    return 1 + 2.70158 * (x - 1) ** 3 + 1.70158 * (x - 1) ** 2


def out_cubic(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def sprite(text, font, color):
    pad = max(8, font.size // 5)
    box = font.getbbox(text)
    asc, desc = font.getmetrics()
    img = Image.new('RGBA', (max(1, box[2]) + pad * 2, asc + desc + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((pad + 2, pad + max(2, font.size // 24)), text, font=font, fill=(0, 0, 0, 120))
    d.text((pad, pad), text, font=font, fill=color + (255,))
    return img, pad


class TextClip:
    def __init__(self, text, start, end, style, width, height, font_path, small_font_path):
        self.start, self.end, self.style = start, end, style
        self.items = []  # (sprite, x, y, delay, mode)
        self.bar = None
        words = text.upper().split() if style != 'lower_third' else text.split()
        if not words:
            return
        base = {'kinetic': 0.17, 'rise': 0.15, 'pop': 0.13, 'lower_third': 0.068}[style]
        path = small_font_path if style == 'lower_third' else font_path
        size = int(width * base)
        font = ImageFont.truetype(path, size)
        longest = max(font.getlength(w) for w in words)
        if longest > width * 0.82:
            size = int(size * width * 0.82 / longest)
            font = ImageFont.truetype(path, size)
        if style == 'kinetic':
            step = (end - start) / len(words)
            for i, w in enumerate(words):
                img, _ = sprite(w, font, ACCENT if i % 2 else (255, 255, 255))
                self.items.append((img, (width - img.width) // 2, int(height * 0.46 - img.height / 2),
                                   i * step, ('slam', step)))
            return
        space = font.getlength(' ')
        lines, line = [], []
        for w in words:
            if line and font.getlength(' '.join(line + [w])) > width * 0.82:
                lines.append(line)
                line = []
            line.append(w)
        lines.append(line)
        lh = int(size * 1.25)
        top = {'rise': 0.40, 'pop': 0.62, 'lower_third': 0.70}[style] * height - lh * len(lines) / 2
        n = 0
        for li, line in enumerate(lines):
            x = (width - font.getlength(' '.join(line))) / 2
            if style == 'lower_third':
                x = width * 0.09
            for wi, w in enumerate(line):
                # Character animation only for Latin text; complex scripts stay whole words.
                units = list(w) if style == 'rise' and w.isascii() else [w]
                cx = x
                for u in units:
                    color = ACCENT if style == 'pop' and n % 3 == 1 else (255, 255, 255)
                    img, pad = sprite(u, font, color)
                    delay = n * {'rise': 0.035, 'pop': 0.16, 'lower_third': 0.07}[style]
                    self.items.append((img, int(cx - pad), int(top + li * lh - pad), delay, (style, 0)))
                    cx += font.getlength(u)
                    n += 1
                x += font.getlength(w) + space
        if style == 'lower_third':
            self.bar = (int(width * 0.06), int(top), max(4, width // 120), lh * len(lines))

    def draw(self, frame, t):
        """Composite onto a BGR frame in place."""
        if not self.start <= t < self.end:
            return
        local = t - self.start
        leave = out_cubic((t - (self.end - 0.25)) / 0.25)
        fh, fw = frame.shape[:2]
        if self.bar:
            x, y, w, h = self.bar
            h = int(h * out_cubic(local / 0.3) * (1 - leave))
            frame[y:y + h, x:x + w] = ACCENT[::-1]
        for img, x, y, delay, (mode, extra) in self.items:
            age = local - delay
            if age < 0:
                continue
            scale, alpha, dx, dy = 1.0, out_cubic(age / 0.2), 0.0, 0.0
            if mode == 'slam':
                if age >= extra:
                    continue
                scale = 1 + 0.6 * (1 - out_cubic(age / 0.16)) + 0.05 * age / extra
            elif mode == 'rise':
                dy = img.height * 0.55 * (1 - out_back(age / 0.45))
            elif mode == 'pop':
                scale = 0.4 + 0.6 * out_back(age / 0.3)
            else:
                dx = -fw * 0.12 * (1 - out_cubic(age / 0.4))
            alpha *= 1 - leave
            dy -= leave * img.height * 0.25
            if scale != 1.0:
                nw, nh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
                x -= (nw - img.width) // 2
                y -= (nh - img.height) // 2
                img = img.resize((nw, nh), Image.BILINEAR)
            blend(frame, img, int(x + dx), int(y + dy), alpha)


def blend(frame, img, x, y, alpha):
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + img.width), min(fh, y + img.height)
    if x1 <= x0 or y1 <= y0 or alpha <= 0.01:
        return
    rgba = np.asarray(img)[y0 - y:y1 - y, x0 - x:x1 - x]
    a = rgba[..., 3:4].astype(np.float32) / 255 * alpha
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + rgba[..., 2::-1] * a).astype(np.uint8)


def schedule_text(lines, music, duration):
    """Place user text on downbeats: title first, last line near the end, others between."""
    lines = [l.strip() for l in lines if l.strip()]
    if not lines:
        return []
    downbeats = [e['time'] for e in music['events'] if e.get('downbeat')] or [0.0]
    hold = min(2.6, max(1.2, duration / len(lines) - 0.4))
    out, free = [], 0.0
    for i, line in enumerate(lines):
        ideal = 0.3 if i == 0 else duration - hold - 0.2 if i == len(lines) - 1 \
            else duration * i / (len(lines) - 1)
        options = [d for d in downbeats if d >= free and d <= duration - 1.0]
        start = ideal if i == 0 else min(options, key=lambda d: abs(d - ideal), default=None)
        if start is None:
            break
        end = min(duration - 0.05, start + hold)
        if i == 0:
            style = 'rise'
        elif i == len(lines) - 1:
            style = 'pop'
        elif any(abs(start - d) < 0.3 for d in music['drops']):
            style = 'kinetic'
        else:
            style = 'lower_third' if i % 2 else 'pop'
        out.append({'text': line, 'start': round(start, 3), 'end': round(end, 3), 'style': style})
        free = end + 0.2
    return out
