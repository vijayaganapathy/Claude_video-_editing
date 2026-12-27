"""Render edit_plan.json straight to an Instagram-ready MP4 (no After Effects needed)."""
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import effects, sound, typography
from .registry import TRANSITIONS
from .transitions import FUNCS, ease, zoom

OVERSCAN = 1.12


class Reader:
    """Sequential frame reader for one shot, already cropped to the reel aspect."""

    def __init__(self, path, first, seconds, width, height, fps, focus):
        self.fps, self.first = fps, max(0.0, first)
        self.w, self.h = int(width * OVERSCAN) // 2 * 2, int(height * OVERSCAN) // 2 * 2
        vf = (f'fps={fps},scale={self.w}:{self.h}:force_original_aspect_ratio=increase,'
              f'crop={self.w}:{self.h}:x=max(0\\,min(iw-ow\\,iw*{focus}-ow/2)),setsar=1')
        self.proc = subprocess.Popen(
            ['ffmpeg', '-v', 'error', '-ss', f'{self.first:.3f}', '-i', path, '-t', f'{seconds:.3f}',
             '-an', '-vf', vf, '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)
        self.index, self.prev, self.cur = -1, None, None

    def _next(self):
        size = self.w * self.h * 3
        data = self.proc.stdout.read(size)
        if len(data) < size:
            return False
        self.prev, self.cur = self.cur, np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)
        self.index += 1
        return True

    def get(self, source_time, blend):
        pos = max(0.0, (source_time - self.first) * self.fps)
        while self.index < math.ceil(pos - 1e-3):
            if not self._next():
                break
        if self.cur is None:
            raise RuntimeError(f'FFmpeg could not decode {self.proc.args[7]}')
        frac = pos - (self.index - 1)
        if blend and self.prev is not None and 0 < frac < 1:   # smooth slow motion
            return cv2.addWeighted(self.prev, 1 - frac, self.cur, frac, 0)
        return self.cur

    def close(self):
        self.proc.stdout.close()
        self.proc.kill()
        self.proc.wait()


def source_time(clip, local):
    d, speed = clip['duration'], clip.get('speed', 1.0)
    if not clip.get('speed_ramp'):
        return clip['source_in'] + local * speed
    u = local / d
    if u < 0:
        s = 2.35 * u
    elif u > 1:
        s = 1.25 + 0.7 * (u - 1)
    else:
        s = 0.7 * u + 0.55 * (1 - (1 - u) ** 3)
    return clip['source_in'] + d * s


def camera(img, clip, local, beats, width, height, index):
    """Keyframed virtual camera: push, pull, pan, beat pulse and impact shake."""
    u = ease(local / clip['duration'])
    style = clip.get('motion_style', 'still')
    z, dx, dy, angle = 1.0, 0.0, 0.0, 0.0
    sign = 1 if index % 2 else -1
    if style == 'push_in':
        z = 1.0 + 0.07 * u
    elif style == 'pull_out':
        z = 1.07 - 0.07 * u
    elif style == 'pan':
        z, dx = 1.04, sign * width * 0.03 * (u * 2 - 1)
    elif style == 'beat_pulse':
        now = clip['timeline_in'] + local
        since = min((now - b for b in beats if 0 <= now - b), default=9)
        z = 1.02 + 0.035 * math.exp(-since * 10)
    if 'shake' in clip.get('effects', []) and 0 <= local < 0.45:
        k = (1 - local / 0.45) ** 2
        z += 0.07 * k
        dx += width * 0.022 * k * math.sin(local * 83)
        dy += width * 0.018 * k * math.cos(local * 67)
        angle = 1.4 * k * math.sin(local * 51)
    ih, iw = img.shape[:2]
    scale = z * 1.04 * width / iw
    mat = cv2.getRotationMatrix2D((iw / 2, ih / 2), angle, scale)
    mat[0, 2] += width / 2 - iw / 2 + dx
    mat[1, 2] += height / 2 - ih / 2 + dy
    return cv2.warpAffine(img, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def render(plan, output_path, scale=1.0, progress=None):
    if not isinstance(plan, dict):
        plan = json.loads(Path(plan).read_text(encoding='utf-8'))
    comp, clips, style = plan['comp'], plan['clips'], plan['style']
    width, height = int(comp['width'] * scale) // 2 * 2, int(comp['height'] * scale) // 2 * 2
    fps, duration, beats = comp['fps'], comp['duration'], plan['beats']
    look = effects.Look(width, height, style['grade'], style['grain'], style['vignette'])
    font = typography.find_font(style.get('font'))
    small = typography.find_font(style.get('caption_font') or 'Poppins-Bold.ttf')
    texts = [typography.TextClip(t['text'], t['start'], t['end'], t['style'], width, height, font, small)
             for t in plan.get('texts', [])]
    output_path = Path(output_path)
    mix = sound.build_mix(plan['music'], plan['sfx'], duration, output_path.parent,
                          style.get('sfx_dir'), style.get('sfx_level', 1.0))
    temp = output_path.with_suffix('.partial.mp4')
    encoder = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
         '-r', str(fps), '-i', '-', '-i', str(mix), '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
         '-pix_fmt', 'yuv420p', '-af', 'loudnorm=I=-14:TP=-2:LRA=11', '-ar', '48000', '-c:a', 'aac',
         '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(temp)],
        stdin=subprocess.PIPE)
    half = [TRANSITIONS[c['transition']][0] / 2 if i else 0 for i, c in enumerate(clips)] + [0]
    readers = {}

    def shot(i, t):
        c = clips[i]
        if i not in readers:
            first = source_time(c, -half[i])
            last = source_time(c, c['duration'] + half[i + 1])
            readers[i] = Reader(c['path'], first, last - first + 0.2, width, height, fps, c.get('focus_x', 0.5))
        local = t - c['timeline_in']
        img = readers[i].get(source_time(c, local), c.get('speed', 1) < 1 or c.get('speed_ramp'))
        return camera(img, c, local, beats, width, height, i)

    try:
        total = int(round(duration * fps))
        cur = 0
        for n in range(total):
            t = n / fps
            while cur + 1 < len(clips) and t >= clips[cur + 1]['timeline_in'] - 1e-6:
                cur += 1
            pair = None
            for k in (cur, cur + 1):   # boundary k sits between clip k-1 and k
                if 0 < k < len(clips) and half[k] and abs(t - clips[k]['timeline_in']) < half[k]:
                    pair = k
            if pair:
                p = (t - (clips[pair]['timeline_in'] - half[pair])) / (2 * half[pair])
                frame = FUNCS[clips[pair]['transition']](shot(pair - 1, t), shot(pair, t), p)
            else:
                frame = shot(cur, t)
            for old in [i for i in readers if i < cur - 1]:
                readers.pop(old).close()
            frame = look.grade(frame)
            c = clips[cur]
            local = t - c['timeline_in']
            if 'glow' in c['effects'] and local < 1.0:
                frame = effects.glow(frame, 0.55 * (1 - local))
            if 'chroma' in c['effects'] and local < 0.35:
                frame = effects.chroma(frame, 1 - local / 0.35)
            if 'light_leak' in c['effects'] and local < 1.2:
                frame = effects.light_leak(frame, local / 1.2)
            frame = np.ascontiguousarray(look.finish(frame, n))
            for tc in texts:
                tc.draw(frame, t)
            fade = min(1.0, (duration - t) / 0.5, 0.3 + t / 0.2)
            if fade < 1:
                frame = cv2.convertScaleAbs(frame, alpha=fade)
            encoder.stdin.write(frame.tobytes())
            if progress and n % fps == 0:
                progress(n / total)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('FFmpeg failed while encoding the reel.')
        temp.replace(output_path)
    finally:
        for r in readers.values():
            r.close()
        if encoder.poll() is None:
            encoder.kill()
    return output_path
