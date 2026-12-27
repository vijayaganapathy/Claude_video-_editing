"""Sound design: synthesised (royalty-free) effects, placement and mix.
To use your own recordings put files in sfx/<name>/ (whoosh, swipe, hit, impact, riser, reverse, glitch)."""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
ROOT = Path(__file__).resolve().parent.parent
GAIN = {'whoosh': 0.32, 'swipe': 0.26, 'hit': 0.38, 'impact': 0.60, 'riser': 0.24,
        'reverse': 0.24, 'glitch': 0.20, 'ambient': 0.025}


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def _swept_noise(sec, f0, f1, seed):
    """Noise through a one-pole band-pass whose centre glides from f0 to f1."""
    from scipy.signal import lfilter
    n = int(sec * SR)
    noise = np.random.default_rng(seed).standard_normal(n)
    out, block = np.zeros(n), 512
    zl, zh = np.zeros(1), np.zeros(1)
    for i in range(0, n, block):
        f = f0 * (f1 / f0) ** (i / n)
        al = 1 - np.exp(-2 * np.pi * f * 1.6 / SR)
        ah = 1 - np.exp(-2 * np.pi * f * 0.6 / SR)
        lp, zl = lfilter([al], [1, al - 1], noise[i:i + block], zi=zl)
        low, zh = lfilter([ah], [1, ah - 1], lp, zi=zh)
        out[i:i + block] = lp - low
    return out


def _norm(x):
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def synth(name):
    """Return (samples, anchor seconds) - the anchor lands on the visual cut."""
    if name in ('whoosh', 'swipe'):
        sec, f0, f1 = (0.55, 250, 3500) if name == 'whoosh' else (0.35, 900, 6000)
        x = _swept_noise(sec, f0, f1, 1)
        u = np.linspace(0, 1, len(x))
        env = np.where(u < 0.55, (u / 0.55) ** 2.5, ((1 - u) / 0.45) ** 2)
        return _norm(x * env), sec * 0.55
    if name in ('hit', 'impact'):
        sec = 0.4 if name == 'hit' else 1.4
        t = _t(sec)
        freq = 42 + 90 * np.exp(-t * 18)
        body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * (10 if name == 'hit' else 3))
        click = _swept_noise(sec, 2500, 300, 2) * np.exp(-t * 30)
        return _norm(body + 0.5 * _norm(click)), 0.005
    if name == 'riser':
        sec = 2.0
        t = _t(sec)
        u = t / sec
        x = _norm(_swept_noise(sec, 200, 7000, 3)) + 0.3 * np.sin(2 * np.pi * np.cumsum(180 + 700 * u ** 2) / SR)
        return _norm(x * u ** 2.2 * np.minimum(1, (1 - u) * 60)), sec
    if name == 'reverse':
        t = _t(0.9)
        x = (_swept_noise(0.9, 6000, 3000, 4) * np.exp(-t * 5))[::-1]
        return _norm(x * np.minimum(1, (0.9 - t) * 80)), 0.9
    if name == 'glitch':
        rng = np.random.default_rng(6)
        parts = [np.sign(np.sin(2 * np.pi * rng.integers(200, 2400) * _t(0.03))) * rng.random() for _ in range(7)]
        return _norm(np.concatenate(parts)), 0.1
    x = _swept_noise(4.0, 350, 350, 7)
    return _norm(x), 0.0


def load_sfx(name, sfx_dir=None):
    folder = Path(sfx_dir or ROOT / 'sfx') / name
    files = sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.wav', '.mp3', '.flac', '.ogg')) \
        if folder.is_dir() else []
    if not files:
        return synth(name)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(files[0]), '-ac', '1', '-ar', str(SR),
                          '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).copy()
    peak = int(np.argmax(np.abs(x))) / SR
    return _norm(x), peak


def plan_sfx(clips, music, duration, transitions):
    cues = [{'name': 'ambient', 'time': 0.0}]
    for d in music['drops']:
        if d >= 2.0:
            cues.append({'name': 'riser', 'time': d})
        cues.append({'name': 'impact', 'time': d})
    for c in clips[1:]:
        name = transitions[c['transition']][1]
        t = c['timeline_in']
        if name and not (name == 'hit' and any(abs(t - d) < 0.05 for d in music['drops'])):
            cues.append({'name': name, 'time': t})
        elif c['cut_reason'] == 'section':
            cues.append({'name': 'hit', 'time': t})
    return sorted(cues, key=lambda c: c['time'])


def build_mix(music_path, cues, duration, out_dir, sfx_dir=None, level=1.0):
    """Write mix.wav plus individual stems (used by the After Effects script)."""
    out_dir = Path(out_dir)
    stems = out_dir / 'sfx_stems'
    stems.mkdir(parents=True, exist_ok=True)
    total = int(duration * SR)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(music_path), '-t', str(duration), '-ac', '2',
                          '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    bed = np.zeros((total, 2), np.float32)
    music = np.frombuffer(raw, np.float32).reshape(-1, 2)[:total]
    bed[:len(music)] = music * (0.80 / (np.abs(music).max() + 1e-9))
    fx, duck = np.zeros(total, np.float32), np.ones(total, np.float32)
    cache = {}
    for cue in cues:
        name = cue['name']
        if name not in cache:
            cache[name] = load_sfx(name, sfx_dir)
            sf.write(stems / f'{name}.wav', cache[name][0] * GAIN[name] * level, SR)
        data, anchor = cache[name]
        cue['file'] = str((stems / f'{name}.wav').resolve())
        cue['anchor'] = round(anchor, 3)
        if name == 'ambient':
            data = np.tile(data, total // len(data) + 1)[:total]
        start = int((cue['time'] - anchor) * SR)
        a, b = max(0, start), min(total, start + len(data))
        if b > a:
            fx[a:b] += data[a - start:b - start] * GAIN[name] * level
        if name == 'impact':
            i = int(cue['time'] * SR)
            n = min(int(0.35 * SR), total - i)
            if n > 0:
                duck[i:i + n] = np.minimum(duck[i:i + n], np.linspace(0.75, 1.0, n))
    mix = bed * duck[:, None] + fx[:, None]
    over = np.abs(mix) > 0.85
    mix[over] = np.sign(mix[over]) * (0.85 + 0.13 * np.tanh((np.abs(mix[over]) - 0.85) / 0.13))
    fade = min(total, int(0.8 * SR))
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    path = out_dir / 'mix.wav'
    sf.write(path, mix, SR)
    return path
