"""Shot selection, framing, and choice of transitions / effects."""
import math
import numpy as np

from .registry import TRANSITIONS


def sample_clip(cand, step=0.4):
    """Sample one scene: per-moment quality, motion, horizontal drift and focus point."""
    import cv2
    cap = cv2.VideoCapture(cand['path'])
    out, prev, sig = [], None, []
    t = cand['source_in']
    step = max(step, (cand['source_out'] - cand['source_in']) / 60)
    while t < cand['source_out'] - 0.02:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (192, max(2, int(192 * h / w))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        sharp = min(1.0, float(lap.var()) / 300.0)
        expo = max(0.0, 1.0 - abs(float(gray.mean()) - 118) / 118)
        motion, drift = 0.0, 0.0
        salient = lap.copy()
        if prev is not None:
            diff = cv2.absdiff(prev, gray).astype(np.float32)
            motion = min(1.0, float(diff.mean()) / 28.0)
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            drift = float(np.median(flow[..., 0]))
            salient += diff * 2
        col = salient.sum(axis=0)
        focus = float((col * np.arange(len(col))).sum() / (col.sum() + 1e-6) / len(col))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        if len(sig) < 1 or len(out) % 4 == 0:
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            sig.append(hist / (hist.sum() + 1e-6))
        out.append({'t': t, 'sharp': sharp, 'expo': expo, 'motion': motion, 'drift': drift, 'focus': focus})
        prev = gray
        t += step
    cap.release()
    cand['samples'] = out
    cand['signature'] = np.mean(sig, axis=0).tolist() if sig else []
    return cand


def similarity(a, b):
    """Histogram intersection, 1.0 = same palette/composition mix."""
    if not a.get('signature') or not b.get('signature'):
        return 0.0
    return float(np.minimum(a['signature'], b['signature']).sum())


def reject_weak(candidates):
    good, rejected = [], []
    for c in candidates:
        s = c['samples']
        if not s:
            rejected.append((c, 'unreadable'))
            continue
        sharp = float(np.median([x['sharp'] for x in s]))
        expo = float(np.median([x['expo'] for x in s]))
        if expo < 0.18:
            rejected.append((c, 'too dark or blown out'))
        elif sharp < 0.04 or c.get('ai_blurred'):
            rejected.append((c, 'blurred'))
        elif c['visual_score'] < 0.22:
            rejected.append((c, 'low quality'))
        else:
            good.append(c)
    if not good:  # never fail just because all footage is weak
        good = sorted((c for c in candidates if c['samples']), key=lambda c: -c['visual_score'])
    return good, rejected


def best_window(cand, need, used, level):
    """Best start time inside the scene for a shot of length `need` (source seconds)."""
    lo, hi = cand['source_in'] + 0.05, cand['source_out'] - 0.05
    if hi - lo < need:
        return None
    target = {'low': 0.15, 'mid': 0.35, 'high': 0.65}[level]
    best = None
    for start in np.arange(lo, hi - need + 1e-6, 0.2):
        if any(start < b and start + need > a for a, b in used):
            continue
        win = [x for x in cand['samples'] if start - 0.2 <= x['t'] <= start + need + 0.2]
        if not win:
            continue
        m = np.mean([x['motion'] for x in win])
        score = (np.mean([x['sharp'] for x in win]) * 0.35 + np.mean([x['expo'] for x in win]) * 0.30
                 + (1 - abs(m - target)) * 0.35)
        if best is None or score > best[0]:
            best = (float(score), float(start), win)
    return best


def pick_shot(pool, slot_len, level, history, used, counts, role):
    ranked = []
    for idx, c in enumerate(pool):
        win = best_window(c, slot_len, used.get(c['path'], []), level)
        if win is None:
            continue
        w_score, start, samples = win
        score = 0.55 * c['visual_score'] + 0.45 * w_score
        if role in ('opening', 'drop'):
            score += 0.25 * c['visual_score'] + 0.10 * c.get('motion_score', 0)
        if slot_len > 2.0:
            score += 0.10 * c.get('sharpness_score', 0)
        score -= 0.22 * counts.get(c['path'], 0)
        for age, old in enumerate(reversed(history[-3:])):
            weight = 1.0 / (age + 1)
            score -= 0.25 * weight * max(0.0, similarity(c, old) - 0.6)
            if old['path'] == c['path']:
                score -= 0.6 * weight
        ranked.append((score, -idx, c, start, samples))
    if not ranked:
        return None
    ranked.sort(reverse=True, key=lambda r: r[:2])
    return ranked[0][2:]


def choose_transition(reason, level, drift, history, intensity):
    """Most cuts stay clean; transitions mark drops, sections and camera movement."""
    recent = [h for h in history if h != 'cut']
    last = recent[-1] if recent else None
    since = next((i for i, h in enumerate(reversed(history)) if h != 'cut'), 99)
    if reason == 'opening':
        return 'cut'
    if reason == 'drop':
        options = ['flash', 'zoom_in', 'rgb_glitch']
    elif reason == 'section':
        options = ['push', 'mask_circle', 'blur', 'mask_diagonal'] if level != 'low' else ['dissolve', 'blur', 'mask_diagonal']
    elif abs(drift) > 1.2 and since >= (1 if intensity >= 2 else 2):
        return 'whip_left' if drift < 0 else 'whip_right'
    elif since >= {0: 5, 1: 3, 2: 2}[intensity]:
        options = {'low': ['dissolve', 'zoom_out'], 'mid': ['zoom_in', 'swipe_up', 'zoom_out'],
                   'high': ['zoom_in', 'shake', 'whip_left', 'rgb_glitch']}[level]
    else:
        return 'cut'
    fresh = [o for o in options if o != last] or options
    pick = fresh[len(recent) % len(fresh)]
    assert pick in TRANSITIONS
    return pick


def assemble(candidates, slots, duration, intensity=1):
    pool, rejected = reject_weak(candidates)
    clips, history, used, counts, trans = [], [], {}, {}, []
    for i, (start, end, level, reason) in enumerate(slots):
        length = end - start
        ramp = reason == 'drop' and length >= 1.2
        transition = None
        need = length * (1.25 if ramp else 1.0) + 0.5
        slow = 1.0
        pick = None
        # Prefer a full window with transition handles; relax gracefully for short footage.
        for factor, slow_try in ((1.0, 1.0), (0.75, 1.0), (1.0, 0.6), (1.0, 0.35)):
            req = max(0.3, (need if factor == 1.0 else length) * slow_try)
            pick = pick_shot(pool, req, level, history, used, counts, reason)
            if pick is None:
                pick = pick_shot(pool, req, level, history, {}, counts, reason)
            if pick:
                slow = slow_try
                break
        if pick is None:
            c = max(pool, key=lambda c: c['source_out'] - c['source_in'])
            slow = max(0.1, (c['source_out'] - c['source_in'] - 0.1) / need)
            pick = (c, c['source_in'] + 0.05, c['samples'])
        c, src, samples = pick
        drift = float(np.mean([x['drift'] for x in samples]))
        focus = float(np.clip(np.median([x['focus'] for x in samples]), 0.2, 0.8))
        transition = choose_transition(reason, level, drift, trans, intensity)
        trans.append(transition)
        src_in = src + (0.25 * slow if src + need * slow <= c['source_out'] - 0.04 else 0.0)
        effects = []
        if reason == 'drop':
            effects += ['shake', 'glow', 'chroma']
        if reason == 'section' and level != 'low':
            effects.append('light_leak')
        motion = ('push_in' if i % 3 == 0 else 'pull_out' if i % 3 == 1 else 'pan') \
            if (length >= 1.4 or level == 'low') else 'still'
        if level == 'high' and length >= 1.4:
            motion = 'beat_pulse'
        clips.append({
            'path': c['path'], 'source_in': round(src_in, 3), 'timeline_in': start,
            'duration': round(length, 3), 'speed': round(slow, 3),
            'speed_ramp': bool(ramp and slow == 1.0), 'focus_x': round(focus, 3),
            'motion_style': motion, 'effects': effects, 'level': level, 'cut_reason': reason,
            'transition': transition, 'width': c['width'], 'height': c['height'],
            'motion_score': c['motion_score'], 'visual_score': c['visual_score'],
            'sharpness_score': c.get('sharpness_score', 0), 'exposure_score': c.get('exposure_score', 0),
            'composition_score': c.get('composition_score', 0), 'caption': c.get('caption', ''),
            'semantic_score': c.get('semantic_score'),
        })
        used.setdefault(c['path'], []).append((src, src + need * slow))
        counts[c['path']] = counts.get(c['path'], 0) + 1
        history.append(c)
    return clips, rejected
