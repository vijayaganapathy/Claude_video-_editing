"""Musical structure: beat grid -> downbeats -> bar energy -> drops -> cut grid."""
import numpy as np

HOP = 256
SR = 22050


def analyze_music(path, duration):
    import librosa
    y, sr = librosa.load(str(path), sr=SR, mono=True, duration=duration + 4)
    if y.size < sr:
        raise RuntimeError('The selected music file has less than one second of readable audio.')
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=HOP, trim=False)
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)
    length = len(y) / sr
    if len(beats) < 8 or not 40 <= bpm <= 220:
        bpm = 120.0
        beats = np.arange(0, length, 0.5)

    # Extend the grid over quiet intros/outros where the tracker finds nothing.
    step = float(np.median(np.diff(beats)))
    beats = list(map(float, beats))
    while beats[0] - step > 0.05:
        beats.insert(0, beats[0] - step)
    while beats[-1] + step < length:
        beats.append(beats[-1] + step)
    beats = np.array(beats)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = S[freqs <= 150].mean(axis=0)
    # Trackers often lock onto off-beat hi-hats. The kick shows where the beat really is.
    attack = np.maximum(0, np.diff(low, prepend=low[0]))
    at = librosa.frames_to_time(np.arange(len(attack)), sr=sr, hop_length=HOP)

    def kick_score(grid):
        return sum(attack[(at >= t - 0.05) & (at <= t + 0.05)].max(initial=0) for t in grid)

    half = step / 2
    if kick_score(beats + half) > 1.35 * kick_score(beats):
        beats = beats + half
        if beats[0] - step >= -0.03:
            beats = np.insert(beats, 0, max(0.0, beats[0] - step))
    rms = librosa.feature.rms(S=S)[0]
    t_frames = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)

    def around(curve, t, width):
        m = (t_frames >= t - 0.03) & (t_frames < t + width)
        return float(curve[m].max()) if m.any() else 0.0

    n = min(len(onset), len(low))
    low_rise = np.maximum(0, np.diff(low[:n], prepend=low[0]))
    # Downbeat phase: the beat position (mod 4) with the most low-end attack.
    phase = int(np.argmax([sum(around(low_rise, t, 0.08) + 0.3 * around(onset, t, 0.08)
                               for t in beats[p::4]) for p in range(4)]))

    hit = np.array([around(onset, t, 0.08) for t in beats])
    bass = np.array([around(low, t, step) for t in beats])
    loud = np.array([float(rms[(t_frames >= t) & (t_frames < t + step)].mean())
                     if ((t_frames >= t) & (t_frames < t + step)).any() else 0.0 for t in beats])
    norm = lambda a: np.clip(a / (np.percentile(a, 95) + 1e-9), 0, 1)
    hit, bass, loud = norm(hit), norm(bass), norm(loud)

    bars = []
    for i in range(phase, len(beats), 4):
        sl = slice(i, i + 4)
        e = float(0.6 * loud[sl].mean() + 0.4 * bass[sl].mean())
        bars.append({'beat': i, 'time': float(beats[i]), 'energy': e})
    energies = [b['energy'] for b in bars] or [0.5]
    lo, hi = np.percentile(energies, 30), np.percentile(energies, 70)
    for k, b in enumerate(bars):
        b['level'] = 'high' if b['energy'] >= max(hi, 0.55) else 'low' if b['energy'] <= lo and b['energy'] < 0.55 else 'mid'
        prev = np.mean(energies[max(0, k - 2):k]) if k else b['energy']
        b['jump'] = b['energy'] - float(prev)

    # Drops: the biggest energy jumps into a loud bar, at least 4 bars apart.
    drops = []
    for b in sorted(bars, key=lambda b: -b['jump']):
        if b['jump'] > 0.18 and b['energy'] > 0.5 and all(abs(b['time'] - d) > step * 15 for d in drops):
            drops.append(b['time'])
    drops = sorted(drops)

    events = []
    for i, t in enumerate(beats):
        if not 0 <= t < duration:
            continue
        downbeat = (i - phase) % 4 == 0
        strength = float(0.45 * hit[i] + 0.30 * loud[i] + 0.25 * bass[i])
        kind = ('bass_drop' if any(abs(t - d) < 0.02 for d in drops)
                else 'impact' if downbeat and strength > 0.55
                else 'beat' if strength > 0.45 else 'soft')
        events.append({'time': round(float(t), 3), 'kind': kind, 'strength': round(strength, 3),
                       'bass': round(float(bass[i]), 3), 'energy': round(float(loud[i]), 3),
                       'downbeat': bool(downbeat), 'beat_index': i})
    return {'bpm': bpm, 'beat': step, 'beats': [float(b) for b in beats], 'phase': phase,
            'bars': bars, 'drops': [d for d in drops if d < duration], 'events': events,
            'length': length}


def plan_slots(music, duration, pace='balanced'):
    """Return [(start, end, level, reason)] - cuts only on musically meaningful beats."""
    beats, bars, drops, step = music['beats'], music['bars'], music['drops'], music['beat']
    mult = {'calm': 2.0, 'balanced': 1.0, 'energetic': 0.6}.get(pace, 1.0)

    def bar_at(t):
        cur = bars[0]
        for b in bars:
            if b['time'] <= t + 0.02:
                cur = b
        return cur

    # Shot lengths in beats, cycled so sections breathe instead of repeating one length.
    patterns = {'low': [8, 4, 4], 'mid': [4, 2, 2, 4], 'high': [2, 1, 1, 4, 2, 2]}
    counters = {k: 0 for k in patterns}
    grid = [b for b in beats if b < duration]
    slots, start, i, reason = [], 0.0, 0, 'opening'
    while start < duration - 0.05:
        level = bar_at(start)['level']
        want = patterns[level][counters[level] % len(patterns[level])]
        counters[level] += 1
        want = max(1, int(round(want * mult)))
        next_drop = next((d for d in drops if d > start + 0.05), None)
        if next_drop is not None and next_drop - start <= step * 8.5:
            left = int(round((next_drop - start) / step))
            want = 2 if left > 4 else 1 if left <= 2 else 2   # accelerate into the drop
        if any(abs(start - d) < 0.05 for d in drops):
            want = max(want, 4)                              # let the drop shot land
        while i < len(grid) and grid[i] <= start + 0.02:
            i += 1
        j = i + want - 1
        if not slots:
            want_t = max(1.6, want * step)
            j = next((k for k, b in enumerate(grid) if b >= want_t - 0.05), len(grid))
        end = grid[j] if j < len(grid) else duration
        if next_drop is not None and start < next_drop < end:
            end = next_drop
        # Never cross into a new energy section inside one shot.
        for b in bars[1:]:
            prev = bars[bars.index(b) - 1]
            if start + step * 1.5 < b['time'] < end and b['level'] != prev['level']:
                end = b['time']
                break
        while end - start < 0.45 and end < duration:
            later = [b for b in grid if b > end + 0.02]
            end = later[0] if later else duration
        if duration - end < 0.8:
            end = duration
        slots.append((round(start, 3), round(end, 3), level, reason))
        reason = ('drop' if any(abs(end - d) < 0.05 for d in drops)
                  else 'section' if bar_at(end)['level'] != level else 'beat')
        start = end
    return slots
