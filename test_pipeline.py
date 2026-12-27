"""Smoke test: every registered transition and effect produces a valid frame."""
import numpy as np
from pondy import effects
from pondy.registry import TRANSITIONS
from pondy.transitions import FUNCS

a = np.full((320, 180, 3), (40, 90, 200), np.uint8)
b = np.full((320, 180, 3), (200, 160, 30), np.uint8)
a[100:200, 40:120] = 255
b[50:250, 80:100] = 0
bad = []
for name in TRANSITIONS:
    if name == 'cut':
        continue
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = FUNCS[name](a.copy(), b.copy(), p)
        assert out.shape == a.shape and out.dtype == np.uint8, name
    for p, target in ((0.0, a), (1.0, b)):
        err = np.abs(FUNCS[name](a.copy(), b.copy(), p).astype(int) - target).mean()
        if err > 6:
            bad.append((name, p, round(float(err), 1)))
for fn in (effects.glow, effects.chroma):
    assert fn(a, 0.5).shape == a.shape
assert effects.light_leak(a, 0.5).shape == a.shape
print('FAILED' if bad else 'all transitions and effects OK', bad or '')
