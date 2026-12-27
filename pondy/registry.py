"""Names and durations. To add a transition: add it here and add a function in transitions.py."""
# name: (duration seconds, sound effect or None)
TRANSITIONS = {
    'cut': (0.0, None),
    'dissolve': (0.40, None),
    'zoom_in': (0.34, 'whoosh'),
    'zoom_out': (0.34, 'whoosh'),
    'whip_left': (0.30, 'whoosh'),
    'whip_right': (0.30, 'whoosh'),
    'swipe_up': (0.34, 'swipe'),
    'push': (0.40, 'swipe'),
    'blur': (0.40, 'reverse'),
    'flash': (0.30, None),
    'rgb_glitch': (0.24, 'glitch'),
    'shake': (0.26, 'hit'),
    'mask_circle': (0.44, 'reverse'),
    'mask_diagonal': (0.40, 'swipe'),
}
