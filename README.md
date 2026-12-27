# Pondy Editor v4

## Setup (Windows)
1. Install FFmpeg and add its `bin` folder to PATH.
2. `pip install -r requirements.txt`
3. `python Pondy_Editor_Main.py`

Command line: `python Pondy_Editor_Main.py --footage clips --music song.mp3 --duration 30 --text "Title" --text "Closing line" --scale 0.5` (0.5 = faster preview).

## Outputs
- **Render MP4 (built-in)**: `Pondy_Reel.mp4`, 1080x1920, 30 fps. No After Effects needed.
- **After Effects project**: runs `AFTER_EFFECTS/auto_edit.jsx`; pick the generated `edit_plan.json`. For titles, install the fonts in `fonts/` into Windows.

## Settings: pondy_config.json
grade, pace, transition_intensity (0-2), grain, vignette, sfx_level, font, caption_font, ae_font, ae_caption_font, sfx_dir, texts.

## Sound effects
Built-in effects are synthesised. For recorded ones, put a file in `sfx/whoosh/`, `sfx/swipe/`, `sfx/hit/`, `sfx/impact/`, `sfx/riser/`, `sfx/reverse/` or `sfx/glitch/` (the first file in each folder is used).

## Extending
- Transition: add a function in `pondy/transitions.py`, its duration and sound in `pondy/registry.py`, a place in `director.choose_transition`, and a branch in `transitionIn` in the JSX.
- Colour look: add to `GRADES` in `pondy/effects.py`.
- Text style: `pondy/typography.py`.

## Differences in the After Effects output
Glitch is a position jitter, there is no RGB split, and grade, glow and light leak use AE's own effects, so it will not match the MP4 pixel for pixel.

## Test status
MP4 path: rendered on Linux with synthetic clips and music. `python test_pipeline.py` checks transitions and effects.
After Effects path: only run against a mock object, never inside After Effects. Check `ae_composition_report.txt` for effect warnings on first run.
The Tkinter window was not opened during testing.
