import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

from pondy import director, music as music_ai, renderer, sound, typography
from pondy.registry import TRANSITIONS

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    'grade': 'teal_orange',        # teal_orange | warm_film | clean | none
    'pace': 'balanced',            # calm | balanced | energetic
    'transition_intensity': 1,     # 0 subtle, 1 balanced, 2 high
    'grain': 0.035, 'vignette': 0.22, 'sfx_level': 1.0,
    'font': 'Anton-Regular.ttf', 'caption_font': 'Poppins-Bold.ttf',
    'ae_font': 'Anton-Regular', 'ae_caption_font': 'Poppins-Bold',   # installed PostScript names
    'sfx_dir': '',                 # empty = ./sfx, then built-in synthesised effects
    'texts': [],                   # first = title, last = closing line
}


def load_config(overrides=None):
    config = dict(DEFAULTS)
    path = HERE / 'pondy_config.json'
    if path.is_file():
        config.update(json.loads(path.read_text(encoding='utf-8')))
    config.update({k: v for k, v in (overrides or {}).items() if v not in (None, '')})
    return config

VIDEO_EXTS = {'.mp4', '.mov', '.mxf', '.avi', '.m4v', '.webm'}
FPS = 30


# Optional local vision AI (Ollama). No cloud API key or footage upload is required.
# Install Ollama and pull a vision model, e.g. `ollama pull qwen2.5vl:3b`.
OLLAMA_URL = os.environ.get("PONDY_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("PONDY_VISION_MODEL", "qwen2.5vl:3b")

def vision_ai_available():
    """Return True only when the configured local Ollama model responds."""
    try:
        import urllib.request
        req = urllib.request.Request(OLLAMA_URL.rsplit('/api/generate', 1)[0] + '/api/tags')
        with urllib.request.urlopen(req, timeout=2) as response:
            return response.status == 200
    except Exception:
        return False

def describe_scene_with_ollama(path, start, end):
    """Caption one representative frame and score useful visual content locally."""
    import base64
    import urllib.request
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, (start + end) * 0.5) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    frame = cv2.resize(frame, (640, 360))
    ok, encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    prompt = (
        'Analyze this video frame for selecting a good short-form social media edit. '
        'Return ONLY valid JSON with keys caption, subject, action, usable_score, '
        'blurred, duplicate_like. caption: concise factual visual description. '
        'subject: main visible subject. action: visible action or static. '
        'usable_score: integer 0-100 based on clear, relevant, visually useful content; '
        'do not reward text overlays. blurred and duplicate_like must be booleans. '
        'Do not guess identities or events not visible.'
    )
    payload = {
        'model': OLLAMA_MODEL, 'prompt': prompt,
        'images': [base64.b64encode(encoded.tobytes()).decode('ascii')],
        'stream': False, 'format': 'json',
        'options': {'temperature': 0.1}
    }
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=50) as response:
        raw = json.loads(response.read().decode('utf-8'))
    result = json.loads(raw.get('response', '{}'))
    score = max(0, min(100, int(result.get('usable_score', 50))))
    return {
        'caption': str(result.get('caption', ''))[:240],
        'subject': str(result.get('subject', ''))[:100],
        'action': str(result.get('action', ''))[:100],
        'semantic_score': round(score / 100.0, 3),
        'ai_blurred': bool(result.get('blurred', False)),
        'ai_duplicate_like': bool(result.get('duplicate_like', False))
    }

def caption_similarity(a, b):
    """Simple token overlap used to avoid repeating nearly identical AI captions."""
    words_a = set(re.findall(r'[a-z0-9]+', str(a).lower()))
    words_b = set(re.findall(r'[a-z0-9]+', str(b).lower()))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / max(1, len(words_a | words_b))


def run_cmd(args):
    return subprocess.run(args, capture_output=True, text=True, check=True)


def ffprobe_info(path):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
           '-show_entries', 'stream=width,height,duration:format=duration',
           '-of', 'json', str(path)]
    data = json.loads(run_cmd(cmd).stdout)
    stream = data.get('streams', [{}])[0]
    duration = float(stream.get('duration') or data.get('format', {}).get('duration') or 0)
    return int(stream.get('width', 1920)), int(stream.get('height', 1080)), duration


def detect_scenes(video_path):
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
        video = open_video(str(video_path))
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=25.0, min_scene_len=12))
        manager.detect_scenes(video)
        scenes = manager.get_scene_list()
        result = [(a.get_seconds(), b.get_seconds()) for a, b in scenes]
        if result:
            return result
    except Exception:
        pass
    _, _, duration = ffprobe_info(video_path)
    return [(0.0, duration)]


def percentile_norm(values):
    if not values:
        return []
    vals = sorted(float(v) for v in values)
    lo = vals[int((len(vals) - 1) * 0.10)]
    hi = vals[int((len(vals) - 1) * 0.90)]
    if hi <= lo:
        return [0.0 for _ in values]
    return [max(0.0, min(1.0, (float(v) - lo) / (hi - lo))) for v in values]


def motion_score(path, start, end):
    """Fast sampled frame-difference score; higher usually means more visible movement."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return 0.0
        samples = [start + (end - start) * f for f in (0.18, 0.42, 0.66, 0.88)]
        prev = None
        diffs = []
        for sec in samples:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, sec) * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                diffs.append(float(cv2.absdiff(prev, gray).mean()))
            prev = gray
        cap.release()
        if not diffs:
            return 0.0
        return round(min(1.0, sum(diffs) / len(diffs) / 28.0), 3)
    except Exception:
        return 0.0


def visual_quality_scores(path, start, end):
    """Estimate sharpness, exposure balance and composition quality from sampled frames."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return 0.0, 0.0, 0.0
        vals = []
        for frac in (0.2, 0.5, 0.8):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, start + (end-start)*frac) * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            small = cv2.resize(frame, (320, 180))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            sharp = min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 220.0)
            mean = float(gray.mean())
            # Penalize severely dark/bright images; accept a broad natural exposure range.
            exposure = max(0.0, 1.0 - abs(mean - 118.0) / 118.0)
            h, w = gray.shape
            # Simple center-weighted subject proxy: central detail vs global detail.
            center = gray[h//4:3*h//4, w//4:3*w//4]
            comp = min(1.0, cv2.Laplacian(center, cv2.CV_64F).var() / (cv2.Laplacian(gray, cv2.CV_64F).var() + 1e-6))
            vals.append((sharp, exposure, comp))
        cap.release()
        if not vals:
            return 0.0, 0.0, 0.0
        return tuple(round(sum(v[i] for v in vals)/len(vals), 3) for i in range(3))
    except Exception:
        return 0.0, 0.0, 0.0


def build_candidates(footage_dir, use_vision_ai=True):
    candidates = []
    files = sorted(p for p in Path(footage_dir).iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not files:
        raise RuntimeError('No supported video files found in the selected footage folder.')
    for p in files:
        w, h, dur = ffprobe_info(p)
        if dur <= 0:
            continue
        for start, end in detect_scenes(p):
            length = end - start
            if length < 0.75:
                continue
            motion = motion_score(p, start, end)
            sharp, exposure, composition = visual_quality_scores(p, start, end)
            duration_score = min(1.0, length / 3.0)
            # Motion is useful, but not allowed to dominate image quality.
            score = (0.28 * motion + 0.30 * sharp + 0.18 * exposure +
                     0.14 * composition + 0.10 * duration_score)
            candidates.append({
                'path': str(p.resolve()), 'source_in': round(max(0.0, start), 3),
                'source_out': round(min(dur, end), 3), 'source_duration': dur,
                'width': w, 'height': h, 'motion_score': motion,
                'sharpness_score': sharp, 'exposure_score': exposure,
                'composition_score': composition, 'visual_score': round(score, 3)
            })
    if not candidates:
        raise RuntimeError('Could not find usable scenes in the selected footage.')

    # Semantic vision analysis is optional and runs locally through Ollama.
    ai_enabled = bool(use_vision_ai and vision_ai_available())
    if ai_enabled:
        for index, candidate in enumerate(candidates):
            try:
                semantic = describe_scene_with_ollama(
                    candidate['path'], candidate['source_in'], candidate['source_out'])
                if semantic:
                    candidate.update(semantic)
                    # Blend human-visible semantic usefulness with objective image quality.
                    candidate['visual_score'] = round(
                        0.62 * candidate['visual_score'] + 0.38 * semantic['semantic_score'], 3)
                    if semantic['ai_blurred']:
                        candidate['visual_score'] = round(candidate['visual_score'] * 0.55, 3)
                    if semantic['ai_duplicate_like']:
                        candidate['visual_score'] = round(candidate['visual_score'] * 0.78, 3)
            except Exception as exc:
                candidate['vision_error'] = str(exc)[:180]
    for candidate in candidates:
        candidate.setdefault('caption', '')
        candidate.setdefault('subject', '')
        candidate.setdefault('action', '')
        candidate.setdefault('semantic_score', None)
    return candidates


def build_edit_plan(footage_dir, music_path, duration_seconds, output_dir, options=None, use_vision_ai=True):
    config = load_config(options)
    candidates = build_candidates(footage_dir, use_vision_ai=use_vision_ai)
    ai_used = any(c.get('semantic_score') is not None for c in candidates)
    music = music_ai.analyze_music(music_path, duration_seconds)
    duration = round(min(float(duration_seconds), music['length']), 3)
    for candidate in candidates:
        director.sample_clip(candidate)
    slots = music_ai.plan_slots(music, duration, config['pace'])
    clips, rejected = director.assemble(candidates, slots, duration, int(config['transition_intensity']))
    if not clips:
        raise RuntimeError('The editor could not assemble any usable shots.')
    texts = typography.schedule_text(config['texts'], music, duration)
    cues = sound.plan_sfx(clips, music, duration, TRANSITIONS)
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mix = sound.build_mix(music_path, cues, duration, out, config['sfx_dir'] or None, config['sfx_level'])
    used = sorted({c['path'] for c in clips})
    plan = {
        'version': 4,
        'comp': {'width': 1080, 'height': 1920, 'fps': FPS, 'duration': duration},
        'music': str(Path(music_path).resolve()), 'music_bpm': round(music['bpm'], 2),
        'mix': str(mix), 'beats': [round(b, 3) for b in music['beats']], 'drops': music['drops'],
        'audio_events': music['events'], 'clips': clips, 'texts': texts, 'sfx': cues,
        'style': {k: v for k, v in config.items() if k != 'texts'},
        'transition_durations': {k: v[0] for k, v in TRANSITIONS.items()},
        'source_files_available': len({c['path'] for c in candidates}),
        'source_files_used': len(used), 'source_files_used_list': used,
        'rejected_scenes': [{'path': c['path'], 'start': c['source_in'], 'reason': why} for c, why in rejected],
        'output_dir': str(out), 'vision_ai_enabled': ai_used,
        'notes': ('Local Ollama vision AI analyzed scene content. ' if ai_used else
                  'Local vision AI was unavailable; using visual-quality heuristics only. ')
    }
    plan_path = out / 'edit_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    return plan_path, len(clips), music['bpm']


def launch_after_effects(ae_exe, jsx_path):
    if not ae_exe or not Path(ae_exe).exists():
        raise RuntimeError('Select a valid AfterFX.exe path.')
    if not jsx_path.exists():
        raise RuntimeError(f'After Effects script not found: {jsx_path}')
    subprocess.Popen([ae_exe, '-r', str(jsx_path)], cwd=str(Path(ae_exe).parent))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('AI Reels Editor — Vision & Beat-Sync Edition')
        self.geometry('780x760')
        self.minsize(720, 720)
        self.footage = tk.StringVar()
        self.music = tk.StringVar()
        self.output = tk.StringVar(value=str(Path.home() / 'Videos' / 'AI_Reels_Output'))
        self.ae = tk.StringVar()
        self.duration = tk.StringVar(value='45')
        cfg = load_config()
        self.mode = tk.StringVar(value='Render MP4 (built-in)')
        self.font = tk.StringVar(value=cfg['font'])
        self.grade = tk.StringVar(value=cfg['grade'])
        self.pace = tk.StringVar(value=cfg['pace'])
        self.status = tk.StringVar(value='Choose footage and music (After Effects only for the AE mode). Optional AI: Ollama + qwen2.5vl:3b.')
        self._build()

    def _build(self):
        pad = {'padx': 12, 'pady': 7}
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='AI Reels Editor', font=('Segoe UI', 19, 'bold')).grid(row=0, column=0, columnspan=3, sticky='w', **pad)
        self._path_row(frame, 1, 'Raw footage folder', self.footage, self.pick_folder)
        self._path_row(frame, 2, 'Background music', self.music, self.pick_music)
        self._path_row(frame, 3, 'Output folder', self.output, self.pick_output)
        self._path_row(frame, 4, 'AfterFX.exe', self.ae, self.pick_ae)
        ttk.Label(frame, text='Target duration (seconds)').grid(row=5, column=0, sticky='w', **pad)
        ttk.Combobox(frame, textvariable=self.duration, values=['30', '45', '60'], width=12, state='readonly').grid(row=5, column=1, sticky='w', **pad)
        options = ttk.Frame(frame)
        options.grid(row=6, column=0, columnspan=3, sticky='ew', padx=12)
        rows = [('Output', self.mode, ['Render MP4 (built-in)', 'After Effects project']),
                ('Colour look', self.grade, ['teal_orange', 'warm_film', 'clean', 'none']),
                ('Pacing', self.pace, ['calm', 'balanced', 'energetic'])]
        for r, (label, var, values) in enumerate(rows):
            ttk.Label(options, text=label, width=24).grid(row=r, column=0, sticky='w', pady=3)
            ttk.Combobox(options, textvariable=var, values=values, width=26, state='readonly').grid(row=r, column=1, sticky='w')
        ttk.Label(options, text='Title font (.ttf)', width=24).grid(row=3, column=0, sticky='w', pady=3)
        ttk.Entry(options, textvariable=self.font, width=29).grid(row=3, column=1, sticky='w')
        ttk.Button(options, text='Browse', command=self.pick_font).grid(row=3, column=2, padx=8)
        ttk.Label(options, text='On-screen text\n(one line per title/caption)', width=24).grid(row=4, column=0, sticky='nw', pady=3)
        self.text_box = tk.Text(options, width=48, height=5)
        self.text_box.grid(row=4, column=1, columnspan=2, sticky='w', pady=3)
        self.text_box.insert('1.0', '\n'.join(load_config()['texts']))
        self.button = ttk.Button(frame, text='GENERATE REEL', command=self.start)
        self.button.grid(row=7, column=0, columnspan=3, sticky='ew', padx=12, pady=18, ipady=11)
        ttk.Separator(frame).grid(row=8, column=0, columnspan=3, sticky='ew', padx=12)
        ttk.Label(frame, textvariable=self.status, wraplength=690).grid(row=9, column=0, columnspan=3, sticky='w', **pad)
        ttk.Label(frame, text='Cuts follow downbeats and drops · transitions, grade, text and sound design are automatic', foreground='#666').grid(row=10, column=0, columnspan=3, sticky='w', **pad)
        frame.columnconfigure(1, weight=1)

    def _path_row(self, frame, row, label, var, command):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=12, pady=7)
        ttk.Entry(frame, textvariable=var).grid(row=row, column=1, sticky='ew', padx=12, pady=7)
        ttk.Button(frame, text='Browse', command=command).grid(row=row, column=2, padx=12, pady=7)

    def pick_folder(self):
        p = filedialog.askdirectory()
        if p: self.footage.set(p)

    def pick_music(self):
        p = filedialog.askopenfilename(filetypes=[('Audio', '*.mp3 *.wav *.m4a *.aac'), ('All files', '*.*')])
        if p: self.music.set(p)

    def pick_output(self):
        p = filedialog.askdirectory()
        if p: self.output.set(p)

    def pick_ae(self):
        p = filedialog.askopenfilename(filetypes=[('After Effects', 'AfterFX.exe'), ('Executable', '*.exe')])
        if p: self.ae.set(p)

    def pick_font(self):
        p = filedialog.askopenfilename(filetypes=[('Fonts', '*.ttf *.otf')])
        if p: self.font.set(p)

    def say(self, message):
        self.after(0, self.status.set, message)

    def start(self):
        # Read every widget on the UI thread; the worker only gets plain values.
        job = {'footage': self.footage.get(), 'music': self.music.get(), 'output': self.output.get(),
               'duration': int(self.duration.get()), 'ae': self.ae.get(), 'mode': self.mode.get(),
               'options': {'font': self.font.get(), 'grade': self.grade.get(), 'pace': self.pace.get(),
                           'texts': self.text_box.get('1.0', 'end').strip().splitlines()}}
        self.button.state(['disabled'])
        threading.Thread(target=self.work, args=(job,), daemon=True).start()

    def work(self, job):
        try:
            if not Path(job['footage']).is_dir(): raise RuntimeError('Select a valid footage folder.')
            if not Path(job['music']).is_file(): raise RuntimeError('Select a valid music file.')
            for tool in ('ffmpeg', 'ffprobe'):
                if not shutil.which(tool): raise RuntimeError(f'{tool} not found. Add FFmpeg bin to Windows PATH.')
            use_ae = job['mode'].startswith('After')
            if use_ae and not Path(job['ae']).is_file(): raise RuntimeError('Select a valid AfterFX.exe path.')
            self.say('Analyzing footage, music structure and drops...')
            plan_path, count, bpm = build_edit_plan(job['footage'], job['music'], job['duration'],
                                                    job['output'], job['options'])
            plan = json.loads(plan_path.read_text(encoding='utf-8'))
            summary = (f"{count} shots from {plan['source_files_used']}/{plan['source_files_available']} "
                       f"source videos, {bpm:.0f} BPM")
            if use_ae:
                launch_after_effects(job['ae'], find_jsx())
                done = f'{summary}. After Effects is running the script; select:\n{plan_path}'
            else:
                target = plan_path.parent / 'Pondy_Reel.mp4'
                renderer.render(plan, target,
                                progress=lambda f: self.say(f'{summary}. Rendering {f:.0%}...'))
                done = f'{summary}.\nReel saved:\n{target}'
            self.say(done)
            self.after(0, messagebox.showinfo, 'Done', done)
        except Exception as e:
            self.say('Error: ' + str(e))
            self.after(0, messagebox.showerror, 'Could not generate reel', str(e))
        finally:
            self.after(0, self.button.state, ['!disabled'])


def find_jsx():
    for name in ('auto_edit.jsx', 'Pondy_Editor_Auto_Edit_AI_Improved.jsx'):
        for folder in (HERE / 'AFTER_EFFECTS', HERE):
            if (folder / name).is_file():
                return folder / name
    return HERE / 'AFTER_EFFECTS' / 'auto_edit.jsx'


def main():
    parser = argparse.ArgumentParser(description='Pondy reel editor. No arguments opens the window.')
    parser.add_argument('--footage'); parser.add_argument('--music')
    parser.add_argument('--output', default='output')
    parser.add_argument('--duration', type=int, default=30)
    parser.add_argument('--text', action='append', help='repeat for each title/caption')
    parser.add_argument('--grade'); parser.add_argument('--pace')
    parser.add_argument('--scale', type=float, default=1.0, help='0.5 gives a fast preview')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if not args.footage:
        App().mainloop()
        return
    if not args.music:
        parser.error('--music is required with --footage')
    plan_path, count, bpm = build_edit_plan(args.footage, args.music, args.duration, args.output,
                                            {'texts': args.text, 'grade': args.grade, 'pace': args.pace})
    print(f'{count} shots, {bpm:.1f} BPM, plan: {plan_path}')
    if not args.plan_only:
        print(renderer.render(plan_path, plan_path.parent / 'Pondy_Reel.mp4', scale=args.scale))


if __name__ == '__main__':
    main()
