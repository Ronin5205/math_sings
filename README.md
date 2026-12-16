# Math Sings

Vertical shorts (1080x1920, 60 fps) where music draws itself on a black
canvas. Each voice of the music (the tune on top, inner parts, the bass) gets a
solid pen ball in the center column and its own color gradient. Each line is
made of straight segments that fade out behind, with bloom and crisp sparkles,
and breaks when its voice goes quiet. Made with
[ManimGL](https://github.com/3b1b/manim).

```
mathsings/          the kit: pitch.py (analysis), transcribe.py (piano model),
                    contour.py (shape), chalk.py (look), config.py, scene.py
shorts/             one file per short (just the class; settings are in mathsings.yml)
mathsings.yml       every short's settings: `defaults` + one block per short
custom_config.yml   ManimGL: 1080x1920, black, 60 fps, output folders
manim/              ManimGL clone (3b1b/manim), set up locally (not in the repo)
audio/              soundtracks you supply (not in the repo)
models/             piano transcription checkpoint (downloaded, not in the repo)
renders/            output videos and caches (not in the repo)
.claude/skills/math-sings/   the Claude Code skill: workflow and tuning
```

## Setup

Python 3.10+ and FFmpeg on PATH. From the repo folder (Windows paths shown):

```
git clone <this repo> math_sings
cd math_sings
git clone https://github.com/3b1b/manim.git manim    # ManimGL; tested at commit fafa083
python -m venv .venv
.venv\Scripts\python -m pip install -e ./manim -r manim/requirements.txt   # upstream setup.cfg omits `av`
.venv\Scripts\python -m pip install -e .
```

For solo piano shorts (`tracker: piano`, exact notes from ByteDance's piano
transcription model):

```
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python -m pip install -e .[piano]
curl -L -o models/piano_note_F1_0.9677.pth "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
```

## Making a short

1. Put the track in `audio/` (bring your own copy; audio is never committed).
2. Add `shorts/<slug>.py` with an empty class, e.g. `class SongName(FrequencyShort): pass`.
3. Add a `SongName:` block under `shorts:` in `mathsings.yml` (audio file,
   start/end, tracker, and any look settings; everything is documented there).
4. Render from the repo folder:

```
.venv\Scripts\manimgl shorts/rush_e.py RushE -w -r 540x960 --fps 30   # quick preview
.venv\Scripts\manimgl shorts/rush_e.py RushE -w                       # final, renders/RushE.mp4
```

## Note trackers

| `tracker` | Use for |
|---|---|
| `spectral` (default) | any music, built-in, approximate |
| `spectral_slow` | slow sustained music, built-in |
| `piano` | solo piano: exact notes (ByteDance model) |
| `basic_pitch` | any instrument: notes (Spotify Basic Pitch) |
| `demucs` | busy mixes: split stems, then Basic Pitch per stem |
| `crepe` | one precise lead line (use `voices: 1`) |

For the model trackers: install torch (CPU index, above), then
`pip install -e .[models]` and `pip install --no-deps basic-pitch`. Details and
trade-offs: the model gallery in `.claude/skills/math-sings/SKILL.md`.

The full workflow, tuning table and internals are in
`.claude/skills/math-sings/SKILL.md`.
