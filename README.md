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

## Bounce

A 22.83-second Short with a color-cycling ball, a six-dot trail and a
flexible rim. Gravity acts between contacts. Each hit reflects the ball,
adds speed and sends two ripples along the ring. At each hit, 11 bars follow
the bass, melody and drums for 0.68 seconds. Each bar is 16 pixels wide.
The renderer uses the full-track Demucs stems
from the project cache when available and frequency bands otherwise.
The first strike lands at 1.383 seconds, on the music drop.

```
.venv\Scripts\python mathsings/bounce.py --preview
.venv\Scripts\python mathsings/bounce.py
.venv\Scripts\python mathsings/bounce.py --multiply
```

The second command writes `renders/Bounce.mp4` at the house resolution and
frame rate. The last command renders the earlier multiplying version to
`renders/Bounce_multiply.mp4`. This renderer uses PyAV 19.1, Pillow, NumPy,
SciPy, SoundFile and PyYAML.

Under `shorts.Bounce` in `mathsings.yml`, adjust `boost` to change the speed
gained on each rebound. The boost tapers off near `speed_limit`. Set
`impact_level` to 0 to remove the knock. Use `voice_level` to set the volume
of the layered musical attack behind it. For the multiplying version,
`final_count` controls how many balls appear by the last frame.

Leave at least 22.84 seconds of audio after `start`. Lower `cutoff_hz` for a
more muffled sound. Set `covered_gain` for its level and `clear_seconds` for
the time from contact to full cover. Each burst lasts 0.60 seconds,
including a 140 ms fade back. The fast hits overlap to keep the music
clear through the finish. The multiplying version uses one second.

### Jingle Bells

The two 1080 × 1920, 60 fps versions use the audio from the local lyrics
MP4. Both start at 67.884 seconds, two beats before the final chorus.
The track stays at 104 BPM. Each contact lands on the nearest video frame
to the chosen beat or half-beat. The 0.68-second bursts overlap as the
contacts get closer.

```
.venv\Scripts\python mathsings/jingle.py
.venv\Scripts\python mathsings/jingle.py --multiply
```

- `renders/JingleBells_Speeding.mp4` uses reflected arcs with the launch
  speed calculated for the next scheduled contact. It moves from every
  second beat to every beat, then to half-beats.
- `renders/JingleBells_Duplicating.mp4` uses a slowing simulation clock and
  schedules 36 splits. Each pair of outgoing arcs is chosen to avoid the
  other balls. The last frame contains 37 balls.

The beat grid in `mathsings/jingle.py` is arranged specifically for this
recording and the settings in `shorts.JingleBells` in `mathsings.yml`.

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
