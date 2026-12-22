# Math Sings

## Open the studio

Open [MathSings.html](MathSings.html) directly in a modern desktop browser.
This one file contains the viewer, a synthesized demo, local analysis, ten
visual styles and four audio effects. No install, server or upload is needed.
Drop an audio file onto the page or use **Open audio**. Choose a look and
sound independently. **Bypass** compares against the source while playing.
Use the waveform to seek, the clip controls to trim or change tape speed,
and **Export** to save stereo WAV or record the canvas with sound.

The browser uses approximate spectral note detection and optional aligned
vocal audio. The Python renderers below provide model-based tracking, automatic
vocal separation and offline encoding. Saved studio presets contain settings
only. Keep the original audio. Browser recording runs in real time and its
available format and frame rate depend on browser support and hardware.

## Sound styles in Python

The default soundtrack preserves the recording with short fades. The motion,
harps and illusions commands accept `--sound`, `--mix` (0 to 1), `--bpm`
and `--wav`. Each processed render has the effect in its filename.

| Sound | Treatment |
|---|---|
| `dive` | Opens a filtered mono mix into wide stereo with alternating echoes driven by the tunnel depth. |
| `shimmer` | Adds a diffuse octave-up tail to the melody or isolated voice. |
| `slice` | Repeats short fragments every fourth beat. With a vocal stem, only the singer is chopped. |
| `glass` | Adds tuned, stereo bell tones at the transcribed strikes. Available in motion and harps. |

```powershell
.venv\Scripts\python -m mathsings.motion --style rain --sound glass --mix .8 --wav
.venv\Scripts\python -m mathsings.illusions --source JingleBells --vocals --style choir --sound slice --bpm 104
.venv\Scripts\python -m mathsings.illusions --audio "audio/song.wav" --style iris --sound shimmer
```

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
.agent/skills/math-sings/    Math Sings skill with graph and motion workflows
.claude/skills/math-sings/   matching Claude Code skill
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

## Instrumental motion studies

Three text-free vertical shorts use the same transcribed notes. By default they
play 19.6 seconds of the local *Idea 10* piano cover from 59.6 seconds in.
The stereo music has short fades at the edges and no added sound effects.

| Style | What to watch |
|---|---|
| `rain` | Falling lights hit three vibrating strings. Gold is treble, pink is the middle register, and blue is bass. Higher notes within each register land farther right. Chords create simultaneous splashes. |
| `pendulum` | A wave of 21 glass bobs swings continuously. Each note kicks the corresponding bob and lights its neighbors. High notes have shorter threads. |
| `sand` | The bass changes the number of petals, the melody changes their spacing, and each attack sends a pulse through 30,500 grains. |

Install the motion dependencies in the project environment. For uncached tracks
also set up the selected note tracker as described above or under Note trackers.

```
.venv\Scripts\python -m pip install -e .[motion]
.venv\Scripts\python -m mathsings.motion --preview
.venv\Scripts\python -m mathsings.motion
.venv\Scripts\python -m mathsings.motion --style rain --source NuvoleBianche --offset 3 --duration 15
```

The full run writes `renders/Idea10_Rain.mp4`, `Idea10_Pendulum.mp4` and
`Idea10_Sand.mp4` at 1080 × 1920, 60 fps, plus `Idea10_Motion.mp4` with
all three side by side. Preview shorts are 540 × 960, 30 fps and have the
`_preview` suffix. Repeating a style for the same source replaces that output.

Set the defaults under `motion` in `mathsings.yml`. Pick a source short with
its own `audio` and `piano` or `basic_pitch` tracker. The offset is relative to
the short's start. The renderer reuses the original transcription window and
rounds strikes to video frames. Each excerpt maps its own pitch range to the
available strings and bobs.

The motion models are stylized. The pendulums use evenly spaced frequencies
inspired by [Harvard's pendulum wave demonstration](https://www.youtube.com/watch?v=yVkdfJ9PkRQ).
The sand moves toward quiet lines in a changing mathematical field inspired
by [Chladni plates](https://sciencedemonstrations.fas.harvard.edu/presentations/chladni-plates).

### Rain Harp variations

These three styles share Rain Harp's pitch mapping and note timing. The same
`motion` settings, source selection and preview options apply.

| Style | What to watch |
|---|---|
| `pools` | Reflections meet the drops at impact. Each note sends three expanding ripples across its pool. |
| `cascade` | Marbles bounce down glass steps. Each step reaches the marble on its note, with separate marbles for simultaneous pitches. |
| `halo` | Treble falls onto the upper arc and bass rises into the lower arc. The middle register lands on a vibrating string across the diameter. |

```
.venv\Scripts\python -m mathsings.harps --preview
.venv\Scripts\python -m mathsings.harps
.venv\Scripts\python -m mathsings.harps --style pools --source NuvoleBianche --duration 15
```

The default full run writes `Idea10_Pools.mp4`, `Idea10_Cascade.mp4`,
`Idea10_Halo.mp4` and the synchronized comparison `Idea10_Harps.mp4` in
`renders/`. The original Rain Harp remains available with
`python -m mathsings.motion --style rain`.

## Optical illusions for vocals and instrumentals

Three repeating patterns respond to the music without any bouncing objects.
**Tunnel** twists nested squares into a continuous zoom. **Iris** uses two
families of overlapping petals to make a moving aperture. **Choir** carries
each sung phrase outward through mirrored contour lines.

```powershell
.venv\Scripts\python -m mathsings.illusions --source Idea10
.venv\Scripts\python -m mathsings.illusions --source JingleBells --vocals
.venv\Scripts\python -m mathsings.illusions --audio "audio/song.mp3" --vocals --style choir --preview
```

The default run makes three vertical clips and a synchronized comparison,
each 10.4 seconds long. Add `--duration` and `--offset` in seconds to select
another excerpt. These renderers analyze the soundtrack directly. Use the
motion dependencies, plus PyTorch and Demucs for automatic vocal separation.
An aligned, isolated vocal file can be supplied with `--voice-stem` instead.
The exported soundtrack retains the original mix with short edge fades.
See the [pattern guide](.agent/skills/math-sings/references/illusions.md)
for setup, timing and output details.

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
trade-offs are in the [model gallery](.claude/skills/math-sings/references/graphs.md#model-gallery-choosing-a-tracker).

The [Math Sings skill](.agent/skills/math-sings/SKILL.md) links to the
[effects guide](.agent/skills/math-sings/references/effects.md) and the
[pitch graph and tracker guide](.agent/skills/math-sings/references/graphs.md).
Run `.venv\Scripts\python tools/package_skill.py` to rebuild
`dist/math-sings.zip`. The archive includes a copy of the renderer kit
and settings under `math-sings/scripts/kit/`. Supply the recording, dependencies
and any model weights separately.
