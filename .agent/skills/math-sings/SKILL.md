---
name: math-sings
description: Make a "Math Sings" vertical short of a song, theme or BGM, which is solid pen balls (no glow) in the center column of a black canvas, one per voice of the music (tune, inner parts, bass), each drawing its own straight-line chalk graph in its own color gradient that fades out behind, with bloom and sparkles and breaks when that voice goes quiet, rendered with ManimGL and the mathsings kit in this project, with all settings in mathsings.yml. Use when asked for a new Math Sings short, a music-drawn graph video, or changes to one in shorts/.
---

# Math Sings shorts

The whole video is one thing: on a black canvas, pen balls sit on the
vertical center line and draw the music as it plays. The balls are plain solid
dots in the voice's color: **no glow or halo on them** (the lines keep their
bloom). Each **voice** gets its
own pen and color gradient: the tune on top, the inner parts, and the bass. A
pen sits at the height of its pitch on one shared scale, so higher parts are
drawn higher. The drawing slides left behind the pens.

Each line is made of **straight** segments (one flat level per note, straight
ramps between notes, only the corners softened). It starts dark at its pen,
turns light as it ages and fades out toward the left edge, and breaks when its
voice goes quiet. When only one note sounds, there is one line. Sparkles in a
pen's colors pop off it, with a burst and a short pop of the ball on each
note it strikes. The balls do not pulse otherwise: they swell a little with
loudness and fade out when silent.

The aim is looks first, accuracy second. **Nothing else goes on screen:** no
title, text, equations or axes. Don't add any of these unless the user asks.

With `voices: 1` there is a single warm line for the highest note, and the
view follows its pen so the pen stays at the dead center.

## Setup (once per machine)

Run from the project root (`D:\Absolute_Cinema\math_sings`). ManimGL reads
`custom_config.yml` (1080x1920, black, 60 fps) from the current directory.

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ./manim -r manim/requirements.txt   # upstream setup.cfg omits `av`
.venv\Scripts\python -m pip install -e .                                   # the mathsings kit
```

FFmpeg must be on PATH.

For solo piano (`tracker = "piano"`, exact notes), also:
```
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python -m pip install -e .[piano]
curl -L -o models/piano_note_F1_0.9677.pth "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
```
(~170 MB checkpoint, ByteDance piano transcription.) The first render of a
song transcribes it on CPU (~1 min per 2 min of audio) and caches the notes in
`renders/_cache`.

## Making a short

1. **Audio.** The user provides the track. Put it in `./audio/`. Never
   download copyrighted music, even when asked to. Say so and ask for their
   copy.
2. **Write `shorts/<slug>.py`**, just the class (settings live in the config):
   ```python
   from mathsings import FrequencyShort

   class SongName(FrequencyShort):
       pass
   ```
3. **Add its settings to `mathsings.yml`** (project root) under `shorts:`,
   keyed by the class name. Anything not given comes from `defaults:` in the
   same file:
   ```yaml
   shorts:
     SongName:
       audio: song.mp3      # in ./audio
       start: 4.5           # trim dead air before the first note...
       end: 151.0           # ...and after the last. Whole songs are fine.
       voices: 3            # 1 for a single melody line
       tracker: piano       # solo piano: exact notes. Leave out for other music.
   ```
   For piano music always use `tracker: piano`: the spectral tracker blurs
   fast runs (it can't follow notes under ~80 ms) and misses notes in dense
   chords. For fast pieces also scroll faster (`seconds_visible: 1.5`) and make
   moves snappy (`glide: 0.02`, `corner: 0.006`), as RushE does.
4. **Preview** a 30–40 s stretch first (set `end` temporarily in the config): `.venv\Scripts\manimgl shorts/<slug>.py SongName -w -r 540x960 --fps 30`
5. **Look at frames.** Pull 4–6 frames, tile them and read the image:
   ```
   ffmpeg -v error -y -ss 5 -i renders/SongName.mp4 -frames:v 1 f0.png   (repeat per time)
   ffmpeg -v error -y -i f0.png -i f1.png -i f2.png -i f3.png -filter_complex hstack=4 strip.png
   ```
   Check that each voice keeps its color along a part, notes are straight with
   rounded corners, gaps appear only where a part is quiet, and lines stay in
   the frame.
6. **Final:** `.venv\Scripts\manimgl shorts/<slug>.py SongName -w` (1080x1920,
   60 fps, audio muxed in; about 1 min of render per minute of song). Never
   pass `--hd`/`--uhd`/`-l`/`-m`: those switch to landscape.

## Model gallery (choosing a `tracker`)

All six are installed and set with `tracker:` in `mathsings.yml`. Pick by what
the music is; when unsure, render variants and let the user choose (as
`shorts/interstellar.py` does: one subclass per tracker, each with a one-line
`shorts:` entry that inherits the rest).

| `tracker` | Model | Best for | Gives | Trade-offs |
|---|---|---|---|---|
| `spectral` (default) | built-in harmonic analysis | anything, quick | up to 4 voices, approximate | blurs notes under ~80 ms, misses notes in dense chords, occasional wrong jumps |
| `spectral_slow` | built-in, 8192-sample window | slow, sustained music | finer pitch on held chords | still approximate; slower to react to fast notes |
| `piano` | ByteDance piano transcription | **solo piano only** (Rush E) | exact notes, onsets ~10 ms | wrong for other instruments; 170 MB checkpoint in models/ |
| `basic_pitch` | Spotify Basic Pitch (ONNX) | any instrument: organ, strings, synth, voice | exact-note list, like `piano` | less exact than `piano` on piano; dense orchestral textures add or miss notes |
| `demucs` | Demucs htdemucs stems + Basic Pitch per stem | busy mixes with a clear bass part | top voices from other+vocals, bottom voice from the bass stem | slowest: a few CPU minutes per song (cached); ~80 MB model in the torch cache |
| `crepe` | CREPE (torchcrepe, full) | one lead: vocals, solo violin, lead synth | one very precise line (use `voices: 1`) | single line only (most prominent pitch); `pitch_options: {periodicity: 0.5}` sets how sure it must be |

Every model's result is cached in `renders/_cache`, so only the first render
of a clip pays for it.

Install notes (all CPU):
- torch: `pip install --index-url https://download.pytorch.org/whl/cpu torch`
- `pip install -e .[models]` (piano model package, demucs, torchcrepe,
  onnxruntime, pretty_midi, mir_eval, resampy) and then
  `pip install --no-deps basic-pitch` (its pinned old numpy can't build on
  Python 3.12; the ONNX model needs only the packages above).
- The piano checkpoint is a separate download (see Setup). Demucs fetches its
  weights on first use. CREPE and Basic Pitch weights ship inside their packages.

## Tuning (mathsings.yml)

Every setting lives in `mathsings.yml`, documented inline: `defaults:` for all
shorts, `shorts: <ClassName>:` for one (wins). Order, last wins: built-in
values in `FrequencyShort`, `defaults`, the short's class body, its `shorts:`
entry. A misspelled name stops the render with the list of valid names. Video
size, fps and folders stay in `custom_config.yml` (ManimGL's own).

| Want | Set |
|---|---|
| More or fewer lines at once | `voices` (default 3, up to 4 colors in the palette; 1 = top note only) |
| Exact notes (solo piano) | `tracker: piano` (default spectral: any music, approximate); see the model gallery |
| Fast passages too cramped | lower `seconds_visible` (Rush E: 1.5), lower `glide` / `corner` |
| Fewer, surer lines (no faint ghost notes) | raise `pitch_options["ratio"]` (default 0.3: strength vs the frame's strongest note) |
| Pitch range searched | `pitch_options` `fmin` / `fmax` (default 65 / 2100 Hz) |
| Sharper / rounder corners | `corner` (s of rounding, default 0.02; 0 = sharp) |
| Steeper / lazier ramps between notes | `glide` (s, default 0.07) |
| Fewer breaks in the lines | raise `bridge` (s of silence ignored, default 0.25) or lower `quiet` (default 0.06) |
| Faster or slower scroll | `seconds_visible` (left edge to pens, default 3.0) |
| Taller or flatter | `height` (units; default 6.4 for voices, 3.6 for one), `min_range` (semitones that fill it; default 24 / 12) |
| Colors | `palette`: per voice `{line: [colors, just drawn → old], pen: ball color}`, top voice first |
| How much of the trail fades | `fade` (share of the trail, oldest end; default 0.5) |
| Thicker chalk | `line_width` (default 6) |
| Glow | `bloom` (default 1, 0 = off) |
| Sparkles | `sparkle` (default 1, 0 = off, 2 = double), `burst` (per strike, default 6), `sparkle_size` (default 1), `sparkle_glow` (default 0 = crisp points), `seed` for a different pattern |
| Ball size | `pen_size` (default 1) |
| Start a clip mid-song softly | `fade_in` (s over which picture and sound fade up from black; default 0; ~2.5 s) |
| End a clip mid-song softly | `fade_out` (s over which picture and sound fade to black; default 0). Give it time: about 8 s, never a quick 3-4 s cut |
| Single line: melody vs bass | with `voices: 1`, `pitch_options: {fmin: 247, fmax: 2000}` keeps it on the right hand |

## Hand-written melody (no audio)

```python
class Motif(FrequencyShort):
    bpm = 90
    notes = [(0, 1, "A4"), (1, 1, "E5"), (2, 1, "A4"), (3, 1, "E5"),   # (start_beat, beats, note)
             (5, 2, "C5")]                                              # beat 4 is a rest: a break
```
Renders silent, as one line.

## How it works (for changes)

- `mathsings/transcribe.py`: `piano_notes`, `basic_pitch_notes`, `demucs_stems`
  / `demucs_notes`, `crepe_pitch`, all cached in `renders/_cache`.
  `piano_notes` runs the ByteDance piano model
  (16 kHz, CPU) and returns `[onset, offset, midi, velocity]` rows, cached
  per file/clip. Measured on Rush E: notes sit on the spectrogram's pitch
  lines, and onsets agree with audio attacks within one 60 fps frame.
- `PitchTrack.voices_from_notes` deals exact notes to voices at 120 frames/s:
  the highest note always gets a voice, then the most recently struck and
  loudest. Each voice's `onsets` are its own strikes, and the pen flashes and
  bursts sparkles on each. `Contour.voices_from_notes` keeps every note (no
  merging, no despike). Lines hold a note through short silences until the
  next strike, so every move starts exactly on a strike.
- `mathsings/pitch.py`:
  - `PitchTrack.voices_from_audio` (several voices). Each frame it builds a
    semitone spectrum from true spectral peaks only, so window spill in the
    bass isn't read as extra notes. It then repeats a three-step pick:
    - score every pitch by its weighted, sqrt-compressed harmonics and take
      the best;
    - remove that note's partials down to the lower of their neighbouring
      partials (a partial standing above belongs to another note at the same
      frequency, and stays);
    - search again on what is left.
  - A candidate whose own fundamental was mostly (>60%) used up is an
    overtone: skip it.
  - `_assign_voices`:
    - keeps the highest note plus the strongest others;
    - ties notes to voices by closeness to where each voice was;
    - a voice silent for over 1.5 s returns toward its usual register;
    - voices never cross.
  - `PitchTrack.from_audio(follow="top")` is the single-line tracker.
- `mathsings/contour.py`: `Contour` decides where a line is "playing" by
  level, bridges short gaps, and cuts phrases into notes. It merges tiny notes,
  levels lone short spikes, builds a polyline (flat notes with straight ramps),
  then rounds only the corners. `Contour.voices_from_audio` puts all voices on
  one shared scale. `note_starts` drives the sparkle bursts.
- `mathsings/chalk.py`:
  - `Gradient`.
  - `ChalkLine`: core and halo strokes, `GlowDots` bead bloom, round caps, and
    per-point color and opacity by age.
  - `Pen`: one solid `DotCloud` ball, no glow. Quick to light, slower to
    fade, a short pop on each strike, no pulse.
  - `Sparkles`: one seeded particle system for all pens: crisp small points
    (no glow unless `sparkle_glow`), brightness twinkle, short lives, in the
    bright end of each voice's colors.
- `mathsings/config.py`: `apply_config` runs in `FrequencyShort.setup()`: it
  reads `mathsings.yml`, rejects unknown names, converts `palette`, and
  checks `tracker` and `voices`.
- `mathsings/scene.py`: `FrequencyShort` has one updater per frame that draws
  every voice's line, pen and sparkles. Pens sit at x = 0. With one voice the
  view is offset by `-pen(t)`, so the pen stays at the dead center. Don't name
  a scene attribute `window`: ManimGL's `Scene` uses it.
