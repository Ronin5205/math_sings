# Instrumental effects

Run commands from the Math Sings project root. Examples use the Windows
project interpreter. Use the equivalent virtual environment on other systems.
The motion renderers use PyAV and share the transcription cache with graphs.
There is no need to create a scene in `shorts/` or run ManimGL.

## Pick a passage

Read `motion` and `shorts` in `mathsings.yml`. Reuse a complete source entry
when possible. For another track, put the supplied file under `audio/` and
add an entry like this under the existing `shorts` mapping.

```yaml
shorts:
  MyPiano:
    audio: piano.wav
    start: 10.0
    end: 40.0
    tracker: piano
```

- Use `piano` for solo piano and `basic_pitch` for other pitched instruments
  or layered arrangements. These are the two supported trackers. A source
  must directly define its audio and tracker. Graph subclass inheritance,
  voice limits, palettes and graph fades do not apply.
- `--offset` is in seconds from the source start. For the example, offset 3
  and duration 12 render seconds 13 through 25 of the recording. Keep the
  excerpt inside the recording and configured window. Choose a passage with
  audible attacks and a natural ending. Leave a short lead-in for the first
  falling note when the music permits.
- `motion.source`, `motion.offset`, `motion.duration` and `motion.seed` set
  defaults. Prefer flags for one-off cuts. For an existing transcription,
  keep the source path and original start/end unchanged so the cache is reused.
  The bundled configuration uses `Idea10` as an example. Supply your own
  audio and source when that recording is absent.

## Render

```powershell
.venv\Scripts\python -m mathsings.motion --style rain --source MyPiano --offset 3 --duration 12 --preview
.venv\Scripts\python -m mathsings.harps --style pools --source MyPiano --offset 3 --duration 12
```

Use the module and style from the effect table in SKILL.md. Remove
`--preview` for the final encode. Omit `--style` or use `--style all` for
one full trio and a synchronized comparison with a single stereo mix.

| Module | Left to right | Comparison |
|---|---|---|
| `mathsings.motion` | Rain Harp, Pendulum Wave, Cymatic Sand | `renders/MyPiano_Motion.mp4` |
| `mathsings.harps` | Ripple Pools, Cascade, Halo Harp | `renders/MyPiano_Harps.mp4` |

For all six, run both modules with identical source, offset and duration.
Individual files end in `_Rain`, `_Pendulum`, `_Sand`, `_Pools`, `_Cascade`
or `_Halo` before `.mp4`. Previews add `_preview` and use 540 × 960 at
30 fps. Comparisons are 1620 × 960. Preserve an earlier cut under a different
name before rendering another with the same source, style and preview mode.
Sound effects add a suffix before the preview marker, for example
`MyPiano_Rain_Glass_preview.mp4`. A new mix level with the same effect
replaces the previous mix.

## Check and tune

- Inspect the first contact, a chord, a fast run and the ending. Compare
  the same timestamps across styles. Check that the stereo mix and video
  start together and their durations agree within a frame. Use PyAV to
  decode the MP4 if FFmpeg command-line tools are unavailable.
- The renderer rounds detected attacks to the nearest video frame. A
  transcription can miss notes. Inspect the cached onsets and source
  window before changing physics to fix a timing problem.
- `mathsings/motion.py` contains score preparation, register mapping,
  string vibration, pendulums, grains and comparison encoding.
  `mathsings/harps.py` contains pools, steps and curved strings.
  `mathsings/light.py` draws the glow. When changing a flight path,
  keep contact on the scheduled frame and account for residual string motion.
  Render sand chronologically because its particles retain state.

## Dependencies for a fresh environment

Use the project's existing environment when available. For motion alone,
Python 3.10+ can run the modules from the project root with these packages.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "av>=19.1" numpy numba pillow pyyaml scipy soundfile
```

For uncached transcriptions, install FFmpeg on PATH and the tracker packages.
For piano, install CPU PyTorch, `piano_transcription_inference`, `librosa`,
`audioread` and `pydub`. Place the piano checkpoint at
`models/piano_note_F1_0.9677.pth` using the checkpoint link in
[Chalk graphs](graphs.md#setup-once-per-machine).
For Basic Pitch, use `pydub`, `librosa`, `onnxruntime`, `pretty_midi`,
`mir_eval` and `resampy`, then install `basic-pitch` with `--no-deps`
in the tested Python 3.12 environment. Use SoundFile-readable input such as
WAV, FLAC or a supported MP3. Extract audio from video before rendering.
