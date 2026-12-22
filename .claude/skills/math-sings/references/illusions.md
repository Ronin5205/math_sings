# Optical illusions and vocals

Use these patterns for repeating geometry, optical illusions or a song with
vocals. Start with Choir for a singer, Iris for sustained melodies and Tunnel
for a strong beat. All three work with either a full mix or a vocal stem.
They use continuous audio features and do not require a note tracker.

## Run from the project root

Use the motion dependencies in [Instrumental effects](effects.md#dependencies-for-a-fresh-environment).
The module reads audio directly through PyAV, including audio in MP4 files.

```powershell
.venv\Scripts\python -m mathsings.illusions --source Idea10
.venv\Scripts\python -m mathsings.illusions --source JingleBells --vocals
.venv\Scripts\python -m mathsings.illusions --audio "audio/song.mp3" --vocals --style choir --offset 20 --duration 12 --preview
.venv\Scripts\python -m mathsings.illusions --audio "audio/mix.wav" --voice-stem "audio/vocal.wav" --style iris
```

- `--source` selects a short with its own audio in `mathsings.yml`. It defaults
  to `motion.source`. `--offset` counts from that short's start. With a direct
  `--audio` path, it counts from the beginning of the file. The default cut
  is 10.4 seconds at offset zero.
- Without vocal flags the midrange and treble follow the full recording.
  For a song with a singer, use `--vocals` to estimate a separate voice with
  HTDemucs. This needs PyTorch and Demucs, and may download model weights
  on the first run. The extracted voice is cached under `renders/_cache`.
  Keep that cache local. If separation is unavailable, use a supplied stem
  or explain that a full-mix render will also respond to instruments.
- `--voice-stem` expects the isolated vocal on the same timeline and at the
  same mix level as the full recording. Both files are cropped identically.
  The renderer subtracts the voice to analyze the backing. Playback keeps
  the stereo mix with short fades unless a sound effect is enabled.
- Use `--preview` for 540 × 960 at 30 fps and omit it for house resolution.
  The three individual outputs end in `_Tunnel.mp4`, `_Iris.mp4` and
  `_Choir.mp4`. Without `--style`, the module also renders `_Illusions.mp4`
  with those styles in that order. Preview names add `_preview`.
  Another render with the same name and style replaces the current cut.
- Inspect a sustained phrase, a breath and a beat. Choir's center should
  open with the singing and the outer lines should echo it. Iris changes
  its aperture with the lead. Tunnel varies its corner rounding with the
  lead and advances with the backing. Maintain continuous movement when
  tuning the patterns in `mathsings/illusions.py`.
