---
name: math-sings
description: Create or edit vertical Math Sings visualizations for instrumentals and vocals. Use for the offline HTML studio, sound effects, optical illusions, Rain Harp, synchronized comparisons and ManimGL pitch graphs.
---

# Math Sings

Use the supplied track or an existing local recording. Work from the project
root containing `mathsings/`, `mathsings.yml` and `custom_config.yml`.
In a standalone package, copy the contents of `scripts/kit/` into a fresh
writable project directory first. Keep existing projects and recordings intact.
The package excludes audio, model weights, the ManimGL checkout and render caches.

## Interactive studio and sound

For live adjustment, open `MathSings.html` from the project root or the
packaged `scripts/kit/` directory. The file includes its own demo, analysis,
ten styles, effects, clip settings, preset JSON, WAV export and real-time
video recording. The browser estimates pitches and accepts an aligned
vocal file. Use the Python workflow for automatic vocal separation or
model-based transcription. Browser versions approximate the offline effects.

In `motion`, `harps` and `illusions`, keep `--sound original` unless a sound
change is requested. Try `--sound dive` for moving filters and stereo echoes,
`--sound shimmer` for octave-up reverb or `--sound slice` for rhythmic cuts.
Slice with `--vocals` in illusions repeats the singer over a steady backing.
For transcribed motion or harps, `--sound glass` adds tuned hits.
Set `--mix` from 0 to 1, override tempo with `--bpm`, and use `--wav` to
save a stereo mix beside the video. Check for clipping and sync at each cut.

## Choose the visual

Honor a named style. For songs with vocals, try **Choir** with the vocal
stem. For optical illusions or repeating geometry, compare **Tunnel**,
**Iris** and **Choir**. For an open-ended instrumental, start with **Rain Harp**,
the user's favorite. For "more like Rain Harp", compare **Ripple Pools**,
**Cascade** and **Halo Harp** on the same passage. Preserve the moment when
an approaching light hits its target in time with a note.

| Effect | What the viewer sees | Module | Style |
|---|---|---|---|
| Rain Harp | Falling lights strike three vibrating strings and scatter sparks | `motion` | `rain` |
| Ripple Pools | Drops meet their reflections and send waves across three pools | `harps` | `pools` |
| Cascade | Marbles bounce down glass steps, splitting into separate paths for chords | `harps` | `cascade` |
| Halo Harp | Treble falls, bass rises and the middle notes strike across a circle | `harps` | `halo` |
| Pendulum Wave | Notes kick swinging glass bobs and light up neighboring pitches | `motion` | `pendulum` |
| Cymatic Sand | Bass reshapes a flower of grains while treble changes the petal spacing | `motion` | `sand` |
| Tunnel | Nested squares twist into a moving passage | `illusions` | `tunnel` |
| Iris | Interwoven petals surround a breathing aperture | `illusions` | `iris` |
| Choir | Each phrase opens mirrored folds and travels along their contours | `illusions` | `choir` |

- For the three patterns, vocal separation or a supplied vocal stem,
  follow [Optical illusions and vocals](references/illusions.md).
- For the six note effects, read [Instrumental effects](references/effects.md).
  Use the existing renderers. They accept a configured source directly.
- For centered pens, chalk trails, pitch graphs or a `FrequencyShort` scene,
  follow [Chalk graphs](references/graphs.md). Its pen, layout and tracker
  rules apply to the graph workflow only.

## Deliver

Keep the default black canvas and text-free framing unless the user requests
a different look. Inspect a preview for timing, framing, chord clarity and
quiet passages. For final shorts use the house 1080 × 1920 at 60 fps unless
asked otherwise. Check the exported audio and duration. Show a representative
frame or animation and link the playable video with sound. When comparing
effects, identify the order and link the individual renders.
