---
name: math-sings
description: Create or edit vertical Math Sings music visualizations from songs and instrumentals. Use for Rain Harp, Ripple Pools, Cascade, Halo Harp, Pendulum Wave, Cymatic Sand, synchronized effect comparisons, and the original ManimGL pitch graphs.
---

# Math Sings

Use the supplied track or an existing local recording. Work from the project
root containing `mathsings/`, `mathsings.yml` and `custom_config.yml`.
In a standalone package, copy the contents of `scripts/kit/` into a fresh
writable project directory first. Keep existing projects and recordings intact.
The package excludes audio, model weights, the ManimGL checkout and render caches.

## Choose the visual

Honor a named style. For an open-ended instrumental, start with **Rain Harp**,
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

- For these six effects, read [Instrumental effects](references/effects.md).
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
