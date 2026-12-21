---
name: shorts-captions
description: Write the YouTube Shorts publishing package (title options, description, hashtags, pinned comment) for a Math Sings short, i.e. a music-drawn graph video rendered from shorts/, using real stats from its note transcription, and log it in shorts/CAPTIONS.md. Use when asked for a caption, title, description, hashtags or "trending caption" for one of these shorts, or for any music-visualization short in this project.
---

# Captions for Math Sings shorts

The videos are pure visuals: glowing lines drawn by the music, **no text on
screen**. So the title and description do all the talking. Don't suggest
adding text overlays to the video unless the user asks.

## 1. Gather facts first (never invent them)

- Song, original artist or composer, and the clip (`start`/`end` in
  `mathsings.yml`, class name in `shorts/`).
- Stats, if the short uses a note tracker (`piano`, `basic_pitch`, `demucs`):
  ```python
  # run with .venv\Scripts\python from the repo root; uses the cached transcription
  import numpy as np
  from mathsings.transcribe import piano_notes      # or basic_pitch_notes
  names = "C C# D D# E F F# G G# A A# B".split()
  nm = lambda m: f"{names[int(m)%12]}{int(m)//12-1}"
  f = piano_notes("audio/<file>", START, END); t = f[:, 0]; dur = END - START
  peak = max(((t >= a) & (t < a + 1)).sum() for a in np.arange(0, dur, 0.25))
  print(len(f), "notes,", round(len(f) / dur, 1), "/s avg, peak", peak, "in 1 s,",
        nm(f[:, 2].min()), "to", nm(f[:, 2].max()))
  ```
  With `spectral`, `spectral_slow` or `crepe` there are no exact note counts:
  use descriptive hooks only ("the melody", "every part"), never a note count.

## 2. What to deliver

1. **5 title options**, then one recommended. Each:
   - at most ~60 characters, with the song name in the first ~40 (Shorts cut
     titles off);
   - a curiosity hook: what the music *looks like*, a real number, or a
     challenge ("watch the bass");
   - 0 to 2 emoji, no all-caps, no clickbait the video doesn't deliver.
2. **Description**: a 1-line hook, a 1-line "how it's made" (each line is a
   voice of the music, drawn live from the notes), the credit line, then the
   hashtags.
3. **Hashtags**: `#Shorts` plus 3 to 5 specific ones (song or artist, genre,
   `#musicvisualization`, `#math` or `#satisfying`). The first three show
   above the title, so put the strongest first. No hashtag stuffing.
4. **Pinned comment**: a question that invites replies ("Which song should
   the graph draw next?").

## 3. Rules

- **Credit the original** artist or composer in every description. Copyrighted
  audio may get a Content ID claim (the revenue goes to the rights holder);
  say so once when the track is copyrighted.
- **Numbers only from the data.** "Every note" only with a note tracker.
- **"Trending":** there's no live view of trends. Write strong evergreen
  hooks. If the user wants what is trending *right now*, search the web
  first and date what you found.
- **Log it:** append the chosen package to `shorts/CAPTIONS.md` (newest first)
  with the date, class name, clip and stats. Check that file first so titles
  don't repeat across shorts.

## Title patterns that fit this channel

- "<Song>, but every note draws a line" (note trackers only)
- "What <Song> looks like as a graph"
- "<Song> drawn by math 📈"
- "<number> notes in <seconds> seconds" (real counts only)
- "<Song>'s finale is pure chaos on a graph"
- "Watch the <bass / melody> in <Song>"
- "If <Song> were an equation…"
