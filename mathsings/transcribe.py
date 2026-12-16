"""Exact notes from a piano recording, with a trained transcription model.

Uses ByteDance's high-resolution piano transcription (Kong et al., 2020): a
neural network that reads the audio and returns every note's pitch, start,
end and velocity, with onsets accurate to about 10 ms. Results are cached in
renders/_cache, so only the first render of a song pays for it (about a
minute per few minutes of audio, on CPU).

Needs: pip install torch piano_transcription_inference audioread, plus the
checkpoint in models/ (see the math-sings skill for the download).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mathsings.pitch import load_mono

CHECKPOINT = Path("models", "piano_note_F1_0.9677.pth")
CACHE = Path("renders", "_cache")
MODEL_RATE = 16000


def piano_notes(path: str, start: float = 0.0, end: float | None = None) -> np.ndarray:
    """(n, 4) array of [onset s, offset s, midi note, velocity 0..127], sorted by
    onset, with times relative to `start`."""
    src = Path(path)
    key = hashlib.sha1(f"{src.resolve()}|{src.stat().st_mtime}|{start}|{end}".encode()).hexdigest()[:12]
    cached = CACHE / f"{src.stem}_{key}_notes.npy"
    if cached.exists():
        return np.load(cached)

    import librosa
    import torch
    from piano_transcription_inference import PianoTranscription

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Piano model checkpoint missing: {CHECKPOINT} (see the math-sings skill)")
    x, sr = load_mono(path, start, end)
    audio = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=MODEL_RATE)
    model = PianoTranscription(device=torch.device("cpu"), checkpoint_path=str(CHECKPOINT))
    events = model.transcribe(audio, None)["est_note_events"]
    notes = np.array([[e["onset_time"], e["offset_time"], e["midi_note"], e["velocity"]]
                      for e in events], dtype=float).reshape(-1, 4)
    notes = notes[np.argsort(notes[:, 0], kind="stable")]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cached, notes)
    return notes


__all__ = ["piano_notes"]
