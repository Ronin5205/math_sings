"""Notes and pitch from trained models (see the model gallery in the skill).

    piano_notes        ByteDance piano transcription: exact notes, solo piano only
    basic_pitch_notes  Spotify Basic Pitch: notes from any instrument
    demucs_stems       Demucs: split a mix into drums / bass / other / vocals
    crepe_pitch        CREPE: one precise pitch line (the most prominent)

Note lists are (n, 4) arrays of [onset s, offset s, midi note, velocity 0..127],
sorted by onset, with times relative to the clip `start`. Every result is cached
in renders/_cache (keyed by file, its mtime and the clip), so only the first
render of a song pays for the model.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mathsings.pitch import load_mono

CHECKPOINT = Path("models", "piano_note_F1_0.9677.pth")
CACHE = Path("renders", "_cache")


def _key(path: str, start: float, end: float | None, what: str, ext: str) -> Path:
    """Cache file for one result. The extension is appended, not set with
    with_suffix: a truncated name such as "..._(mp3.p" holds a dot of its own."""
    src = Path(path)
    h = hashlib.sha1(f"{src.resolve()}|{src.stat().st_mtime}|{start}|{end}".encode()).hexdigest()[:12]
    return CACHE / f"{src.stem[:40]}_{h}_{what}{ext}"


def _cached(path, start, end, what, compute):
    out = _key(path, start, end, what, ".npy")
    if out.exists():
        return np.load(out)
    result = np.asarray(compute())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, result)
    return result


def _clip_wav(path: str, start: float, end: float | None, what: str = "clip",
              x: np.ndarray | None = None, sr: int | None = None) -> Path:
    """The clip (or given samples) as a wav file in the cache, for models that read files."""
    import soundfile as sf

    out = _key(path, start, end, what, ".wav")
    if not out.exists():
        if x is None:
            x, sr = load_mono(path, start, end)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, np.asarray(x, np.float32).T if np.ndim(x) == 2 else x, sr)
    return out


def _sorted_notes(rows) -> np.ndarray:
    notes = np.array(rows, dtype=float).reshape(-1, 4)
    return notes[np.argsort(notes[:, 0], kind="stable")]


def piano_notes(path: str, start: float = 0.0, end: float | None = None) -> np.ndarray:
    """ByteDance high-resolution piano transcription (Kong et al. 2020): onsets
    within ~10 ms. Solo piano only. Needs torch, piano_transcription_inference
    and the checkpoint in models/."""
    def compute():
        import librosa
        import torch
        from piano_transcription_inference import PianoTranscription

        if not CHECKPOINT.exists():
            raise FileNotFoundError(f"Piano model checkpoint missing: {CHECKPOINT} (see the README)")
        x, sr = load_mono(path, start, end)
        audio = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000)
        model = PianoTranscription(device=torch.device("cpu"), checkpoint_path=str(CHECKPOINT))
        events = model.transcribe(audio, None)["est_note_events"]
        return _sorted_notes([[e["onset_time"], e["offset_time"], e["midi_note"], e["velocity"]]
                              for e in events])
    return _cached(path, start, end, "notes", compute)   # "notes": the original cache name


def basic_pitch_notes(path: str, start: float = 0.0, end: float | None = None,
                      wav: Path | None = None, what: str = "basicpitch",
                      onset_threshold: float = 0.5, frame_threshold: float = 0.3) -> np.ndarray:
    """Spotify Basic Pitch (Bittner et al. 2022): instrument-agnostic notes (ONNX
    model, CPU). `wav`: transcribe this file instead of the clip (e.g. a stem)."""
    def compute():
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict

        src = wav or _clip_wav(path, start, end)
        _, _, events = predict(str(src), ICASSP_2022_MODEL_PATH, onset_threshold=onset_threshold,
                               frame_threshold=frame_threshold, minimum_note_length=58)
        return _sorted_notes([[s, e, p, 127 * min(a, 1.0)] for s, e, p, a, *_ in events])
    return _cached(path, start, end, what, compute)


def demucs_stems(path: str, start: float = 0.0, end: float | None = None) -> dict[str, Path]:
    """Split the clip with Demucs (htdemucs, Rouard et al. 2023) into
    drums / bass / other / vocals wav files (cached)."""
    stems = {name: _key(path, start, end, f"stem_{name}", ".wav")
             for name in ("drums", "bass", "other", "vocals")}
    if all(p.exists() for p in stems.values()):
        return stems
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from pydub import AudioSegment

    model = get_model("htdemucs")
    model.eval()
    seg = AudioSegment.from_file(path)
    seg = seg[int(start * 1000): None if end is None else int(end * 1000)]
    seg = seg.set_frame_rate(model.samplerate).set_channels(2)
    raw = np.array(seg.get_array_of_samples(), dtype=np.float32) / (1 << (8 * seg.sample_width - 1))
    mix = torch.from_numpy(raw.reshape(-1, 2).T.copy())
    ref = mix.mean(0)
    norm = (mix - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, norm[None], split=True, overlap=0.25, progress=True)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, wav in zip(model.sources, out):
        sf.write(stems[name], wav.numpy().T, model.samplerate)
    return stems


def demucs_notes(path: str, start: float = 0.0, end: float | None = None):
    """(bass notes, upper notes): Basic Pitch on the bass stem, and on the other
    and vocal stems mixed together (drums left out)."""
    import soundfile as sf

    stems = demucs_stems(path, start, end)
    bass = basic_pitch_notes(path, start, end, wav=stems["bass"], what="dm_bass")
    upper_wav = _key(path, start, end, "stem_upper", ".wav")
    if not upper_wav.exists():
        other, sr = sf.read(stems["other"])
        vocals, _ = sf.read(stems["vocals"])
        sf.write(upper_wav, other + vocals, sr)
    upper = basic_pitch_notes(path, start, end, wav=upper_wav, what="dm_upper")
    return bass, upper


def crepe_pitch(path: str, start: float = 0.0, end: float | None = None,
                fmin: float = 50.0, fmax: float = 2000.0) -> np.ndarray:
    """CREPE (Kim et al. 2018, torchcrepe 'full' model): (n, 2) rows of
    [Hz, periodicity 0..1] at 100 frames/s, for the single most prominent pitch."""
    def compute():
        import librosa
        import torch
        import torchcrepe

        x, sr = load_mono(path, start, end)
        audio = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000)
        pitch, periodicity = torchcrepe.predict(
            torch.from_numpy(audio)[None], 16000, hop_length=160, fmin=fmin, fmax=fmax,
            model="full", return_periodicity=True, batch_size=1024, device="cpu")
        periodicity = torchcrepe.filter.median(periodicity, 5)
        pitch = torchcrepe.filter.mean(pitch, 5)
        return np.column_stack([pitch[0].numpy(), periodicity[0].numpy()])
    return _cached(path, start, end, f"crepe_{fmin:g}_{fmax:g}", compute)


__all__ = ["piano_notes", "basic_pitch_notes", "demucs_stems", "demucs_notes", "crepe_pitch"]
