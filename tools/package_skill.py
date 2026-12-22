"""Bundle the Math Sings instructions and project renderers, excluding user media."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SKILL = Path("skills/math-sings")
DOCS = ("SKILL.md", "references/effects.md", "references/graphs.md", "references/illusions.md")
MODULES = ("__init__", "pitch", "transcribe", "contour", "chalk", "config",
           "scene", "bounce", "light", "motion", "harps", "illusions", "sound")


def package():
    files = {}
    for name in DOCS:
        source = ROOT / ".agent" / SKILL / name
        mirror = ROOT / ".claude" / SKILL / name
        if source.read_text(encoding="utf-8") != mirror.read_text(encoding="utf-8"):
            raise ValueError(f"Skill copies disagree on {name}. Update both before packaging.")
        files[name] = source

    # Use a whitelist so local audio files, model weights and caches stay private.
    kit = ["MathSings.html", "mathsings.yml", "custom_config.yml", "pyproject.toml"]
    kit.extend(f"mathsings/{name}.py" for name in MODULES)
    for name in kit:
        files[f"scripts/kit/{name}"] = ROOT / name

    output = ROOT / "dist/math-sings.zip"
    output.parent.mkdir(exist_ok=True)
    tmp = output.with_suffix(".part.zip")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for name, source in files.items():
            archive.write(source, f"math-sings/{name}")
        for directory in ("audio", "models", "shorts"):
            archive.writestr(f"math-sings/scripts/kit/{directory}/", b"")
    tmp.replace(output)
    return output


if __name__ == "__main__":
    print(package())
