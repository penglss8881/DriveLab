"""Assemble the browser engine and the downloadable, portable coursework package."""
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent


def build():
    dist = ROOT / "dist"
    (dist / "downloads").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "engine" / "browser_engine.js", dist / "engine.js")
    excluded = {".git", ".openai", ".venv", "__pycache__", "qa", "downloads", "node_modules", ".sites-runtime", "raw", "frames"}
    with zipfile.ZipFile(dist / "downloads" / "DriveLab-source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if path.is_file() and not excluded.intersection(relative.parts) and path.suffix not in (".pyc", ".log"):
                archive.write(path, Path("DriveLab") / relative)
    with zipfile.ZipFile(dist / "downloads" / "experiment-results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for base in (ROOT / "results", dist / "data"):
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(ROOT))
    print("Browser engine and downloads assembled.")


if __name__ == "__main__":
    build()
