"""Download and extract the three datasets into data/raw/.

Run from the project root:
    python data/download.py

Already downloaded or extracted datasets are skipped, so the script can be run
at the start of every Colab session.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

# Make src/ importable when the script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import DATA_RAW, load_config  # noqa: E402


def sha256(path: Path) -> str:
    """Fingerprint of a file, to document the exact version that was used."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Download url to dest, through a temporary file so an interrupted
    download never leaves a broken zip behind."""
    if dest.exists():
        print(f"[skip] {dest.name} already downloaded")
        return
    print(f"[download] {url}")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def extract_all(zip_path: Path, out_dir: Path) -> None:
    """Extract a zip, then any zip found inside it (Beijing is a zip inside a zip)."""
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    # Each nested zip is extracted next to itself, then deleted
    inner_zips = list(out_dir.rglob("*.zip"))
    while inner_zips:
        inner = inner_zips.pop()
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.parent)
        inner.unlink()
        inner_zips = list(out_dir.rglob("*.zip"))


def main() -> None:
    cfg = load_config()
    zips_dir = DATA_RAW / "_downloads"
    zips_dir.mkdir(parents=True, exist_ok=True)

    for name, url in cfg["urls"].items():
        zip_path = zips_dir / f"{name}.zip"
        out_dir = DATA_RAW / name

        download(url, zip_path)
        if out_dir.exists():
            print(f"[skip] {name} already extracted")
        else:
            extract_all(zip_path, out_dir)

        n_files = sum(1 for p in out_dir.rglob("*") if p.is_file())
        size_mb = zip_path.stat().st_size / 1e6
        print(f"[ok] {name}: {size_mb:.1f} MB, {n_files} files, sha256 {sha256(zip_path)}")


if __name__ == "__main__":
    main()