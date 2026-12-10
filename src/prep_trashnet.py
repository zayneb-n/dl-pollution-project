"""Listing and duplicate detection for the TrashNet images (part B)."""
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.utils import DATA_RAW, ROOT

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXPECTED_COUNTS = {"glass": 501, "paper": 594, "cardboard": 403,
                   "plastic": 482, "metal": 410, "trash": 137}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images() -> pd.DataFrame:
    """Return one row per image: path (relative to the project root) and label.

    The label is the name of the folder. Non-image files and macOS metadata
    folders (__MACOSX) are ignored.
    """
    rows = []
    for path in sorted((DATA_RAW / "trashnet").rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or "__MACOSX" in path.parts:
            continue
        if path.parent.name in CLASSES:
            rows.append({"path": path.relative_to(ROOT).as_posix(),
                         "label": path.parent.name})
    return pd.DataFrame(rows)


def phash_bits(paths, hash_size: int = 8) -> np.ndarray:
    """Perceptual hash of each image as a (n_images, hash_size**2) array of 0/1."""
    import imagehash

    bits = [imagehash.phash(Image.open(ROOT / p), hash_size=hash_size).hash.flatten()
            for p in paths]
    return np.array(bits, dtype=np.int32)


def hamming_matrix(bits: np.ndarray) -> np.ndarray:
    """Number of differing bits between every pair of hashes."""
    return bits @ (1 - bits).T + (1 - bits) @ bits.T


def duplicate_groups(distances: np.ndarray, max_distance: int) -> np.ndarray:
    """Group id per image: images closer than max_distance (directly or through
    a chain of near-duplicates) share the same group."""
    adjacency = csr_matrix(distances <= max_distance)
    _, labels = connected_components(adjacency, directed=False)
    return labels
