"""Download Oxford-IIIT Pet (~810 MB archives). HTTP by default; torrent optional."""

from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
TORRENT_HASH = "b18bbd9ba03d50b0f7f479acc9f4228a408cecc1"
IMAGES_DIR = LAB_DIR / "images"
ANNOTATIONS_DIR = LAB_DIR / "annotations"
MASKS_DIR = ANNOTATIONS_DIR / "trimaps"
IMAGES_ARCHIVE = "images.tar.gz"
ANNOTATIONS_ARCHIVE = "annotations.tar.gz"

# Expected complete sizes (bytes) from Oxford / Academic Torrents metadata.
EXPECTED_BYTES = {
    IMAGES_ARCHIVE: 791_918_971,
    ANNOTATIONS_ARCHIVE: 19_173_078,
}

HTTP_URLS = {
    IMAGES_ARCHIVE: "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
    ANNOTATIONS_ARCHIVE: "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz",
}


def _dataset_ready() -> bool:
    trainval = ANNOTATIONS_DIR / "trainval.txt"
    sample = IMAGES_DIR / "Abyssinian_1.jpg"
    sample_mask = MASKS_DIR / "Abyssinian_1.png"
    return trainval.is_file() and sample.is_file() and sample_mask.is_file()


def _archive_complete(path: Path, name: str) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    expected = EXPECTED_BYTES[name]
    # Allow small drift from mirrors; reject obvious partial downloads.
    return size >= expected - 50_000


def _find_archive(download_dir: Path, name: str) -> Path | None:
    direct = download_dir / name
    if _archive_complete(direct, name):
        return direct
    nested = download_dir / "oxford-iiit-pet" / name
    if _archive_complete(nested, name):
        return nested
    for path in download_dir.rglob(name):
        if _archive_complete(path, name):
            return path
    return None


def _download_http_stream(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"HTTP download → {dest.name}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        total = int(response.headers.get("Content-Length", 0))
        block = 1 << 20
        done = 0
        with tmp.open("wb") as out:
            while True:
                chunk = response.read(block)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total and done % (32 * block) == 0:
                    print(f"  … {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    tmp.replace(dest)


def _download_http(download_dir: Path) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    for name, url in HTTP_URLS.items():
        dest = download_dir / name
        if _archive_complete(dest, name):
            print(f"HTTP skip (complete): {name}", flush=True)
            continue
        _download_http_stream(url, dest)


def _download_torrent(datastore: Path) -> None:
    import academictorrents as at

    datastore.mkdir(parents=True, exist_ok=True)
    print(f"Academic Torrents hash {TORRENT_HASH}", flush=True)
    at.get(TORRENT_HASH, datastore=str(datastore))


def _resolve_archives(download_dir: Path, *, use_torrent: bool) -> dict[str, Path]:
    found = {name: _find_archive(download_dir, name) for name in HTTP_URLS}
    if all(found.values()):
        return {k: v for k, v in found.items() if v is not None}

    if use_torrent:
        _download_torrent(download_dir)
    else:
        print("Using HTTP (set USE_TORRENT=1 for Academic Torrents).", flush=True)
        _download_http(download_dir)

    resolved: dict[str, Path] = {}
    for name in HTTP_URLS:
        path = _find_archive(download_dir, name)
        if path is None:
            raise FileNotFoundError(f"Missing or incomplete archive: {name}")
        if path.parent != download_dir:
            canonical = download_dir / name
            if not _archive_complete(canonical, name):
                print(f"Linking {path} → {canonical.name}", flush=True)
                canonical.unlink(missing_ok=True)
                try:
                    os.link(path, canonical)
                    path = canonical
                except OSError:
                    shutil.copy2(path, canonical)
                    path = canonical
        resolved[name] = path
    return resolved


def _extract_one(archive_path: Path, target_parent: Path) -> None:
    print(f"Extracting {archive_path.name} …", flush=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=target_parent, filter="data")


def ensure_dataset(*, force: bool = False, use_torrent: bool | None = None) -> Path:
    """Ensure images/ and annotations/ exist under lab4b."""
    if use_torrent is None:
        use_torrent = os.environ.get("USE_TORRENT", "").strip() in ("1", "true", "yes")

    if not force and _dataset_ready():
        print("Dataset already present.", flush=True)
        return LAB_DIR

    download_dir = LAB_DIR / "downloads"
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    archives = _resolve_archives(download_dir, use_torrent=use_torrent)
    _extract_one(archives[ANNOTATIONS_ARCHIVE], LAB_DIR)
    _extract_one(archives[IMAGES_ARCHIVE], LAB_DIR)

    if not _dataset_ready():
        raise RuntimeError("Extraction finished but dataset layout is incomplete.")

    print(f"Dataset ready under {LAB_DIR}", flush=True)
    return LAB_DIR


if __name__ == "__main__":
    ensure_dataset()