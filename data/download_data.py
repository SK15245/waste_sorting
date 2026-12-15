"""Fetch the two ML10 archives or verify existing copies against the experiment."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


ARCHIVES = [
    ("realwaste.zip", "https://archive.ics.uci.edu/static/public/908/realwaste.zip",
     "1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3"),
    ("dataset-resized.zip", "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
     "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"),
]


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Archive differs from the version used for ML10: {path} (SHA-256 {actual})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "raw")
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, url, digest in ARCHIVES:
        target = folder / name
        if target.exists():
            verify(target, digest)
        else:
            with tempfile.TemporaryDirectory(dir=folder) as staging:
                partial = Path(staging) / name
                with urlopen(url, timeout=60) as source, partial.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
                verify(partial, digest)
                partial.rename(target)
        print(f"Verified: {target}")


if __name__ == "__main__":
    main()
