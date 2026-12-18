"""Acquire the separate Clapp et al. survey and pinned verifier exports."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

import acquire

WEST = acquire.V3.replace("north-america-east", "north-america-west")
WEST_FILES = {
    "west.onnx": (WEST + "fp32-b2.onnx", "c2fe24e1aac4e8e5fa0e304a5ba50c6fff9fd4a6b7ce714fe3fca1cb6acaf59f"),
    "west.txt": (WEST + "labels-b2.txt", "2450f6c41e7a60eeff52de917c5ede83fd69d96b6318857d006359473d775d28"),
}
SOURCE = "https://zenodo.org/api/records/7525805/files/"
MEMBERS = {
    "species.csv": "7b534749a91070a9180e7d32be7f3ea9",
    "annotations.csv": "0f300f5536784cc34f51f9f42e80756e",
    "soundscape_data.zip": "b7796e5e28d1f6b1a8bb16f0ba294c9d",
}


def download_zip(target):
    size, step = 1417361859, 64000000
    with TemporaryDirectory(dir=".") as folder:
        def fetch_part(start):
            stop = min(size, start + step)
            part = Path(folder) / str(start)
            acquire.fetch(SOURCE + target.name + "/content", part, f"{start}-{stop-1}")
            if part.stat().st_size != stop - start:
                raise ValueError(f"Unexpected range length at {start}")
            return part

        temp = Path(folder) / "complete.zip"
        with ThreadPoolExecutor(6) as jobs, temp.open("wb") as out:
            for part in jobs.map(fetch_part, range(0, size, step)):
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out)
        temp.replace(target)


def survey(name):
    target = Path(name)
    if not target.exists():
        if name.endswith(".zip"):
            download_zip(target)
        else:
            acquire.fetch(SOURCE + name + "/content", target)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MEMBERS[name]:
            raise ValueError(f"Archive checksum mismatch: {name}")
    if name.endswith(".zip"):
        with zipfile.ZipFile(target) as data:
            files = [z for z in data.infolist() if z.filename.endswith(".flac") and "__MACOSX" not in z.filename]
            if len(files) != 100 or len({Path(z.filename).name for z in files}) != 100:
                raise ValueError("Expected 100 distinct recordings")
            for z in files:
                Path(Path(z.filename).name).write_bytes(data.read(z))
    print(name, "verified", flush=True)


if __name__ == "__main__":
    acquire.FILES.update(WEST_FILES)
    with ThreadPoolExecutor(6) as jobs:
        futures = [jobs.submit(survey, name) for name in MEMBERS]
        futures += [jobs.submit(acquire.model, name) for name in acquire.FILES]
        for job in futures:
            job.result()
