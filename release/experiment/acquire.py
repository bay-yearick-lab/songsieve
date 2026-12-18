"""Fetch public models and only the selected FLAC members of two Zenodo ZIPs."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryFile
import zipfile
import zlib

V3 = ("https://huggingface.co/tphakala/BirdNET-Plus-V3.0/resolve/"
      "070e7e11f47cd8cf1ac57945ddb0665289a7a3e3/regional/north-america-east/"
      "birdnet-plus-v3.0.1-north-america-east-")
V2 = ("https://raw.githubusercontent.com/tphakala/birdnet-go/"
      "75819598842ead5263d2c78291cf34a1a610b767/internal/classifier/data/")
PERCH = ("https://huggingface.co/tphakala/Perch-v2-Models/resolve/"
         "5097dffb20f9d4157ee165f4c0b54c4e74d6daba/full/perch_v2_")
FILES = {
    "v3.onnx": (V3+"fp32-b2.onnx", "8da6eb9f047ffeca29a7c68ffdc05ea5766f9795e5eb75dd8aaaccca9bc758cb"),
    "perch.onnx": (PERCH+"fp32.onnx", "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f"),
    "v24.onnx": (V2+"BirdNET_INT8_ARM.onnx", "6a2323fe8f99c2af4bb325cf8f11b52748a86aa1f2c9e706c1ae7f907289521a"),
    "v24.txt": (V2+"labels/V2.4/BirdNET_GLOBAL_6K_V2.4_Labels_en_us.txt", "b50b77b7c3dfe40cd637e8cccdca0173a0a4ddee8867b830ff3c1a566f477f16"),
    "v3.txt": (V3+"labels-b2.txt", "4ab1471a61acb6efcdce3a85dfdacf66d95f0c6f18606d7514469462a92d4e8d"),
    "perch.txt": (PERCH+"labels.txt", "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057"),
}


def fetch(url, target, span=None):
    args = ["curl", "-fsSL", "--retry", "3", "--max-time", "240"]
    if span:
        args.extend(["-r", span, "--max-filesize", "300000000"])
    subprocess.run([*args, url, "-o", str(target)], check=True)


def model(name):
    url, digest = FILES[name]
    path = Path(name)
    if not path.exists():
        fetch(url, path)
    actual = sha256(path.read_bytes()).hexdigest()
    if digest and actual != digest:
        raise ValueError(f"Wrong checksum for {name}: {actual}")
    print(name, actual, flush=True)


def corpus(ds, record, size, timing=False):
    url = f"https://zenodo.org/api/records/{record}/files/soundscape_data.zip/content"
    tail = Path(ds+".tail")
    fetch(url, tail, "-262144")
    # Zip64 locators are absolute. Preserve the original offsets in a sparse file.
    with TemporaryFile(dir=".") as sparse:
        sparse.seek(size - tail.stat().st_size)
        sparse.write(tail.read_bytes())
        with zipfile.ZipFile(sparse) as archive:
            members = {Path(z.filename).name: z for z in archive.infolist()
                       if z.filename.endswith(".flac") and "__MACOSX" not in z.filename}
    selected = Path("ssw_files.txt").read_text().splitlines() if ds == "ssw" else sorted(members)
    if timing:
        unseen = {f.split("_")[2] for f in members} - {f.split("_")[2] for f in selected}
        def distance(name):
            start = name.split("_")[3]
            return abs(60 * int(start[:2]) + int(start[2:4]) - 720), name
        selected = [f for day in sorted(unseen)
                    for f in sorted((n for n in members if n.split("_")[2] == day), key=distance)[:2]]
        if len(unseen) != 9 or len(selected) != 17:
            raise ValueError("Unexpected new-date archive composition")
        Path("timing_files.txt").write_text("\n".join(selected) + "\n")
    elif len(selected) != (24 if ds == "ssw" else 33):
        raise ValueError(f"Incorrect file count for {ds}")

    def extract(name):
        info = members[name]
        dest = Path(name)
        if not dest.exists():
            start = info.header_offset
            part = dest.with_suffix(".part")
            fetch(url, part, f"{start}-{min(size-1, start+info.compress_size+65535)}")
            data = part.read_bytes()
            if not data.startswith(b"PK\x03\x04"):
                raise ValueError(f"Wrong ZIP byte range for {name}")
            pos = 30 + sum(struct.unpack_from("<HH", data, 26))
            payload = data[pos:pos + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(payload, -15)
            if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
                raise ValueError(f"CRC mismatch for {name}")
            checked = dest.with_suffix(".checked")
            checked.write_bytes(payload)
            checked.replace(dest)
            part.unlink()
        elif zlib.crc32(dest.read_bytes()) != info.CRC:
            raise ValueError(f"Corrupt cached audio: {name}")
        print(name, info.CRC, flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(extract, selected))


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(model, name) for name in FILES]
        jobs.extend([pool.submit(corpus, "ssw", 7079380, 27762497845),
                     pool.submit(corpus, "sne", 7050014, 3247944983)])
        for job in jobs:
            job.result()
