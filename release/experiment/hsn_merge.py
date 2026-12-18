"""Reconstruct the sampling frame independently of inference, then join complete shards."""
from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path

import av

from hsn_fetch import MEMBERS


def frame():
    for filename, digest in MEMBERS.items():
        with open(filename, "rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != digest:
                raise ValueError(f"Source checksum mismatch: {filename}")
    with open("species.csv", newline="") as f:
        species = {r["Species eBird Code"]: r["Scientific Name"] for r in csv.DictReader(f)}
    files = {}
    truth = {}
    for path in sorted(Path(".").glob("HSN_*.flac")):
        with av.open(str(path)) as stream:
            audio = stream.streams.audio[0]
            if audio.rate != 32000 or audio.channels != 1 or audio.time_base * 32000 != 1:
                raise ValueError(f"Invalid FLAC format: {path}")
            files[path.stem] = audio.duration
        for i in range(files[path.stem] // 480000):
            truth[f"{path.stem}_{i}"] = set()
    if Counter(files.values()) != {19200000: 82, 19104086: 17, 19072171: 1}:
        raise ValueError("Unexpected sample counts")
    with open("annotations.csv", newline="") as f:
        boxes = list(csv.DictReader(f))
    if len(boxes) != 10976 or {Path(r["Filename"]).stem for r in boxes} != set(files):
        raise ValueError("Annotation universe does not match audio")
    for r in boxes:
        name = species[r["Species eBird Code"]]
        rec = Path(r["Filename"]).stem
        a, b = float(r["Start Time (s)"]), float(r["End Time (s)"])
        if not 0 <= a <= b <= files[rec] / 32000:
            raise ValueError(f"Invalid annotation interval: {r}")
        if name != "unknown":
            for i in range(files[rec] // 480000):
                if min(b, (i + 1) * 15) > max(a, i * 15):
                    truth[f"{rec}_{i}"].add(name)
    names = set(species.values()) - {"unknown"}
    covered = {}
    for model in ("v3", "west"):
        labels = {s.split("_")[0] for s in Path(model + ".txt").read_text().splitlines()}
        covered[model] = sorted(names & labels)
    return files, covered, truth


def merge():
    files, covered, truth = frame()
    results = {}
    for shard in sorted(Path(".").glob("hsn-*.jsonl")):
        with shard.open() as src:
            for line in src:
                k, row = json.loads(line)
                if k in results or k not in truth:
                    raise ValueError(f"Duplicate or unknown key: {k}")
                results[k] = [sorted(truth[k]), row]
    if set(results) != set(truth):
        raise ValueError(f"Missing {len(truth.keys() - results.keys())} clips")
    data = dict(samples=files, covered=covered, clips={k: results[k] for k in truth})
    Path("hsn.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    groups = {k: list(range(n // 480000)) for k, n in files.items()}
    Path("windows.json").write_text(json.dumps(groups))


def stream():
    import infer

    clips = json.loads(Path("hsn.json").read_text())["clips"]
    names = Path("perch.txt").read_text().splitlines()[1:]
    infer.labels = [{}, {}, infer.indices("perch")]
    lookup = {}
    for labels, sources in clips.values():
        for s in set(labels) | sources["v3"].keys() | sources["west"].keys():
            idx = infer.ids(s)[2]
            lookup[s] = None if idx is None else names[idx]
    winners = {}
    for shard in sorted(Path(".").glob("winners-*.jsonl")):
        with shard.open() as f:
            for line in f:
                key, row = json.loads(line)
                if key in winners or len(row) != 5 or not set(row) <= infer.labels[2].keys():
                    raise ValueError(f"Invalid winners: {key}")
                winners[key] = row
    if winners.keys() != clips.keys():
        raise ValueError("Incomplete or mismatched raw stream")
    Path("hsn_stream.json").write_text(json.dumps(
        dict(lookup=lookup, winners=winners), sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true")
    if parser.parse_args().stream:
        stream()
    else:
        merge()
