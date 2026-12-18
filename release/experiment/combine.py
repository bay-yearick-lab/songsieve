"""Convert per-worker records to the canonical replay files in the current directory."""
import argparse
import json
from pathlib import Path


def save(name, data):
    path = Path(name)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))


def merge(prefix, expected):
    items = {}
    for path in sorted(Path.cwd().glob(prefix + "-*.jsonl")):
        for line in path.read_text().splitlines():
            key, result = json.loads(line)
            if key in items:
                raise ValueError(f"Repeated {prefix} key {key}")
            items[key] = result
    if set(items) != set(expected):
        raise ValueError(f"Unpaired {prefix} shards")
    return items


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=("field", "timing"))
    args = cli.parse_args()
    if args.study == "timing":
        names = Path("timing_files.txt").read_text().splitlines()
        if len(set(names)) != 17:
            raise ValueError("Expected 17 files")
        save("timing.json", {n: json.loads(Path(n).with_suffix(".json").read_text()) for n in names})
    else:
        windows = json.loads(Path("windows.json").read_text())
        raw = merge("winners", {f"{rec}_{i}" for rec, indices in windows.items() for i in indices})
        gates = merge("gate", json.loads(Path("inputs.json").read_text()))
        save("stream.json", raw)
        save("gate.json", gates)
