"""Prepare only public clip IDs, proposal names, reference scores and original gate settings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATES = ("nr_stat", "nr_ns")


def read_inputs():
    clips = {}
    for ds, sub in (("ssw", "ext2"), ("sne", "ext3")):
        folder = ROOT / "results" / sub
        gates = {r["key"]: r["gen"] for r in json.loads((folder / f"prospect_gen_{ds}.json").read_text())}
        for row in json.loads((folder / f"prospect_{ds}.json").read_text()):
            if not row["candidates"]:
                continue
            key = row["key"]
            clips[key] = {}
            for s in row["candidates"]:
                ref = row["plain"][s]
                settings = [gates[key][g][s]["setting"] for g in GATES]
                clips[key][s] = [ref["c3"], ref["c24"], *settings]
    return clips


if __name__ == "__main__":
    Path("inputs.json").write_text(json.dumps(read_inputs(), separators=(",", ":"), sort_keys=True))
    windows = {}
    for source in ("ext2/prospect_ssw", "ext3/prospect_sne"):
        for row in json.loads((ROOT / "results" / (source + ".json")).read_text()):
            windows.setdefault(row["rec"], []).append(row["w"])
    Path("windows.json").write_text(json.dumps(windows, sort_keys=True))
