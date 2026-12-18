"""Save the five independent classifier winners from each original field clip."""
from pathlib import Path
import argparse
import json
import time

import numpy as np
from scipy.signal import resample_poly

from infer import H, ort, read_audio, session


def run(shard, total):
    ort.preload_dlls(directory="")
    model = session("perch", True)
    names = Path("perch.txt").read_text().splitlines()[1:]
    if len(names) != 14795 or len(set(names)) != len(names):
        raise ValueError("Invalid ordered Perch vocabulary")
    print(model.get_providers(), flush=True)
    groups = json.loads(Path("windows.json").read_text())
    pending = sorted(groups)[shard::total]
    path = Path(f"winners-{shard:02d}.jsonl")
    done = {json.loads(line)[0] for line in path.read_text().splitlines()} if path.exists() else set()
    start = time.monotonic()
    with path.open("a") as output:
        while pending:
            rec = next((r for r in pending if Path(r + ".flac").exists()), None)
            if not rec:
                if time.monotonic() - start > 1800:
                    raise FileNotFoundError(str(pending))
                time.sleep(5)
                continue
            pending.remove(rec)
            pcm = read_audio(rec)
            for n in groups[rec]:
                key = f"{rec}_{n}"
                if key in done:
                    continue
                audio = pcm[n*480000:(n+1)*480000].astype(float) / 32768.
                if len(audio) != 480000:
                    raise ValueError(f"Short clip {key}")
                x = resample_poly(audio, 3, 2)
                y = resample_poly(H.level(x - x.mean()), 2, 3)
                w = np.stack([y[a:a+160000] for a in range(0, 320001, 80000)]).astype(np.float32)
                w *= .25 / np.maximum(np.abs(w).max(1, keepdims=True), 1e-9)
                winners = model.run(["label"], {"inputs": w})[0].argmax(1)
                print(json.dumps([key, [names[i] for i in winners]]), file=output, flush=True)
                done.add(key)
            del pcm
            print(rec, len(done), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    args = parser.parse_args()
    run(args.shard, args.total)
