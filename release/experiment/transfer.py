"""Collect candidate windows on previously unused dates. Run in the audio directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
import enhance
import sne_stats as field
from win_replay import LAD


def measure(name, wait):
    end = time.monotonic() + wait
    while not Path(name).exists():
        if time.monotonic() >= end:
            raise FileNotFoundError(name)
        time.sleep(3)
    path = Path(name).with_suffix(".json")
    if path.exists():
        raise FileExistsError(path)
    models = Path.cwd()
    enhance.mask.THREADS = 1
    v3, _ = enhance.sessions(models)
    v2names = {s.split("_")[0] for s in (models / "v24.txt").read_text().splitlines()}
    v2names.update(k for k, v in enhance.mask.RENAME.items() if v in v2names)
    v2names.update(v for k, v in enhance.mask.RENAME.items() if k in v2names)
    labels = [s.split("_")[0] for s in (field.ROOT / "model/v3_labels.txt").read_text().splitlines()]
    birds = [i for i, label in enumerate(labels) if field.is_bird(label) and label in v2names]
    audio = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", name,
                                     "-ac", "1", "-ar", "32000", "-f", "s16le", "-"])
    pcm = np.frombuffer(audio, dtype="<i2")
    n = len(pcm) // 480000
    tested = []
    selected = {}
    for w in random.Random("timing8" + name).sample(range(n), n):
        x = resample_poly(pcm[w*480000:(w+1)*480000] / 32768., 3, 2)
        x -= x.mean()
        maxima = enhance.birdnet_windows(enhance.mask.level(x), v3).max(0)
        i = max(birds, key=lambda i: round(float(maxima[i]), 3))
        peak = round(float(maxima[i]), 3)
        tested.append((w, labels[i], peak))
        if peak < .25:
            continue
        render = enhance.renderer(x, labels[i])
        score = enhance.verifier(models, labels[i])
        selected[w] = {method: score(render(method)) for method in ["plain", *LAD]}
        if selected[w]["plain"]["conf"] != peak:
            raise ValueError(f"Reference mismatch for {name} {w}")
        if len(selected) == 12:
            break
    path.write_text(json.dumps(dict(windows=n, tested=tested, selected=selected), separators=(",", ":")))
    print(name, len(tested), len(selected), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--wait", type=int, default=0, help="Seconds to wait for each CRC-verified recording")
    args = cli.parse_args()
    files = Path("timing_files.txt").read_text().splitlines()
    if len(set(files)) != 17:
        raise ValueError("Expected 17 previously unused files")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(measure, files, [args.wait] * len(files)))
