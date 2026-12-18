"""Score both regional exports on the same complete High Sierra grid, without annotations."""
import argparse
import json
from pathlib import Path
import sys
import time

import av
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

import infer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
from enhance import birdnet_windows, frozen, hum, mask

REGIONS = ("v3", "west")


def prepare():
    infer.ort.preload_dlls(directory="")
    mask.MODELS = str(infer.ROOT / "model")
    mask._cache["sep_h.onnx"] = infer.session(str(infer.ROOT / "model/sep_h"), False)
    nets = {r: infer.session(r, True) for r in REGIONS}
    infer.v24 = infer.session("v24", False)
    infer.perch = infer.session("perch", True)
    west = {s.split("_")[0]: i for i, s in enumerate(Path("west.txt").read_text().splitlines())}
    if len(west) != 847:
        raise ValueError("Unexpected West vocabulary")
    indexes = {"v3": infer.indices("v3"), "west": west}
    infer.labels = [indexes["v3"], infer.indices("v24"), infer.indices("perch")]
    if len(infer.labels[2]) != 14795:
        raise ValueError("Unexpected Perch labels")
    return nets, indexes


def v24(y):
    batch = np.stack([y[a:a+144000] for a in range(0, 576001, 72000)]).astype(np.float32)
    logits = infer.v24.run(None, {"input": batch})[0]
    return (1 / (1 + np.exp(-logits))).max(0)


def maxima(y, regions):
    results = {r: birdnet_windows(y, nets[r]).max(0) for r in regions}
    for r, values in results.items():
        if values.shape != (len(indexes[r]),) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected {r} classifier output")
    return results


def score24(values, name):
    i = infer.ids(name)[1]
    return None if i is None else round(float(values[i]), 3)


def candidates(x, clean, z, arm):
    if arm in infer.GATES:
        base = infer.gate(x, arm, 100)
        yield "p100", base
        for step in infer.STEPS[:-1]:
            if step > 0:
                yield f"p{step}", infer.gate(x, arm, step)
            else:
                yield f"line{step}", base + 10 ** (step / 20) * clean
    else:
        gains, _ = mask.gains(z, arm)
        base = frozen.raw(z, gains, arm, len(x), 0)
        for spec in frozen.LADDER3:
            kind, k = spec
            if kind == "F":
                signal = base + 10 ** (k / 20) * clean
            else:
                signal = base if k == 0 else frozen.raw(z, gains, arm, len(x), k)
            yield frozen.name_of(spec), signal
    yield "line-removed", clean


def select(rows, active, arm, signals):
    # Share verifier passes, never decisions, across species and regions.
    trials = {pair: [] for pair in active}
    for setting, signal in signals:
        y = mask.level(signal)
        high = maxima(y, sorted({r for r, s in active}))
        second = None
        keep = []
        for r, s in active:
            ref = rows[r][s]["raw"]
            first = round(float(high[r][indexes[r][s]]), 3)
            if first >= infer.bound(ref[0]) and ref[1] is not None and second is None:
                second = v24(y)
            other = score24(second, s) if second is not None else None
            if infer.passes((first, other), ref[:2]):
                keep.append((r, s, first, other))
            else:
                trials[r, s].append([first, other])
        if keep:
            top = infer.perch_scores(y, {s for r, s, a, b in keep})
            for r, s, a, b in keep:
                rows[r][s][arm] = [setting, a, b, top[s], trials[r, s]]
                active.remove((r, s))
        if not active:
            return
    for r, s in active:
        rows[r][s][arm] = ["unprocessed", *rows[r][s]["raw"], trials[r, s]]


def evaluate(x):
    x -= x.mean()
    plain = mask.level(x)
    ref = maxima(plain, REGIONS)
    rows = {r: {} for r in REGIONS}
    pending = []
    for r in REGIONS:
        eligible = sorted(((float(ref[r][i]), s) for s, i in indexes[r].items()
                           if " " in s and ref[r][i] >= .25), reverse=True)
        pending.extend((r, s) for a, s in eligible[:6])
    if not pending:
        return rows
    second = v24(plain)
    top = infer.perch_scores(plain, {s for r, s in pending})
    for r, s in pending:
        rows[r][s] = {"raw": [round(float(ref[r][indexes[r][s]]), 3), score24(second, s), top[s]]}
    clean = hum.deline(x)
    z = mask.stft(clean)
    for name in sorted(top):
        select(rows, [(r, s) for r, s in pending if s == name], "song", candidates(x, clean, z, name))
    for gate in infer.GATES:
        select(rows, pending.copy(), gate, candidates(x, clean, z, gate))
    return rows


def calibration():
    sr, pcm = wavfile.read(Path(__file__).resolve().parents[1] / "replay/powdermill_0010.wav")
    x = resample_poly(pcm / 32768., 48000, sr).astype(np.float32).astype(float)
    x -= x.mean()
    test = [r for r in json.loads((infer.ROOT / "results/ext/cand_win_ext.json").read_text())
            if r["key"] == 10]
    name = test[0]["sci"]
    signals = {"plain": mask.level(x)}
    clean = hum.deline(x)
    signals.update({k: mask.level(y) for k, y in candidates(x, clean, mask.stft(clean), name)})
    signals["hum"] = signals.pop("line-removed")
    checked = 0
    for row in test:
        if row["method"] not in signals:
            continue
        y = signals[row["method"]]
        actual = [round(float(maxima(y, REGIONS)["v3"][indexes["v3"][name]]), 3),
                  score24(v24(y), name), infer.perch_scores(y, [name])[name]]
        expected = [row[k] for k in ("conf", "conf24", "perch_top1")]
        if actual != expected:
            raise ValueError((row["method"], actual, expected))
        checked += 1
    if checked != 11:
        raise ValueError(f"Insufficient calibration: {checked}")
    print("Reproduced", checked, "archived triples")


def record(path):
    with av.open(str(path)) as stream:
        audio = stream.streams.audio
        if len(audio) != 1 or audio[0].rate != 32000 or audio[0].channels != 1:
            raise ValueError(f"Unexpected audio metadata: {path}")
        pcm = np.concatenate([f.to_ndarray().reshape(-1) for f in stream.decode(audio=0)])
    if pcm.dtype != np.int16 or pcm.size not in (19200000, 19104086, 19072171):
        raise ValueError(f"Unexpected audio: {path} {pcm.dtype} {pcm.size}")
    n = pcm.size // 480000
    for i, clip in enumerate(pcm[:n * 480000].reshape(n, -1)):
        yield [f"{path.stem}_{i}", evaluate(resample_poly(clip.astype(float) / 32768., 3, 2))]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--total", type=int, default=1)
    cli.add_argument("--shard", type=int, default=0)
    args = cli.parse_args()
    nets, indexes = prepare()
    if args.check:
        calibration()
        sys.exit()
    files = sorted(Path(".").glob("HSN_*.flac"))
    if len(files) != 100 or not 0 <= args.shard < args.total <= 100:
        raise ValueError("Invalid survey or shard count")
    start = time.monotonic()
    with open(f"hsn-{args.shard:03}.jsonl", "x") as out:
        for file in files[args.shard::args.total]:
            for key, row in record(file):
                print(json.dumps([key, row], separators=(",", ":"), allow_nan=False), file=out, flush=True)
            print(file, round(time.monotonic() - start, 1), flush=True)
