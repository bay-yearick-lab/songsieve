"""Two nine-slot gate controls. Run per file; shared candidates are evaluated once."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from functools import cache

import av
import noisereduce as nr
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code/hx"), str(ROOT / "code")]
import hum
import hclean as H

GATES = ("nr_stat", "nr_ns")
STEPS = (80, 60, -30, 40, -24, -18, -12, -6, 0)
BACK = {v: k for k, v in H.RENAME.items()}


def session(model, cuda):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if cuda:
        providers.insert(0, ("CUDAExecutionProvider", {"use_tf32": "0",
                            "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"}))
    s = ort.InferenceSession(model + ".onnx", options, providers=providers)
    if cuda and s.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"{model}: CUDA unavailable")
    s.disable_fallback()
    return s


def indices(model):
    names = Path(model + ".txt").read_text().splitlines()
    if model == "perch":
        names = names[1:]
    if len(names) != {"v3": 846, "v24": 6522, "perch": 14795}[model]:
        raise ValueError(f"{model}: unexpected labels: {len(names)}")
    return {(n if model == "perch" else n.split("_")[0]): i for i, n in enumerate(names)}


def ids(name):
    alt = BACK.get(name) or H.RENAME.get(name)
    return [idx.get(name, idx.get(alt)) for idx in labels]


def read_audio(file):
    with av.open(file + ".flac") as stream:
        if stream.streams.audio[0].rate != 32000:
            raise ValueError(file + ": expected 32 kHz")
        pcm = np.concatenate([frame.to_ndarray().reshape(-1) for frame in stream.decode(audio=0)])
    if pcm.dtype != np.int16:
        raise ValueError(f"{file}: unexpected PCM {pcm.dtype}")
    return pcm


def score(signal, species, all_scores=False):
    y = H.level(signal)
    x = H.to32(y)
    m = np.maximum.reduce([v3.run(None, {v3.get_inputs()[0].name: x[a:a+160000][None]})[0][0]
                           for a in range(0, 320001, 80000)])
    ids_by_name = {s: ids(s) for s in species}
    values = {s: [round(float(m[i]), 3), None] for s, (i, _, _) in ids_by_name.items()}
    if all_scores or any(ref[1] is not None and values[s][0] >= bound(ref[0])
                         for s, ref in species.items()):
        windows = np.stack([y[a:a+144000] for a in range(0, 576001, 72000)]).astype(np.float32)
        logits = v24.run(None, {"input": windows})[0]
        best = (1 / (1 + np.exp(-logits))).max(axis=0)
        for s, (_, j, _) in ids_by_name.items():
            if j is not None:
                values[s][1] = round(float(best[j]), 3)
    return y, values


def perch_scores(y, species):
    x = resample_poly(y, 2, 3)
    w = np.stack([x[a:a+160000] for a in range(0, 320001, 80000)]).astype(np.float32)
    w *= .25 / np.maximum(np.abs(w).max(1, keepdims=True), 1e-9)
    top = perch.run(["label"], {"inputs": w})[0].argmax(axis=1)
    return {s: None if (i := ids(s)[2]) is None else bool((top == i).any()) for s in species}


def bound(r):
    return round(max(r - .070, .8 if r >= .8 else .5 if r >= .5 else .25), 3)


def passes(pair, ref):
    return all(r is None or r < .25 or (v is not None and v >= bound(r)) for v, r in zip(pair, ref))


def gate(x, g, strength):
    return nr.reduce_noise(y=x, sr=48000, stationary=g == "nr_stat",
                           prop_decrease=strength / 100, n_fft=1024)[:len(x)]


def evaluate(x, species, g, index, line):
    # The archived first passing gate identifies the outcome of every earlier unchanged test.
    states = {s: {"raw": None, "line": None} for s in species}
    for s, ref in species.items():
        if ref[index] == g + "_fixed":
            states[s] = {"raw": "original", "line": "original"}
    full = None
    for step in STEPS:
        for s, choices in states.items():
            if choices["raw"] is None and (step == -24 or (step == -30 and species[s][index] == g + "_mix-30")):
                choices["raw"] = "original"
        active = {s: species[s] for s, choices in states.items()
                  if choices["line"] is None or (step > 0 and choices["raw"] is None)}
        if not active:
            continue
        if step > 0:
            signal = gate(x, g, step)
        else:
            xd = line()
            if full is None:
                full = gate(x, g, 100)
            signal = xd if step == 0 else full + 10 ** (step / 20) * xd
        y, values = score(signal, active)
        accepted = [s for s in active if passes(values[s], species[s])]
        if accepted:
            top = perch_scores(y, accepted)
            name = f"p{step}" if step > 0 else f"line{step}" if step else "line-removed"
            for s in accepted:
                for source in ("line", "raw") if step > 0 else ("line",):
                    if states[s][source] is None:
                        states[s][source] = [name, *values[s], top[s]]
    for choices in states.values():
        if choices["line"] is None:
            choices["line"] = "unprocessed"
        if choices["raw"] is None:
            raise ValueError("Unresolved raw control")
    return states


def process(record, keys, sample):
    pcm = read_audio(record)
    for key in keys:
        start = int(key.rsplit("_", 1)[1]) * 480000
        x = resample_poly(pcm[start:start+480000].astype(float) / 32768., 3, 2)
        if len(x) != 720000:
            raise ValueError("Incomplete clip: " + key)
        x -= x.mean()
        species = clips[key]
        if sample:
            check = {}
            for kind, signal in [("plain", x), ("gate", gate(x, "nr_stat", 100))]:
                y, values = score(signal, species, True)
                flags = perch_scores(y, species)
                check[kind] = {s: [*values[s], flags[s]] for s in species}
            yield [key, check]
        else:
            @cache
            def line():
                return hum.deline(x)
            yield [key, {g: evaluate(x, species, g, i, line) for i, g in enumerate(GATES, 2)}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--wait-audio", action="store_true", help="Allow up to 30 minutes for CRC-checked files")
    args = parser.parse_args()
    ort.preload_dlls(directory="")
    labels = [indices(name) for name in ("v3", "v24", "perch")]
    v3, v24, perch = session("v3", True), session("v24", False), session("perch", True)
    print("GPU:", os.environ.get("CUDA_VISIBLE_DEVICES"), v3.get_providers(), perch.get_providers(), flush=True)
    clips = json.loads(Path("inputs.json").read_text())
    groups = {}
    for key in sorted(clips):
        groups.setdefault(key.rsplit("_", 1)[0], []).append(key)
    records = sorted(groups, key=lambda rec: (-len(groups[rec]), rec))
    if args.check:
        records = [min(rec for rec in records if rec.startswith(prefix)) for prefix in ("SSW", "SNE")]
    path = Path("check.jsonl" if args.check else f"gate-{args.shard:02d}.jsonl")
    done = {json.loads(line)[0] for line in path.read_text().splitlines()} if path.exists() else set()
    start = time.monotonic()
    with path.open("a") as output:
        pending = records[args.shard::args.total]
        while pending:
            rec = next((r for r in pending if Path(r + ".flac").is_file()), None)
            if rec is None:
                if not args.wait_audio or time.monotonic() - start > 1800:
                    raise FileNotFoundError(f"Missing audio: {pending}")
                time.sleep(5)
                continue
            pending.remove(rec)
            keys = [k for k in (groups[rec][:6] if args.check else groups[rec]) if k not in done]
            if not keys:
                continue
            for item in process(rec, keys, args.check):
                print(json.dumps(item, separators=(",", ":")), file=output, flush=True)
                done.add(item[0])
                if len(done) % 10 == 0:
                    print(len(done), round(time.monotonic() - start, 1), flush=True)
    print("Completed", len(done), flush=True)
