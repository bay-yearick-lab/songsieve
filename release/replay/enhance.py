"""Render one 15-second, two-verifier SongSieve proposal from mono PCM16."""
import argparse
from functools import cache
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import resample_poly

from selection import POLICIES, choose

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / d) for d in ("hx", "frozen", "")]
import hclean as mask
import hclean2 as frozen
import hum


@cache
def sessions(models):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return tuple(ort.InferenceSession(str(models / name), options, providers=["CPUExecutionProvider"])
                 for name in ("v3.onnx", "v24.onnx"))


def birdnet_windows(y, v3):
    x = mask.to32(y)
    return np.stack([v3.run(None, {"input": x[i:i+160000][None]})[0][0]
                     for i in range(0, 320001, 80000)])


def verifier(models, species):
    alt = mask.RENAME.get(species) or {v: k for k, v in mask.RENAME.items()}.get(species)
    files = (ROOT / "model/v3_labels.txt", models / "v24.txt")
    ids = []
    for path, expected in zip(files, (846, 6522), strict=True):
        labels = [s.split("_")[0] for s in path.read_text().splitlines()]
        if len(labels) != expected or (species not in labels and alt not in labels):
            raise ValueError(f"Expected {expected} labels covering {species} in {path}")
        ids.append(labels.index(species if species in labels else alt))
    v3, v24 = sessions(models)

    def score(y):
        a = [round(float(t), 3) for t in birdnet_windows(y, v3)[:, ids[0]]]
        batch = np.stack([y[i:i+144000] for i in range(0, 576001, 72000)]).astype(np.float32)
        logits = v24.run(None, {"input": batch})[0][:, ids[1]]
        b = [round(float(t), 3) for t in 1 / (1 + np.exp(-logits))]
        return dict(conf=max(a), conf24=max(b), win3=a, win24=b)

    return score


def renderer(x, species):
    mask.MODELS = str(ROOT / "model")
    plain = mask.level(x)
    clean = hum.deline(x)
    z = mask.stft(clean)
    gains, _ = mask.gains(z, species)
    s1 = frozen.raw(z, gains, species, len(x), 0)

    def render(name):
        if name == "plain":
            return plain
        if name == "hum":
            return mask.level(clean)
        if name.startswith("S1_floor"):
            return mask.level(s1 + 10 ** (int(name.split("floor")[1]) / 20) * clean)
        return mask.level(s1 if name == "S1" else frozen.raw(z, gains, species, len(x), int(name[1]) - 1))

    return render


def enhance(path, species, score, policy):
    sr, pcm = wavfile.read(path)
    if pcm.dtype != np.int16 or pcm.shape != (15 * sr,):
        raise ValueError("Expected a 15-second mono PCM16 WAV")
    x = resample_poly(pcm / 32768., 48000, sr).astype(np.float32).astype(float)
    x -= x.mean()
    render = renderer(x, species)
    ref = score(render("plain"))
    scores = {"plain": ref}

    def evaluate(name):
        scores[name] = score(render(name))
        return scores[name]

    name, calls = choose(ref, evaluate, policy)
    return render(name), dict(species=species, policy=policy, setting=name, scored=calls,
                              reference=ref, delivered=scores[name])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio", type=Path)
    cli.add_argument("species")
    cli.add_argument("output", type=Path)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--policy", choices=POLICIES, default="clip")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output filename; never overwrite the source recording")
    score = verifier(args.models, args.species)
    y, info = enhance(args.audio, args.species, score, args.policy)
    wavfile.write(args.output, mask.SR, y)
    sr, archived = wavfile.read(args.output)
    if sr != mask.SR or not np.array_equal(archived, y) or score(archived) != info["delivered"]:
        raise ValueError("Written waveform failed re-verification")
    print(json.dumps(info, indent=2))
