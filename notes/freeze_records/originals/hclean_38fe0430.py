"""Yardsong listening cleaner "H": the bird, and silence between its notes.

What it does to a recording, in order (every step only keeps or turns down what the microphone recorded; nothing is
ever added, and no library sound is mixed in):
  1. static buzz: the mains lines (multiples of ~60 Hz, each narrower than 1 Hz) are levelled (hum.deline);
  2. the station's own separator, a small network trained on THIS yard's background and told which bird the
     identifier named, gives a gain 0..1 for every instant and pitch; it is applied decisively (squared);
  3. nothing below the lowest pitch that can be this bird's voice;
  4. note gate: moments where the bird part is far under the clip's loudest note are faded to silence;
  5. the level is brought up.
A flock has no silence between notes, and a hard gate would cut it up. So a ladder of settings from most decisive to
gentlest is tried and the station's identifier is asked about each: the most decisive setting that the identifier
still recognises as well as the gentlest one is used. If even the gentlest loses the bird, the caller falls back to
the older cleaner.

Runs on the Pi with numpy + onnxruntime only:  python hclean.py in.f32 out.f32 "Scientific name"   (48 kHz mono)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import hum

SR = 48000
N, HOP, NB, COMP, NPROF = 1024, 256, 256, 0.3, 48
VERSION = 5
HOME = os.environ.get("YARDSONG_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.environ.get("YARDSONG_MODELS", os.path.join(HOME, "models"))
THREADS = int(os.environ.get("YARDSONG_CLEAN_THREADS", "3"))
W = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N))
F = np.fft.rfftfreq(N, 1 / SR)
# ladder, most decisive first: (name, power of the gain, gate threshold dB under the loudest note, steepness, depth dB)
LADDER = (("bird and silence", 2.0, 18.0, 3.0, 70.0),
          ("soft gate", 2.0, 24.0, 1.5, 18.0),
          ("gentle", 1.0, 30.0, 1.0, 9.0),
          ("no gate", 1.0, None, 0.0, 0.0))
RESCUE = (("light", 0.5), ("lightest", 0.25))
KEEP = 0.07      # a more decisive setting may cost at most this much identifier confidence against the best setting
LOST = 0.5       # if the best setting keeps less than this share of the plain clip's confidence, the separator lost the bird
BLIND = 0.25     # under this confidence everywhere, the identifier cannot hear the bird in the saved clip and has no say
BUSY = 0.35      # without a referee: a clip that sounds more than this share of the time is a flock, and is treated gently
RENAME = {"Accipiter cooperii": "Astur cooperii", "Accipiter gentilis": "Astur atricapillus",
          "Dryobates villosus": "Leuconotopicus villosus", "Larus argentatus": "Larus smithsonianus"}
_cache: dict = {}


def _json(name: str) -> dict:
    if name not in _cache:
        with open(os.path.join(MODELS, name)) as f:
            _cache[name] = json.load(f)
    return _cache[name]


def _session(name: str):
    if name not in _cache:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = THREADS
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        prov = ["CPUExecutionProvider"]
        if name in os.environ.get("YARDSONG_GPU", "").split(","):     # research runs only: classifiers on the graphics card; the enhancer stays on the CPU
            try: ort.preload_dlls()
            except Exception: pass
            prov = [("CUDAExecutionProvider", {"use_tf32": "0", "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"}), "CPUExecutionProvider"]     # TF32 off: outputs equal the CPU's to 1e-5 (checked 16 Dec; with TF32 they differ)
        _cache[name] = ort.InferenceSession(os.path.join(MODELS, name), so, providers=prov)
    return _cache[name]


def stft(x: np.ndarray) -> np.ndarray:
    xp = np.pad(np.asarray(x, np.float64), N // 2, mode="reflect")
    fr = np.lib.stride_tricks.sliding_window_view(xp, N)[::HOP]
    return np.fft.rfft(fr * W, axis=1)                       # frames x 513


def istft(Z: np.ndarray, length: int) -> np.ndarray:
    fr = np.fft.irfft(Z, N, axis=1) * W
    T = len(fr)
    out = np.zeros((T + 3) * HOP + N)
    nrm = np.zeros_like(out)
    w2 = W * W
    for k in range(4):                                        # frames k, k+4, k+8 ... do not overlap each other
        blk = fr[k::4]
        out[k * HOP: k * HOP + blk.size] += blk.reshape(-1)
        nrm[k * HOP: k * HOP + blk.size] += np.tile(w2, len(blk))
    return (out / np.maximum(nrm, 1e-9))[N // 2: N // 2 + length]


def cut_hz(sci: str | None) -> float:
    """Lowest pitch that can be this species' voice (half the lowest pitch the identifier needs; 250 Hz if unknown)."""
    b = _json("needs.json").get(sci or "")
    return float(min(max(0.5 * b[0], 200.0), 1500.0)) if b else 250.0


def _cond(sci: str | None) -> tuple[np.ndarray, bool]:
    p = _json("profiles.json").get(sci or "")
    if p is None:
        return np.zeros((1, NPROF + 1), np.float32), False
    return np.r_[(np.log10(np.asarray(p) + 1e-3) + 1.5) / 1.5, 1.0].astype(np.float32)[None], True


def gains(Z: np.ndarray, sci: str | None) -> tuple[np.ndarray, bool]:
    """The separator's gain 0..1 for every instant and pitch (frames x 513), before any decisiveness."""
    c = np.maximum(np.abs(Z[:, :NB]), 1e-7) ** COMP
    norm = c.mean() + 1e-7
    q = np.quantile(c, 0.3, axis=0)[None, :] / norm
    fc = np.linspace(-1, 1, NB)[None, :]
    x = np.stack([c / norm, np.broadcast_to(q, c.shape), np.broadcast_to(q, c.shape),
                  np.broadcast_to(fc, c.shape)])[None].astype(np.float32)
    cond, told = _cond(sci)
    m = _session("sep_h.onnx").run(None, {"x": x, "cond": cond})[0][0].astype(np.float64)     # frames x 256
    tail = m[:, -32:].mean(1, keepdims=True) * np.linspace(1, 0, Z.shape[1] - NB)[None, :]    # fade out above 12 kHz
    return np.concatenate([m, tail], 1), told


def _slide(v: np.ndarray, k: int, fn, fill: float) -> np.ndarray:
    return fn(np.lib.stride_tricks.sliding_window_view(np.pad(v, k // 2, constant_values=fill), k), axis=1)


def note_gate(B: np.ndarray, thr: float, ratio: float, depth: float) -> np.ndarray:
    """Per-instant gain: full where the bird part is within thr dB of the clip's loudest note, fading below that.
    A 50 ms hold each side keeps the starts and tails of notes; edges are smoothed so nothing clicks."""
    e = np.convolve((np.abs(B) ** 2).sum(1), np.ones(5) / 5, "same")
    lev = 10 * np.log10(e / (np.quantile(e, 0.995) + 1e-30) + 1e-12)
    lev = _slide(lev, 19, np.max, -np.inf)
    g_db = -np.minimum(np.maximum(-thr - lev, 0) * ratio, depth)
    g_db = np.convolve(g_db, np.ones(9) / 9, "same")
    return 10 ** (g_db / 20)


def level(x: np.ndarray, target_db: float = -3.0, max_gain_db: float = 40.0) -> np.ndarray:
    """Bring the loudest moments to target_db, limit softly, fade the ends (same as the older cleaner)."""
    ref = max(np.percentile(np.abs(x), 99.97), 1e-9)
    y = x * 10 ** (min(target_db - 20 * np.log10(ref), max_gain_db) / 20)
    knee, top = 0.7, 0.89
    over = np.abs(y) > knee
    y[over] = np.sign(y[over]) * (knee + (top - knee) * np.tanh((np.abs(y[over]) - knee) / (top - knee)))
    fade = int(0.04 * SR)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    y[:fade] *= ramp
    y[-fade:] *= ramp[::-1]
    return y


def render(Z: np.ndarray, full: np.ndarray, sci: str | None, length: int, power: float, thr: float | None,
           ratio: float, depth: float) -> tuple[np.ndarray, float]:
    cut = cut_hz(sci)
    B = Z * (full ** power) * (np.clip((F - 0.8 * cut) / (0.2 * cut), 0, 1) ** 2)[None, :]
    sounding = 1.0
    if thr is not None:
        g = note_gate(B, thr, ratio, depth)
        B = B * g[:, None]
        sounding = float((g > 0.5).mean())
    return level(istft(B, length)), sounding


# ------------------------------------------------------------------ the station's identifier, as a referee
def _labels() -> dict:
    if "labels" not in _cache:
        with open(os.path.join(MODELS, "v3_labels.txt")) as f:
            _cache["labels"] = {l.strip().split("_")[0]: i for i, l in enumerate(f)}
    return _cache["labels"]


def referee_index(sci: str | None) -> int | None:
    try:
        lab = _labels()
        return lab.get(sci or "", lab.get(RENAME.get(sci or "", ""), None))
    except OSError:
        return None


def to32(x: np.ndarray) -> np.ndarray:
    """48 kHz -> 32 kHz by cutting the spectrum (exact, no scipy needed)."""
    n = len(x) // 3 * 3
    X = np.fft.rfft(np.asarray(x[:n], np.float64))
    return (np.fft.irfft(X[: n // 3 + 1], n // 3 * 2) * (2.0 / 3.0)).astype(np.float32)


def confidence(y48: np.ndarray, i: int, hop_s: float = 2.5) -> float:
    """How sure the identifier is that species i is in this clip (best 5 s window)."""
    s = _session("v3.onnx")
    x = to32(y48)
    win, hop = 5 * 32000, int(hop_s * 32000)
    best = 0.0
    for a in list(range(0, max(len(x) - win, 0) + 1, hop)) or [0]:
        seg = x[a:a + win]
        seg = np.pad(seg, (0, win - len(seg)))[None, :]
        best = max(best, float(s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: seg})[0][0, i]))
    return best


def clean(x: np.ndarray, sci: str | None = None, referee: bool = True) -> tuple[np.ndarray | None, dict]:
    """x: mono float at 48 kHz. Returns (cleaned clip, measurements); the clip is None if the separator lost the bird
    (then the caller should use the older cleaner)."""
    t0 = time.time()
    x = np.asarray(x, np.float64)
    x = x - x.mean()
    x, hinfo = hum.deline(x, info=True)
    t1 = time.time()
    Z = stft(x)
    full, told = gains(Z, sci)
    t2 = time.time()
    info = dict(version=VERSION, species=sci, told=told, mains_hz=hinfo["mains_hz"], cut_hz=round(cut_hz(sci)))
    i = referee_index(sci) if referee else None
    out = {}
    def by_ear() -> tuple[np.ndarray, int, float]:  # no referee: choose by how busy the clip is
        y, sounding = render(Z, full, sci, len(x), *LADDER[0][1:])
        if sounding < BUSY:
            return y, 0, sounding
        y, sounding = render(Z, full, sci, len(x), *LADDER[2][1:])
        return y, 2, sounding

    if i is None:
        y, pick, sounding = by_ear()
        info.update(setting=LADDER[pick][0], sounding=round(sounding, 3), referee=None)
    else:
        plain = confidence(level(x.copy()), i)
        last = len(LADDER) - 1
        out[last] = render(Z, full, sci, len(x), *LADDER[last][1:])
        conf = {last: confidence(out[last][0], i)}
        pick = last
        for k in range(last):                       # most decisive first; stop at the first that keeps the bird
            out[k] = render(Z, full, sci, len(x), *LADDER[k][1:])
            conf[k] = confidence(out[k][0], i)
            if conf[k] >= max(conf.values()) - KEEP:
                pick = k
                break
        best = max(conf.values())
        info.update(referee_plain=round(plain, 3), tried={LADDER[k][0]: round(v, 3) for k, v in sorted(conf.items())})
        if best < LOST * plain and plain >= BLIND:
            for name, pw in RESCUE:                 # rescue rungs: a lighter touch of the same mask, tried only here
                yr, sr = render(Z, full, sci, len(x), pw, None, 0.0, 0.0)
                cr = confidence(yr, i)
                info["tried"][name] = round(cr, 3)
                if cr >= LOST * plain:
                    info.update(setting=name, sounding=round(sr, 3), referee=round(cr, 3), rescued=True,
                                seconds=round(time.time() - t0, 1))
                    return yr.astype(np.float32), info
            info.update(setting="lost", lost=True, seconds=round(time.time() - t0, 1))
            return None, info
        if best < BLIND:                            # the identifier cannot hear this bird in the saved clip at all
            y, pick, sounding = by_ear()
            info.update(setting=LADDER[pick][0], sounding=round(sounding, 3), referee=None, referee_blind=True)
        else:
            y = out[pick][0]
            info.update(setting=LADDER[pick][0], sounding=round(out[pick][1], 3), referee=round(conf[pick], 3))
    info.update(seconds=round(time.time() - t0, 1), t_buzz=round(t1 - t0, 1), t_separator=round(t2 - t1, 1))
    return y.astype(np.float32), info


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    sci = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
    y, info = clean(np.fromfile(src, np.float32), sci)
    if y is not None:
        y.tofile(dst)
    print(json.dumps(info))
    sys.exit(0 if y is not None else 3)
