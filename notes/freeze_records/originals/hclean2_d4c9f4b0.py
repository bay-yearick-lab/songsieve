"""SongSieve selection, revised (research copy; app/hclean.py and hx/hclean.py are unchanged).

Same enhancer, same four settings, same acceptance rule. What changes is what happens OUTSIDE the operating range,
i.e. when the verifier does not detect the given species in the unprocessed clip (confidence under BLIND):
  verified       the verifier detects the given species: identical to hclean.clean (no result changes).
  self-labeled   it does not, but it detects another species at BLIND or more: the clip is enhanced and verified
                 against THAT species (the verifier's own top detection among animal labels), so a wrong label
                 cannot cost the bird that is actually present.
  minimal        the verifier detects no species at all: there is nothing to verify, so only the weakest setting is
                 applied and the loudness gain is the one the UNPROCESSED clip would receive (the residue of an
                 empty clip is not amplified).
"""
from __future__ import annotations
import os
import numpy as np
import hclean as H
import hum


def scores(y48: np.ndarray) -> np.ndarray:
    """Verifier confidence for every label: maximum over 5 s windows (as H.confidence does for one label)."""
    s = H._session("v3.onnx"); on, inn = s.get_outputs()[0].name, s.get_inputs()[0].name
    x = H.to32(y48); win, hop = 5 * 32000, int(2.5 * 32000); best = None
    for a in list(range(0, max(len(x) - win, 0) + 1, hop)) or [0]:
        seg = x[a:a + win]; seg = np.pad(seg, (0, win - len(seg)))[None, :]
        p = s.run([on], {inn: seg})[0][0]; best = p if best is None else np.maximum(best, p)
    return best


def _animals() -> list[tuple[int, str]]:
    if "animals" not in H._cache:
        import os
        with open(os.path.join(H.MODELS, "v3_labels.txt")) as f:
            H._cache["animals"] = [(k, l.split("_")[0]) for k, l in enumerate(f) if " " in l.split("_")[0]]     # binomial names; drops Engine, Siren, ...
    return H._cache["animals"]


def level_ref(y: np.ndarray, xref: np.ndarray, target_db: float = -3.0, max_gain_db: float = 40.0) -> np.ndarray:
    """H.level, but the gain is the one the reference clip (the unprocessed input) would receive."""
    ref = max(np.percentile(np.abs(xref), 99.97), 1e-9)
    y = y * 10 ** (min(target_db - 20 * np.log10(ref), max_gain_db) / 20)
    knee, top = 0.7, 0.89; over = np.abs(y) > knee
    y[over] = np.sign(y[over]) * (knee + (top - knee) * np.tanh((np.abs(y[over]) - knee) / (top - knee)))
    fade = int(0.04 * H.SR); ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    y[:fade] *= ramp; y[-fade:] *= ramp[::-1]
    return y


def raw(Z, full, sci, length, k):
    """Setting k of the ladder before the loudness step."""
    _, power, thr, ratio, depth = H.LADDER[k]; cut = H.cut_hz(sci)
    B = Z * (full ** power) * (np.clip((H.F - 0.8 * cut) / (0.2 * cut), 0, 1) ** 2)[None, :]
    if thr is not None: B = B * H.note_gate(B, thr, ratio, depth)[:, None]
    return H.istft(B, length)


def clean2(x: np.ndarray, sci: str | None, minimal_setting: int = len(H.LADDER) - 1):
    x0 = np.asarray(x, np.float64); x0 = x0 - x0.mean()
    xd = hum.deline(x0); xd = xd[0] if isinstance(xd, tuple) else xd
    p0 = scores(H.level(xd.copy())); i = H.referee_index(sci)
    if i is not None and p0[i] >= H.BLIND:
        y, info = H.clean(x0, sci); info.update(mode="verified", verified_species=sci); return y, info
    k, name = max(_animals(), key=lambda t: p0[t[0]])
    if p0[k] >= H.BLIND:
        y, info = H.clean(x0, name); info.update(mode="self-labeled", verified_species=name, given_species=sci, given_conf=None if i is None else round(float(p0[i]), 3)); return y, info
    Z = H.stft(xd); full, told = H.gains(Z, sci)
    y = level_ref(raw(Z, full, sci, len(x0), minimal_setting), xd)
    return y.astype(np.float32), dict(mode="minimal", setting=H.LADDER[minimal_setting][0], verified_species=None, given_species=sci, told=told, top_conf=round(float(p0[k]), 3))


# ------------------------------------------------------------------ SongSieve, revised selection (jury, floors, identity)
FLOORS = (-30, -24, -18, -12, -6)
# candidates, most suppression first: ("S", k) = setting k of the mask; ("F", dB) = S1 with the line-removed input mixed back in at that level
HOLD = (0.25, 0.5, 0.8)    # operating thresholds: a detection never falls below one of these that it met in the unprocessed clip
SELF = 0.5                 # a label the system assigns itself must be a confident detection
LADDER3 = (("S", 0), ("S", 1), ("S", 2), ("F", -30), ("S", 3), ("F", -24), ("F", -18), ("F", -12), ("F", -6))


def _v24(sci):
    import bench as B24
    back = {v: k for k, v in H.RENAME.items()}
    j = B24.IDX.get(sci, B24.IDX.get(back.get(sci, ""), B24.IDX.get(H.RENAME.get(sci, ""))))
    return None if j is None else (lambda y: float(B24.conf(B24.logits(np.asarray(y, np.float32))[0])[:, j].max()))


def jury_for(sci, members=("v3", "v24")):
    """confidence functions of the jury members that know this species"""
    out = {}
    i = H.referee_index(sci)
    if "v3" in members and i is not None: out["v3"] = lambda y: float(H.confidence(np.asarray(y, np.float64), i))
    if "v24" in members:
        f = _v24(sci)
        if f is not None: out["v24"] = f
    return out


GUARD = os.environ.get("SONGSIEVE_GUARD", "clip")   # "window": also keep, in every analysis window, every protected threshold that window met


def jury_windows(sci, members=("v3", "v24")):
    """per-window confidence vectors of the jury members (BirdNET+ v3.0: 5-s windows hop 2.5 s; BirdNET v2.4: 3-s windows hop 1.5 s)"""
    import bench as B24
    out = {}; i = H.referee_index(sci)
    if "v3" in members and i is not None:
        def f3(y, i=i):
            s = H._session("v3.onnx"); x = H.to32(np.asarray(y, np.float64)); win, hop = 5 * 32000, int(2.5 * 32000)
            return np.array([float(s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: np.pad(x[a:a + win], (0, win - len(x[a:a + win])))[None, :]})[0][0, i]) for a in (list(range(0, max(len(x) - win, 0) + 1, hop)) or [0])])
        out["v3"] = f3
    if "v24" in members:
        back = {v: k for k, v in H.RENAME.items()}; j = B24.IDX.get(sci, B24.IDX.get(back.get(sci, ""), B24.IDX.get(H.RENAME.get(sci, ""))))
        if j is not None: out["v24"] = lambda y, j=j: B24.conf(B24.logits(np.asarray(y, np.float32))[0])[:, j]
    return out


def name_of(c): return f"S{c[1] + 1}" if c[0] == "S" else "line-removed" if c[0] == "L" else f"S1_floor{c[1]}"


CODEC = os.environ.get("SONGSIEVE_CODEC", "")      # "aac160": verify each candidate after the AAC round trip the app stores (160 kbit/s, mono, 48 kHz)


def aac_roundtrip(y, rate=160000):
    """encode as the app stores clips (FFmpeg's native AAC encoder, 160 kbit/s) and decode again, aligned to the input"""
    import io, av
    pcm = np.clip(np.asarray(y, np.float64), -1, 1); buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        st = c.add_stream("aac", rate=H.SR); st.bit_rate = rate; st.layout = "mono"
        fr = av.AudioFrame.from_ndarray(pcm.astype(np.float32)[None], format="fltp", layout="mono"); fr.sample_rate = H.SR
        fifo = av.AudioFifo(); fifo.write(fr); n = st.frame_size or 1024
        while fifo.samples >= n:
            for p in st.encode(fifo.read(n)): c.mux(p)
        if fifo.samples:
            for p in st.encode(fifo.read()): c.mux(p)
        for p in st.encode(None): c.mux(p)
    buf.seek(0)
    with av.open(buf) as c: z = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)]).astype(np.float64)
    z = z[1024:]                                              # the encoder's priming delay (1,024 samples; measured on every clip of station/aac_check.json)
    return np.pad(z, (0, max(0, len(pcm) - len(z))))[:len(pcm)]


def clean3(x, sci, members=("v3", "v24"), ladder=LADDER3, _self=False):
    """Returns (clip, info). Everything is referenced to the recording as made (the unprocessed clip, levelled).
    A jury member takes part if it detects the species in the unprocessed clip (confidence >= BLIND). Candidates are
    tried in order of suppression: the nine renderings of `ladder`, then the line-removed clip, then the unprocessed
    clip. The first candidate for which every participating member's confidence is at least its confidence on the
    unprocessed clip minus KEEP is delivered. The unprocessed clip always passes, so the delivered clip never lowers
    a participating member's confidence by more than KEEP: the acceptance rule is the guarantee.
    If no member detects the given species: when the verifier's own top species in the unprocessed clip is a confident
    detection (>= SELF), the procedure runs with that species (self-labeled); otherwise the recording is returned
    unchanged (pass-through). Outside the operating range nothing is altered unless a verifier vouches for it."""
    x0 = np.asarray(x, np.float64); x0 = x0 - x0.mean()
    plain = H.level(x0.copy())
    if GUARD == "window":                                  # clip score = maximum over windows, so one pass gives both
        JW = jury_windows(sci, members); J = {m: (lambda y, f=f: float(np.max(f(y)))) for m, f in JW.items()}
        refw = {m: np.rint(1000 * np.asarray(f(plain), np.float64)).astype(int) for m, f in JW.items()}; ref = {m: float(v.max()) / 1000 for m, v in refw.items()}   # integer thousandths: no float32/float64 ties
    else:
        J = jury_for(sci, members); ref = {m: round(f(plain), 3) for m, f in J.items()}      # confidences enter the rule as reported: three decimals
    say = [m for m in J if ref[m] >= H.BLIND]
    info = dict(species=sci, jury=list(J), ref={m: round(v, 3) for m, v in ref.items()}, say=say)
    if not say:
        if not _self:
            p0 = scores(plain); k, name = max(_animals(), key=lambda t: p0[t[0]])
            if p0[k] >= SELF and name != sci:
                y, i2 = clean3(x, name, members, ladder, _self=True); i2.update(mode="self-labeled", given_species=sci); return y, i2
        info.update(mode="pass-through", setting="unprocessed"); return plain.astype(np.float32), info
    xd = hum.deline(x0); xd = xd[0] if isinstance(xd, tuple) else xd
    Z = H.stft(xd); full, told = H.gains(Z, sci); tried = {}; r0 = None
    need = {m: round(max([ref[m] - H.KEEP] + [h for h in HOLD if ref[m] >= h]), 3) for m in say}     # within the tolerance of the unprocessed clip AND above every operating threshold it met
    for c in tuple(ladder) + (("L", 0),):
        if c[0] == "S": y = H.level(raw(Z, full, sci, len(x0), c[1]))
        elif c[0] == "L": y = H.level(xd.copy())
        else:
            if r0 is None: r0 = raw(Z, full, sci, len(x0), 0)
            y = H.level(r0 + 10 ** (c[1] / 20) * xd)
        ys = aac_roundtrip(y) if CODEC == "aac160" else y                                   # what the verifiers hear: the stored file, when the codec is part of delivery
        if GUARD == "window":
            cw = {m: np.rint(1000 * np.asarray(JW[m](ys), np.float64)).astype(int) for m in say}; cf = {m: float(v.max()) / 1000 for m, v in cw.items()}
            win_ok = all(not ((refw[m] >= int(round(1000 * h))) & (cw[m] < int(round(1000 * h)))).any() for m in say for h in HOLD)
        else:
            cf = {m: round(J[m](ys), 3) for m in say}; win_ok = True
        tried[name_of(c)] = dict(cf)
        if win_ok and all(cf[m] >= need[m] for m in say):
            info.update(mode="verified", setting=name_of(c), told=told, tried=tried); return y.astype(np.float32), info
    info.update(mode="verified", setting="unprocessed", told=told, tried=tried)
    return plain.astype(np.float32), info
