"""Google Perch v2 (Apache-2.0; ONNX conversion, sha256 bf0c8467...) as a third classifier, unrelated to BirdNET:
different authors, architecture and training data. It takes no part in training, conditioning or selection.

Input: 5 s at 32 kHz. A 15 s clip is scored in 5 s windows with a 2.5 s hop; each window is peak-normalized to 0.25,
as Perch's own pipeline does, so the score does not depend on playback level.
  logits(y48)        (windows, 14795) raw logits
  score(y48, sci)    dict: logit (max over windows), prob (sigmoid of it), top1 (species is the top class in some window),
                     rank (best rank over windows, 1 = top)
"""
import os
import numpy as np
from scipy.signal import resample_poly
D = os.environ.get("SONGSIEVE_PERCH_DIR", "models/perch/")
_c = {}
ALT = {}          # filled by callers that know alternative scientific names (BirdNET taxonomy -> iNaturalist taxonomy)


def _s():
    if "s" not in _c:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = int(os.environ.get("PERCH_THREADS", "2")); o.inter_op_num_threads = 1
        o.log_severity_level = 3; prov = ["CPUExecutionProvider"]
        if os.environ.get("SONGSIEVE_GPU"):
            try: ort.preload_dlls()
            except Exception: pass
            prov = [("CUDAExecutionProvider", {"use_tf32": "0", "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"}), "CPUExecutionProvider"]     # TF32 off: logits equal the CPU's to 1e-5
        _c["s"] = ort.InferenceSession(D + "perch_v2.onnx", o, providers=prov)
        L = open(D + "perch_v2_labels.txt").read().splitlines()[1:]; assert len(L) == 14795
        _c["idx"] = {n: k for k, n in enumerate(L)}; _c["labels"] = L
    return _c["s"]


def index(sci):
    _s(); I = _c["idx"]
    for n in (sci, ALT.get(sci)):
        if n in I: return I[n]
    return None


def logits(y48):
    s = _s(); y = resample_poly(np.asarray(y48, np.float64), 2, 3); n = 160000
    if len(y) < n: y = np.pad(y, (0, n - len(y)))
    W = np.stack([y[a:a + n] for a in range(0, len(y) - n + 1, 80000)]).astype(np.float32)
    W = W * (0.25 / np.maximum(np.abs(W).max(1, keepdims=True), 1e-9))
    return s.run(["label"], {"inputs": W})[0]


def score(y48, sci):
    k = index(sci)
    if k is None: return None
    Lg = logits(y48); v = Lg[:, k]; rank = int((Lg > v[:, None]).sum(1).min()) + 1
    m = float(v.max())
    return dict(logit=round(m, 3), prob=round(float(1 / (1 + np.exp(-m))), 3), top1=bool(rank == 1), rank=rank)
