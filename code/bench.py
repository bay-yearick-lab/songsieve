"""Offline BirdNET bench: the exact model the station runs, scored the way BirdNET-Go scores it."""
import wave, numpy as np, onnxruntime as ort
SR = 48000; WIN = 3 * SR
LABELS = [l.strip() for l in open(__file__.rsplit("/",1)[0] + "/models/labels_sci.txt")]
IDX = {s: i for i, s in enumerate(LABELS)}
_so = ort.SessionOptions(); _so.intra_op_num_threads = int(__import__("os").environ.get("OMP_NUM_THREADS", 4)); _so.log_severity_level = 3
SESS = ort.InferenceSession(__file__.rsplit("/",1)[0] + "/models/BirdNET_INT8_ARM.onnx", _so, providers=["CPUExecutionProvider"])
def load(p):
    w = wave.open(p); assert w.getframerate() == SR and w.getnchannels() == 1
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
def logits(x, hop=1.5):
    """x: mono 48 kHz float. Returns (n_windows, 6522) raw model output for 3 s windows every hop s."""
    h = int(hop * SR); starts = list(range(0, max(len(x) - WIN, 0) + 1, h)) or [0]
    batch = np.stack([np.pad(x[s:s + WIN], (0, max(0, WIN - len(x[s:s + WIN])))) for s in starts]).astype(np.float32)
    out = np.concatenate([SESS.run(None, {"input": batch[i:i + 16]})[0] for i in range(0, len(batch), 16)])
    return out, np.array(starts) / SR
def conf(lg, sensitivity=1.0):
    return 1 / (1 + np.exp(-sensitivity * lg))
if __name__ == "__main__":
    import sys, glob
    for p in sorted(glob.glob("audio/*.wav")):
        x = load(p); lg, t = logits(x, 0.5); print(p.split("/")[-1][:40], "raw output range %.2f..%.2f" % (lg.min(), lg.max()))
        c = conf(lg)
        top = np.argsort(c.max(0))[::-1][:4]
        print("   ", " | ".join("%s %.2f@%.1fs" % (LABELS[i], c[:, i].max(), t[c[:, i].argmax()]) for i in top))
