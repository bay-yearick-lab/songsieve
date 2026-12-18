"""Static-buzz remover for playback. The station's recordings carry very fine, steady lines: every multiple of the mains
(~60.02 Hz, wandering by hundredths of a Hz) up to 8 kHz and beyond, plus a few electronic tones. Each line is far
narrower than 1 Hz, so they only show up when 5 seconds of sound are analysed at once (0.18 Hz resolution); the
1/50 s analysis a noise filter or the separator uses cannot see them, which is why they survived every cleaner so far.
Rule: a pitch that stays above its neighbours (+-3 Hz) through the clip is a machine line; in every 5 s window it is
turned down to the level of those neighbours. A bird never holds a pitch to a fraction of a Hz for seconds, and a bird
note that crosses a line is as loud in the neighbours as on the line, so it passes untouched. numpy only (runs on the Pi)."""
import numpy as np
SR = 48000
def _slide_med(v, k):
    p = np.pad(v, k // 2, mode="reflect"); return np.median(np.lib.stride_tricks.sliding_window_view(p, k), axis=1)
def deline(x, n=1 << 18, over_db=6.0, top_hz=20000.0, info=False):
    x = np.asarray(x, np.float64); L = len(x); hop = n // 4; w = np.hanning(n + 1)[:n]; pad = n - hop; xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + (-(L + pad)) % hop + hop)])
    starts = range(0, len(xp) - n + 1, hop); Z = np.stack([np.fft.rfft(xp[s:s + n] * w) for s in starts]); top = int(top_hz / (SR / n)); P = np.abs(Z[:, :top]) ** 2
    full = [i for i, s in enumerate(starts) if s >= pad - hop and s + n <= pad + L + hop] or list(range(len(Z)))             # windows that are (almost) full of real sound
    avg = np.median(P[full], axis=0) if len(full) >= 3 else P[full].mean(0); loc = _slide_med(avg, 33); df = SR / n; r = avg / (loc + 1e-30); line = r > 10 ** (over_db / 10); line = line | np.roll(line, 1) | np.roll(line, -1)        # any steady fine line (fan and electronics tones)
    ks = np.arange(4, 71); best = max((float(np.mean(r[np.rint(ks * f0 / df).astype(int)])), f0) for f0 in np.arange(59.90, 60.1001, 0.0005)); mains = None
    if best[0] > 1.5:                                                    # mains buzz present: treat every multiple, widening with pitch because the mains wanders by thousandths of a Hz
        mains = best[1]
        for k in range(2, int(top * df / mains)):
            c = k * mains / df; h = 1 + int(np.ceil(k * 0.003 / df)); line[max(int(round(c)) - h, 0): int(round(c)) + h + 1] = True
    line[: int(100 / df)] = False; G = np.ones_like(P)
    for i in range(len(Z)):
        p = P[i]; q = np.where(line, np.nan, p); ql = np.nanmedian(np.lib.stride_tricks.sliding_window_view(np.pad(q, 16, mode="reflect"), 33), axis=1) / np.log(2)   # neighbours' mean level
        G[i] = np.where(line & (p > ql), np.sqrt(np.nan_to_num(ql, nan=0.0) / (p + 1e-30)), 1.0)
    Z[:, :top] *= G; out = np.zeros(len(xp)); norm = np.zeros(len(xp))
    for i, s in enumerate(starts): out[s:s + n] += np.fft.irfft(Z[i], n) * w; norm[s:s + n] += w * w
    y = (out / np.maximum(norm, 1e-9))[pad:pad + L]
    return (y, dict(lines=int(line.sum()), share=float(line.mean()), mains_hz=mains, mains_score_db=round(10 * np.log10(best[0]), 1))) if info else y
