"""Draw Figures 1 and 4–7, Figure S1 and the four listening examples."""

from datetime import datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import sys

import sne_stats as field
import win_replay as guard

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path[:0] = [str(field.ROOT / "code" / d) for d in ("hx", "frozen", "")]
import hclean as mask
import hclean2 as selector
import hum

mask.MODELS = str(field.ROOT / "model")
BLUE, RED, DARK, GRAY = "#14588B", "#B4472B", "#202F3A", "#536572"
LIGHT = "#CED8DE"
plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.55,
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "legend.frameon": False,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Serif",
        "mathtext.sf": "Liberation Serif",
        "mathtext.it": "Liberation Serif:italic",
        "mathtext.bf": "Liberation Serif:bold",
        "mathtext.bfit": "Liberation Serif:italic:bold",
        "mathtext.cal": "Liberation Serif",
        "mathtext.tt": "Liberation Mono",
        "mathtext.fallback": None,
        "axes.axisbelow": True,
    }
)


def candidate_scores():
    rows = json.loads((field.ROOT / "results/ext/cand_win_ext.json").read_text())
    return {r["method"]: r for r in rows if r["key"] == 10}


def powdermill():
    """Render both policies and return the gain and line-removed STFT."""
    candidates = candidate_scores()
    ref = candidates["plain"]
    chosen = [
        next((m for m in guard.LAD if guard.ok(candidates[m], ref, guard.Q, rule)), "plain")
        for rule in ("clip", "window")
    ]
    if chosen != ["S1_floor-30", "S1_floor-18"] or ref["sci"] != "Baeolophus bicolor":
        raise ValueError("Powdermill example does not match the Figure 1 caption")
    sr, samples = wavfile.read(HERE / "powdermill_0010.wav")
    if sr != 44100 or samples.shape != (15 * sr,) or samples.dtype != np.int16:
        raise ValueError("Expected 15 s of mono PCM16 at 44.1 kHz")
    x = resample_poly(samples / 32768.0, 160, 147).astype(np.float32).astype(float)
    x -= x.mean()
    clean = hum.deline(x)
    z = mask.stft(clean)
    gains, _ = mask.gains(z, ref["sci"])
    s1 = selector.raw(z, gains, ref["sci"], len(x), 0)
    outputs = [(ref, mask.level(x.copy()))]
    for method in chosen:
        db = int(method.split("floor")[1])
        outputs.append((candidates[method], mask.level(s1 + 10 ** (db / 20) * clean)))
    return outputs, gains, z


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def report(name):
    return json.loads((OUT / (name + ".json")).read_text())


def plate(h):
    """Set layout in points at the manuscript text width."""
    fig = plt.figure(figsize=(6.5, h / 72))

    def axes(x, y, w, height):
        return fig.add_axes((x / 468, 1 - (y + height) / h, w / 468, height / h))

    def label(x, y, text, size=9, align="left", bold=False, c=DARK, **k):
        fig.text(
            x / 468,
            1 - y / h,
            text,
            fontsize=size,
            ha=align,
            va="center",
            weight="bold" if bold else "normal",
            color=c,
            **k,
        )

    return fig, axes, label


def audio_examples(outputs, z, gains):
    """Render each 48 kHz normalized signal as lossless PCM24, without further leveling."""
    import wave

    (ref, original), (_, clip), (_, positive) = outputs
    s1 = mask.level(selector.raw(z, gains, ref["sci"], len(original), 0))
    for n, (name, signal) in enumerate(
        zip(("original", "strongest", "clip", "window"), (original, s1, clip, positive), strict=True), 1
    ):
        if signal.shape != (15 * 48000,) or not np.all(np.abs(signal) < 1):
            raise ValueError(name)
        pcm = np.round(signal * 2**23).astype("<i4").view("u1").reshape(-1, 4)[:, :3]
        path = OUT / f"Audio_S{n}_{name}.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 3, 48000, 0, "NONE", "not compressed"))
            w.writeframes(pcm.tobytes())
        rate, encoded = wavfile.read(path)
        if rate != 48000 or np.max(np.abs(signal - encoded / 2**31)) > 2**-24:
            raise ValueError("Unexpected quantization")


def chain():
    outputs, gains, z = powdermill()
    audio_examples(outputs, z, gains)
    fig, axes, label = plate(369)
    centers = np.arange(1.5, 15, 1.5)
    original = np.array(outputs[0][0]["win24"]) >= 0.8
    names = [
        "(a)  Original recording",
        r"(b)  Clip protection  $\mathbfit{F}_{\mathbf{-30}}$",
        r"(c)  Positive-window protection  $\mathbfit{F}_{\mathbf{-18}}$",
    ]
    for i, (row, signal) in enumerate(outputs):
        top = 21 + 116 * i
        vals = np.array(row["win24"])
        hits = vals >= 0.8
        kept = (original & hits).sum()
        counts = (
            f"{hits.sum()} positive windows"
            if i == 0
            else f"{kept} of 2 retained, {(hits & ~original).sum()} added"
        )
        label(33, top - 12, names[i], 10, bold=True)
        label(347, top - 12, counts, 9.3, "right", True, RED if i == 1 else BLUE)
        label(411, top - 12, "Focal call" if not i else "Same interval", 9, "center")
        mag = np.abs(mask.stft(signal)[:, :172]).T
        if not i:
            peak = mag.max()
        db = 20 * np.log10(np.maximum(mag / peak, 1e-6))
        spec = axes(33, top, 314, 59)
        detail = axes(365, top, 92, 59)
        dt = mask.HOP / mask.SR
        df = mask.SR / mask.N / 1000
        for a in (spec, detail):
            im = a.imshow(
                db,
                extent=(-dt / 2, (mag.shape[1] - 0.5) * dt, -df / 2, 171.5 * df),
                origin="lower",
                aspect="auto",
                vmin=-66,
                vmax=0,
                cmap="gray",
                interpolation="antialiased",
            )
        spec.set(xlim=(0, 15), ylim=(0, 8), xticks=[], yticks=[0, 4, 8])
        spec.set_ylabel("kHz")
        x, y, w, h = 5.5261, 2.0023, 0.9478, 1.2145
        for c, lw in [(DARK, 1.45), ("#ffcb62", 0.85)]:
            spec.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=lw))
        detail.set(xlim=(x, x + w), ylim=(y, y + h), xticks=[], yticks=[])
        scores = axes(33, top + 65, 314, 23)
        scores.bar(centers, vals, width=0.92, color=np.where(hits, BLUE, "#cbd5da"))
        scores.bar(
            centers[original], vals[original], width=0.92, fc="none", ec=RED if i == 1 else DARK, lw=1
        )
        scores.axhline(0.8, ls=(0, (3, 2)), lw=0.75, color=DARK)
        scores.set(
            xlim=(0, 15),
            ylim=(0, 1.04),
            xticks=range(0, 16, 3),
            yticks=[0, 0.8],
            yticklabels=["0", "0.8"],
        )
        scores.tick_params(labelbottom=i == 2, bottom=i == 2, labelsize=8)
        if i == 2:
            scores.set_xlabel("Time and window center (s)")
        if i == 0:
            label(411, top + 70, "BirdNET v2.4", 9, "center", True)
            label(411, top + 83, "3 s windows", 8.5, "center")
        if i == 1:
            label(411, top + 70, "5.53–6.47 s", 8.5, "center")
            label(411, top + 83, "2.00–3.22 kHz", 8.5, "center")
        if i == 2:
            cb = fig.colorbar(
                im, cax=axes(368, top + 68, 86, 6), orientation="horizontal", ticks=[-66, -33, 0]
            )
            cb.ax.tick_params(labelsize=8)
            label(411, top + 100, "Relative level (dB)", 8.5, "center")
    save(fig, "Figure_1")


def strip(a, lim, ticks, n):
    a.set(xlim=lim, xticks=ticks, ylim=(n - 0.5, -0.5), yticks=[])
    a.spines["left"].set_visible(False)
    a.grid(axis="x", lw=0.45, color=LIGHT)
    a.tick_params(labelsize=8.5)


def field_comparison():
    data = report("workflows")
    follow = report("followup")
    fig, axes, label = plate(297)
    label(1, 8, "(a)  Perch matches gained and lost relative to the original recording", 10.5, bold=True)
    label(1, 28, "Survey", 9, bold=True)
    label(215, 28, "Change in matched detections", 9, "center", True)
    for j, t in enumerate(("Lost", "Gained", "Net")):
        label(366 + 48 * j, 28, t, 9, "right", True)
    a = axes(100, 38, 230, 62)
    strip(a, (-155, 550), [-100, 0, 200, 400], 3)
    a.axvline(0, c=GRAY, lw=0.7)
    for j, (key, name) in enumerate(
        [("ssw", "Sapsucker Woods"), ("pm", "Powdermill"), ("sne", "Sierra Nevada")]
    ):
        r = data[key]["arms"]["SongSieve"]
        y = 38 + (j + 0.5) * 62 / 3
        label(1, y, name)
        for k, (v, c) in enumerate([(-r["lost"], RED), (r["gained"], BLUE)]):
            a.barh(j, v, height=0.54, color=c)
            label(366 + 48 * k, y, str(abs(v)), 9, "right", False, c)
        label(462, y, f"{r['gained'] - r['lost']:+d}", 9.5, "right", True)
    label(1, 136, "(b)  Perch matches with SongSieve minus matches with each gate", 10.5, bold=True)
    label(1, 156, "Gate options", 9, bold=True)
    for j, (key, title) in enumerate([("ssw", "Sapsucker Woods"), ("sne", "Sierra Nevada")]):
        start = 126 + j * 173
        label(start + 76, 156, title, 9.5, "center", True)
        a = axes(start, 165, 157, 110)
        strip(a, (-50, 138), [-50, 0, 50, 100], 6.5)
        a.axvline(0, c=GRAY, lw=0.85)
        a.axhline(2.75, c=LIGHT, lw=0.6)
        for g, gate in enumerate(("nr_stat", "nr_ns")):
            for k, opt in enumerate(("original", "raw", "line")):
                pos = 3.5 * g + k
                y = 165 + (pos + 0.5) * 110 / 6.5
                if j == 0:
                    label(1, y, ("Stationary", "Non-stat.")[g] if k == 0 else "", 8.8, bold=True)
                    label(
                        52,
                        y,
                        ("6, raw", "9, raw", "9, line-removed")[k],
                        8.5,
                        bold=k == 2,
                        c=BLUE if k == 2 else GRAY,
                    )
                r = follow[key]["comparisons"][gate][opt]
                pt = r["difference"]
                lo, hi = r["ci"]
                color = BLUE if k == 2 else GRAY
                a.errorbar(
                    pt,
                    pos,
                    xerr=[[pt - lo], [hi - pt]],
                    color=color,
                    mfc=color if k == 2 else "white",
                    fmt="o",
                    ms=5,
                    lw=1.1,
                    capsize=2,
                )
                if k == 2:
                    a.text(
                        135,
                        pos,
                        f"{pt:+d}".replace("-", "−"),
                        ha="right",
                        va="center",
                        c=BLUE,
                        weight="bold",
                    )
    save(fig, "Figure_4")


def acoustic():
    data = report("acoustic")["full"]
    # Interval endpoints from Table 2, yields with the 20 dB criterion from Table S (coverage).
    arms = [
        ("SongSieve", "SongSieve", 4.99, 7.42, 46.7),
        ("Stationary gate", "nr_stat", 7.12, 8.88, 39.8),
        ("Non-stationary gate", "nr_ns", 9.09, 11.34, 17.6),
        ("Spectral subtraction", "specsub", 0.77, 1.06, 0),
        ("Biodenoising", "biodenoising", 3.56, 5.20, 1.7),
        ("Bird MixIT", "mixit4_best", 4.72, 7.62, 39.1),
    ]
    fig, axes, label = plate(208)
    aa, bb, cc = [axes(x, 36, 100, 133) for x in (97, 226, 357)]
    for a, x, t, sub, lim, ticks in zip(
        [aa, bb, cc],
        [147, 276, 407],
        ["(a)  Between calls", "(b)  Within calls", "(c)  Verified yield"],
        ["Suppression (dB)", "In-call gain (dB)", "Eligible clips (%)"],
        [(0, 60), (0, 12), (-2, 62)],
        [range(0, 61, 20), range(0, 13, 3), range(0, 61, 20)],
        strict=True,
    ):
        label(x, 8, t, 10, "center", True)
        label(x, 23, sub, 9, "center")
        strip(a, lim, ticks, 6)
    for i, (name, key, lo, hi, strict) in enumerate(arms):
        r = data[key + ":loop"]
        c = GRAY if i else BLUE
        label(1, 36 + (i + 0.5) * 133 / 6, name, 9, bold=i == 0, c=c)
        bg = r["suppression_db"]
        aa.barh(i, bg, height=0.44, color=c)
        aa.text(bg + 1.6, i, f"{bg:.1f}", va="center", c=c, weight="bold" if not i else "normal")
        g = r["gain_db"]
        bb.errorbar(g, i, xerr=[[g - lo], [hi - g]], color=c, fmt="o", ms=5, lw=1.2, capsize=2)
        y = r["yield_pct"]
        cc.plot([strict, y], [i, i], "-", color=c, lw=1.2)
        cc.plot(y, i, "o", mec=c, mfc="white", ms=6)
        cc.plot(strict, i, "o", color=c, ms=5)
    cc.legend(
        [
            plt.Line2D([], [], marker="o", mfc=face, mec=GRAY, ls="none", ms=5)
            for face in ["white", GRAY]
        ],
        ["Verified yield", "Plus ≥20 dB suppression"],
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.09, -0.30),
        handlelength=0.7,
        columnspacing=1.35,
        fontsize=8.8,
    )
    save(fig, "Figure_5")


def timing():
    data = report("grid")
    fig, axes, label = plate(245)
    label(1, 8, "(a)  Changes in window decisions at the 0.8 threshold", 10.5, bold=True)
    for x, t in [
        (123, "Clip rule"),
        (179, "Refined"),
        (300, "Reduction (%)"),
        (420, "Clips with masks"),
    ]:
        label(x, 29, t, 9, "center", True)
    a = axes(222, 39, 130, 71)
    strip(a, (0, 90), [0, 20, 40, 60, 80], 3)
    for i, (ds, site, n) in enumerate(
        [
            ("powdermill", "Powdermill", 429),
            ("mixtures", "Mixtures", 289),
            ("transfer", "Sapsucker Woods\n(9 new dates)", 204),
        ]
    ):
        record = data[ds]
        rc, rr = [record["rules"][k] for k in ("clip", "refine")]
        count = rc["enhanced"]
        assert count == rr["enhanced"]
        u, v = [s["edits"] if "edits" in s else s["lost"] + s["gained"] for s in (rc, rr)]
        lo, hi = record["reduction_ci"]
        p = 100 * (1 - v / u)
        y = 39 + (i + 0.5) * 71 / 3
        label(1, y, site, 9.2)
        label(123, y, str(u), 9.5, "center")
        label(179, y, str(v), 9.5, "center", True, BLUE)
        label(422, y, f"{count} of {n}", 9.5, "center")
        a.errorbar(p, i, xerr=[[p - lo], [hi - p]], color=BLUE, fmt="o", ms=5, lw=1.25, capsize=2)
        label(374, y, f"{p:.1f}", 9, "right", True, BLUE)
    label(1, 146, "(b)  Acoustic cost of timing refinement", 10.5, bold=True)
    for i, (ds, t, metric, lim) in enumerate(
        [
            ("powdermill", "Powdermill", "Target-to-background improvement", 10),
            ("mixtures", "Mixtures", "Between-call suppression", 55),
        ]
    ):
        x = 29 + 235 * i
        b = axes(x + 5, 181, 169, 34)
        label(x + 90, 164, metric + " (dB)", 9.5, "center", True)
        strip(b, (0, lim), range(0, lim + 1, 2 + 8 * i), 1)
        label(x + 90, 239, t, 9, "center")
        first, second = [data[ds]["rules"][k]["median_db"] for k in ("clip", "refine")]
        b.plot([first, second], [0, 0], color=GRAY, lw=1.4)
        for val, side, c, txt in [(first, 1, DARK, "Clip"), (second, -1, BLUE, "Refined")]:
            b.plot(val, 0, "o", mfc="white" if side == 1 else c, mec=c, ms=6, mew=1.25)
            b.annotate(
                f"{txt}  {val:.1f}",
                (val, 0),
                xytext=(0, 10 * side),
                textcoords="offset points",
                va="center",
                ha="center",
                color=c,
                weight="bold" if side == -1 else "normal",
            )
    save(fig, "Figure_6")


def observation():
    # Counts from the component experiment (Supplementary Table, tab:obsmech).
    fig, axes, label = plate(224)
    for j, (title, n, base, series) in enumerate(
        [
            (
                "(a)  Controlled mixtures",
                289,
                190,
                [
                    ("Recording", [214, 230, 234, 248, 258]),
                    ("Call", [231, 233, 250, 258, 267]),
                    ("Background", [197, 196, 184, 176, 159]),
                ],
            ),
            (
                "(b)  Powdermill excerpts",
                429,
                120,
                [
                    ("Recording", [188, 228, 259, 292, 322]),
                    ("Noise", [142, 152, 169, 154, 120]),
                    ("Other site", [np.nan, np.nan, 136, 139, 131]),
                ],
            ),
        ]
    ):
        x = 33 + j * 228
        a = axes(x, 25, 195, 135)
        label(x, 8, title + "  " + f"(n = {n})", 10, bold=True)
        a.set(
            ylim=(20, 100),
            yticks=range(20, 101, 20),
            xlim=(-31.5, -4.5),
            xticks=np.arange(-30, 0, 6),
            xlabel="Added level (dB)",
        )
        if j == 0:
            a.set_ylabel("Clips accepted (%)")
        a.grid(axis="y", lw=0.45, color=LIGHT)
        for i, (name, ns) in enumerate(series):
            p = np.array(ns) / n
            z = 1.95996398454
            den = 1 + z * z / n
            center = (p + z * z / (2 * n)) / den
            half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
            levels = np.arange(-30, 0, 6)
            c = [BLUE, DARK, RED][i]
            a.fill_between(
                levels, 100 * (center - half), 100 * (center + half), color=c, alpha=0.10, lw=0
            )
            a.plot(
                levels,
                p * 100,
                label=name,
                marker=["o", "^", "s"][i],
                color=c,
                lw=1.4,
                ms=4.8,
                mfc="white" if i else c,
                linestyle=["solid", "dashed", "dashdot"][i],
            )
        a.axhline(base / n * 100, label="S1 alone", ls=(0, (1.6, 2.2)), color=GRAY, lw=1.1)
        a.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            columnspacing=1.6,
            handlelength=2.1,
            fontsize=8.8,
            ncol=2,
            borderaxespad=0,
        )
    save(fig, "Figure_7")


def field_supplement():
    data = report("workflows")
    fig, axes, label = plate(349)
    sites = ("ssw", "pm", "sne")
    names = ("Sapsucker Woods", "Powdermill", "Sierra Nevada")
    colors = (DARK, BLUE, "#856031", "#697D83")
    shapes = ("s", "o", "^", "D")
    for j, (what, title, ticks) in enumerate(
        [
            ("v1", "(a)  BirdNET+ recall (%)", range(0, 36, 10)),
            ("v1_unmatched", "(b)  Unmatched per hour", range(0, 13, 3)),
        ]
    ):
        x = 86 + 201 * j
        a = axes(x, 47, 170, 98)
        label(x, 31, title, 10, bold=True)
        strip(a, (0, 36 if j == 0 else 12), ticks, 3)
        for k, name in enumerate(names):
            if j == 0:
                label(1, 47 + (k + 0.5) * 98 / 3, name)
            if k:
                a.axhline(k - 0.5, lw=0.5, c=LIGHT)
        for i, arm in enumerate(field.ARMS):
            values = [data[d]["arms"][arm][what] for d in sites]
            scales = (
                [100 / data[d]["identified"] for d in sites] if j == 0 else [1 / 6, 60 / 385, 1 / 8.25]
            )
            a.plot(
                np.multiply(values, scales),
                np.arange(3) + (i - 1.5) * 0.204,
                marker=shapes[i],
                ls="none",
                color=colors[i],
                ms=5,
                label=("Original", "SongSieve", "Stationary gate", "Non-stationary gate")[i],
            )
    a.legend(
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.007),
        bbox_transform=fig.transFigure,
        handlelength=1,
    )
    label(1, 181, "(c)  Perch matches by date, SongSieve minus each comparator", 10, bold=True)
    for j, ds in enumerate(("ssw", "sne")):
        a = axes(26 + 302 * j, 199, 274 if j == 0 else 132, 101)
        props, wins, _ = field.load(ds)
        dates = sorted({w["day"] for w in wins})
        for k, i in enumerate([0, 2, 3]):
            arm = field.ARMS[i]
            delta = [
                sum(
                    int(p["p1"]["SongSieve"]) - int(p["p1"][arm])
                    for p in props
                    if p["m"] and p["day"] == day
                )
                for day in dates
            ]
            a.plot(
                np.arange(len(dates)) + (k - 1) * 0.22,
                delta,
                marker=shapes[i],
                color=colors[i],
                ls="none",
                ms=4.8,
            )
        a.axhline(0, c=GRAY, lw=0.8)
        a.set_xticks(
            range(len(dates)),
            [datetime.strptime(d, "%Y%m%d").strftime("%d %b") for d in dates],
            rotation=40,
            ha="right",
        )
        a.set(ylim=(-10, 42), yticks=range(-10, 41, 10))
        a.grid(axis="y", lw=0.5, color=LIGHT)
        a.tick_params(labelsize=8.5)
        label(
            167 if j == 0 else 394,
            342,
            "Sapsucker Woods, 2017" if j == 0 else "Sierra Nevada, 2018",
            9,
            "center",
            True,
        )
    save(fig, "Figure_S1")


if __name__ == "__main__":
    chain()
    field_comparison()
    acoustic()
    timing()
    observation()
    field_supplement()
