"""Draw the graphical abstract and Figures 2 and 3 from the shared Powdermill example."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figures import OUT, candidate_scores, mask, powdermill, selector
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter, zoom
from win_replay import LAD, need

ink = "#162938"

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "Liberation Serif",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Serif",
        "mathtext.sf": "Liberation Serif",
        "mathtext.it": "Liberation Serif:italic",
        "mathtext.bf": "Liberation Serif:bold",
        "mathtext.bfit": "Liberation Serif:italic:bold",
        "mathtext.cal": "Liberation Serif",
        "mathtext.tt": "Liberation Mono",
        "mathtext.fallback": None,
        "lines.solid_capstyle": "butt",
        "text.color": ink,
        "axes.edgecolor": ink,
        "path.simplify": False,
    }
)
serif = "Liberation Serif"
rust = "#a4461f"
slate = "#415766"
light = "#c5cfd1"
blue = "#185779"


def sheet(width, height, inches):
    fig = plt.figure(figsize=(inches, inches * height / width))
    scale = 72 * inches / width
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, s, size=9, align="left", color=ink, bold=False, **kwargs):
        return ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            size=scale * size,
            color=color,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    def line(points, c=ink, lw=0.65, ls="-"):
        ax.plot(*zip(*points), color=c, lw=lw * scale, ls=ls)

    return fig, ax, label, line


# Bin centers within 1.55–3.66 kHz and frame centers within 1.1–4.1 s.
BAND = np.s_[34:79, 207:769]


def peaks(ax, d, base, depth, height, sign, palette, x0=54, x1=494):
    # Interpolate along frequency only, retaining the frame grid.
    field = zoom(d, (1.4, 1), order=3)
    n, t = field.shape
    x = np.linspace(x0, x1, t)
    cmap = LinearSegmentedColormap.from_list("crest", palette)
    for i in reversed(range(n)):
        q = i / (n - 1)
        y = base - sign * (q * depth + height * field[i])
        ax.fill_between(x, y, base - sign * (q * depth - 0.8), color="white", lw=0, zorder=n - i)
        pts = np.array([x, y]).T
        segments = np.stack([pts[1:], pts[:-1]], axis=1)
        c = cmap(np.minimum(1, 0.25 * q + 0.82 * field[i, :-1]))
        ax.add_collection(
            LineCollection(segments, colors=c, linewidths=0.34, capstyle="round", zorder=n - i + 0.5)
        )


def graphical_abstract(outputs, gains):
    """Field audio passes through the species mask; the clip-rule output (F-30) hangs below."""
    (_, raw), (chosen, verified), _ = outputs
    spectra = [np.abs(mask.stft(s)).T for s in (raw, verified)]
    peak = spectra[0].max()
    fig, ax, label, _ = sheet(500, 200, 5.2)
    scale = 72 * 5.2 / 500
    x0, x1 = 120, 484
    second = (x1 - x0) / 3.0  # the band spans 1.10-4.10 s
    colors = ["#12304b", "#0c5472", "#0b9693", "#c48a3c", "#c74315", "#792338"]
    for s, orient, base in [(spectra[0], 1, 74), (spectra[1], -1, 117)]:
        band = 20 * np.log10(np.maximum(s[BAND] / peak, 1e-8))
        z = gaussian_filter(band, (0.85, 2.6))
        z = np.maximum(0, (z + 50) / 45) ** 1.7
        peaks(ax, z, base, 28, 38, orient, colors, x0, x1)
    gain = gaussian_filter(gains.T[BAND], (0.9, 2.6))
    nf, nt = gain.shape
    grid = np.linspace(x0, x1, nt), np.linspace(114, 77, nf)
    ax.contourf(
        *grid,
        gain,
        levels=np.linspace(0.05, 1, 24),
        cmap=LinearSegmentedColormap.from_list("m", ["#eaf2f1", "#79bab6", "#146d81", "#142f48"]),
        zorder=101,
    )
    ax.contour(*grid, gain, levels=np.linspace(0.05, 0.95, 10), colors="white", linewidths=0.28, zorder=102)

    small = 9.5  # 7 pt once the abstract is printed 13 cm wide
    label(6, 13, "SongSieve", 21, bold=True)
    label(x1 + 12, 12, r"Tufted Titmouse ($\mathit{Baeolophus\ bicolor}$), Powdermill", 10, "right", slate)
    for y, head, sub in [
        (48, "Field audio", "15-s recording"),
        (95, "Species mask", "conditioned on the species"),
        (134, "Verified audio", "passes both BirdNET checks"),
    ]:
        label(6, y - 5, head, 12, bold=True)
        label(6, y + 5.5, sub, small, "left", slate)
    for start, end in [(60, 84), (105, 123)]:
        ax.annotate(
            "",
            xy=(14, end),
            xytext=(14, start),
            zorder=300,
            arrowprops=dict(arrowstyle="-|>", color=slate, lw=0.5 * scale, mutation_scale=4.5, shrinkA=0, shrinkB=0),
        )
    ref, sel = outputs[0][0], chosen
    def pointer(x, y, color=ink):
        # A drawn arrow: the font's arrow glyph is too small at this size.
        ax.annotate("", xy=(x + 7, y), xytext=(x, y), zorder=300, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.55 * scale, mutation_scale=4.2,
                                    shrinkA=0, shrinkB=0))

    fig.canvas.draw()
    inverse = ax.transData.inverted()

    def right_of(text):
        box = text.get_window_extent()
        return inverse.transform((box.x1, box.y0))[0]

    head = label(6, 152, "Clip score, before", small, "left", slate, style="italic")
    end = right_of(head)
    pointer(end + 1.6, 152.6, slate)
    label(end + 11, 152, "after", small, "left", slate, style="italic")
    rows = [("BirdNET+ v3.0", ref["conf"], sel["conf"]), ("BirdNET v2.4", ref["conf24"], sel["conf24"])]
    names = [label(6, 163 + 10.5 * i, name, small) for i, (name, _, _) in enumerate(rows)]
    column = max(right_of(n) for n in names) + 3
    for i, (_, before, after) in enumerate(rows):
        y = 163 + 10.5 * i
        first = label(column, y, f"{before:.2f}", small)
        gap = right_of(first) + 2.2
        pointer(gap, y + 0.6)
        label(gap + 9.6, y, f"{after:.2f}", small)
    ax.plot([x1 + 3, x1 + 3], [44, 74], color=slate, lw=0.4 * scale, zorder=300)
    label(x1 + 9.5, 59, "1.6\u20133.7 kHz", small, "center", slate, rotation=90)
    ax.plot([x0, x0 + second / 2], [181, 181], color=ink, lw=0.9 * scale, solid_capstyle="butt", zorder=300)
    label(x0 + second / 4, 189, "0.5 s", small, "center", slate)
    fx = x0 + second / 2 + 12
    label(fx, 180, "No protected BirdNET detection lost in 8,942 field clips", 12.4, bold=True)
    label(fx, 193, "and 96% of test mixtures were still enhanced under the same guarantee", small, "left", slate)
    fig.savefig(OUT / "graphical_abstract.png", dpi=500)
    fig.savefig(OUT / "graphical_abstract.pdf", metadata={"CreationDate": None})
    plt.close(fig)


accent = "#14588B"


def arrow(ax, x, y, end_x, end_y, color=slate, dashed=False):
    ax.annotate(
        "",
        xy=(end_x, end_y),
        xytext=(x, y),
        arrowprops={
            "arrowstyle": "-|>",
            "mutation_scale": 8,
            "color": color,
            "lw": 0.85,
            "ls": (0, (4, 3)) if dashed else "-",
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def architecture(stft, gains, species):
    """Pair encoder and decoder stages at each frequency resolution."""
    fig, ax, label, _line = sheet(480, 187, 6.5)

    def title(x, y, s, c=ink):
        label(x, y, s, 12, "center", c, True, family="Liberation Serif")

    title(72, 8, "Line-removed audio")
    title(408, 8, "Predicted mask")
    title(240, 8, "48-band species profile")
    profile = json.loads((Path(mask.MODELS) / "profiles.json").read_text())[species]
    ax.bar(
        np.linspace(183, 297, 48),
        -26 * np.array(profile) / max(profile),
        bottom=46,
        width=1.9,
        color=slate,
    )
    ax.plot([181, 299], [46, 46], lw=0.55, color=slate)
    arrow(ax, 181, 46, 136, 63)
    arrow(ax, 299, 46, 344, 63)
    for cx, values in [(72, np.abs(stft).T[BAND]), (408, gains.T[BAND])]:
        if cx == 72:
            values = 1 + 20 * np.log10(np.maximum(values / values.max(), 1e-6)) / 48
        ax.imshow(
            values,
            extent=(cx - 64, cx + 64, 49, 19),
            origin="lower",
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap="gray",
            interpolation="antialiased",
        )
    title(107, 65, "Encoder", blue)
    title(373, 65, "Decoder", accent)
    label(240, 65, "Skip connections", 10, "center", slate, True)
    arrow(ax, 72, 50, 72, 71, blue)
    arrow(ax, 408, 71, 408, 50, accent)
    for i, bins in enumerate([256, 128, 64, 32, 16]):
        y = 83 + i * 22
        # Each downsampling step halves the number of frequency bins.
        x = 95 + 18 * i
        w = 101
        for sign in (1, -1):
            if i == 4 and sign == -1:
                continue
            center = x if sign == 1 else 480 - x
            c = ink if sign == 1 else accent
            ax.add_patch(
                Rectangle(
                    (center - w / 2, y - 7.5),
                    w,
                    15,
                    fc="#edf1f4" if sign == 1 else "#e2eef7",
                    ec="none",
                )
            )
            label(center, y, f"{bins} bins", 10, "center", c, True)
            if i:
                pos = center - 9 * sign
                arrow(
                    ax,
                    pos,
                    y - 14.5 if sign == 1 else y - 7.5,
                    pos,
                    y - 7.5 if sign == 1 else y - 14.5,
                    c,
                )
        if i < 4:
            arrow(ax, x + w / 2 + 4, y, 480 - x - w / 2 - 4, y, slate, True)
    arrow(ax, 221, 171, 257, 171, ink)
    ax.add_patch(Rectangle((262, 163.5), 119, 15, fc=ink, ec="none"))
    label(321.5, 171, "2-layer BiGRU", 10, "center", "white", True)
    arrow(ax, 321.5, 163.5, 321.5, 156.5, accent)
    fig.savefig(OUT / "Figure_2.pdf", dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def selection(outputs, stft, gains):
    """Show the trials actually reached by the clip rule on Powdermill 10."""
    (ref, _), (chosen, output), _ = outputs
    rows = candidate_scores()
    tested = LAD[: LAD.index(chosen["method"]) + 1]
    limits = [need(ref[k]) for k in ("conf", "conf24")]
    scores = np.array([[rows[name][k] for k in ("conf", "conf24")] for name in tested])
    passed = scores >= limits
    if passed.all(axis=1).tolist() != [False, False, False, True]:
        raise ValueError("Clip-rule example no longer selects the fourth candidate")
    traces = [mask.level(selector.raw(stft, gains, ref["sci"], len(output), i)) for i in range(3)] + [
        output
    ]
    fig, ax, label, line = sheet(480, 136, 6.5)
    ax.add_patch(Rectangle((394, 1), 85, 134, fc="#e8f1f8", ec="none"))
    label(2, 12, "Test order", 11, bold=True, family="Liberation Serif")
    arrow(ax, 61, 12, 132, 12)
    label(2, 36, "Candidate audio", 10, color=slate)
    for i, (name, bound) in enumerate(zip(["BirdNET+ v3.0", "BirdNET v2.4"], limits, strict=True)):
        label(2, 66 + i * 26, name, 10, bold=True)
        label(133, 66 + i * 26, f"≥ {bound:.3f}", 10, "right", slate)
    for y in (52, 105):
        line([(2, y), (478, y)], light, 0.7)
    label(2, 121, "SongSieve decision", 10, bold=True)
    heads = ["S1", "S2", "S3", r"$\mathbfit{F}_{\mathbf{-30}}$"]
    for j, (name, trace) in enumerate(zip(heads, traces, strict=True)):
        x = 175 + j * 87
        label(x, 12, name, 12, "center", ink, True)
        v = trace.reshape(480, -1)
        ax.fill_between(
            np.linspace(x - 36, x + 36, len(v)),
            36 - 12 * v.max(1),
            36 - 12 * v.min(1),
            fc=accent if j == 3 else slate,
            ec="none",
        )
        for i, score in enumerate(scores[j]):
            ok = passed[j, i]
            y = 66 + i * 26
            c = accent if ok else rust
            if ok:
                line([(x - 21, y), (x - 18.5, y + 2.5), (x - 13, y - 3.2)], c, 1.5)
            else:
                for sign in (-1, 1):
                    line([(x - 20.5, y + sign * 3.2), (x - 14.1, y - sign * 3.2)], c, 1.5)
            label(x + 6, y, f"{score:.3f}", 11, "center", ink)
        label(
            x, 121, "Deliver" if j == 3 else "Reject", 10.5, "center", accent if j == 3 else slate, True
        )
    fig.savefig(OUT / "Figure_3.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    outputs, gains, stft = powdermill()
    graphical_abstract(outputs, gains)
    architecture(stft, gains, outputs[0][0]["sci"])
    selection(outputs, stft, gains)
