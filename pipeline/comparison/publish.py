"""Report the paired experiment and external context separately."""

from common import read, np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter


def figure(r, s):
    plt.rcParams.update(
        {
            "font.size": 12,
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "cell",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    fig.subplots_adjust(left=0.08, right=0.93, bottom=0.28, top=0.73, wspace=0.62)
    ink = "#153c3c"
    teal = "#007565"
    grey = "#486367"
    donor = ["#28669E", "#CE6E1C"]
    fig.patch.set_facecolor("#FAFBF8")
    for ax in [left, right]:
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors=grey)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d8e2df", lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.text(
        0.031,
        0.923,
        "Can cells find their own kind?",
        fontsize=25,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.032,
        0.87,
        "Hao PBMC RNA    /    2 held-out donors    /    2,000 cells each    /    Higher AvgBIO is better",
        color=grey,
        fontsize=14,
    )
    left.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    left.set_title(
        "Does adding JEPA help?",
        loc="left",
        pad=20,
        color=ink,
        weight="bold",
        fontsize=16,
    )
    right.set_title(
        "How do other methods compare?",
        loc="left",
        pad=20,
        color=ink,
        weight="bold",
        fontsize=16,
    )

    def row(ax, y, ds):
        mean = np.mean(ds)
        ax.plot(ds, [y, y], lw=2, color="#b2c8c5", zorder=1)
        for j, x in enumerate(ds):
            ax.scatter(x, y, marker=["o", "s"][j], color=donor[j], s=90, zorder=2)
        ax.scatter(mean, y, s=98, marker="D", edgecolor="white", color=teal, zorder=3)
        ax.text(
            1.03,
            y,
            format(mean, "+.4f" if ax == left else ".4f"),
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=ink,
            weight="bold",
        )

    ds = np.array(list(s["by_donor"].values()))
    left.axvline(0, c=ink, ls="--", lw=1.4)
    for i, d in enumerate([*ds, ds.mean(0)]):
        row(left, i, d)
    left.set_yticks(range(4), ["Seed " + k for k in s["by_donor"]] + ["Mean"])
    left.set_ylim(3.55, -0.6)
    left.set_xlabel("Paired change in AvgBIO, C − B", color=grey, labelpad=11)
    keys = [
        "C",
        "B",
        "A",
        "scFoundation_native",
        "PCA_native",
        "scFoundation_shared",
        "PCA_shared",
    ]
    names = [
        "C   CPT + JEPA",
        "B   CPT",
        "A   Original",
        "scFoundation · native",
        "PCA · native",
        "scFoundation · shared",
        "PCA · shared",
    ]
    for i, key in enumerate(keys):
        row(right, i, [v["AvgBIO"] for v in r["donors"][key]])
    right.set_yticks(range(len(keys)), names)
    right.set_ylim(len(keys) - 0.45, -0.65)
    right.set_xlabel("AvgBIO", color=grey, labelpad=11)
    for a in (left, right):
        a.get_yticklabels()[0 if a == right else -1].set_color(teal)
        a.get_yticklabels()[0 if a == right else -1].set_weight("bold")
    for x, m, col, t in [
        (0.08, "o", donor[0], "Donor 1"),
        (0.20, "s", donor[1], "Donor 2"),
        (0.32, "D", teal, "Equal donor mean"),
    ]:
        left.plot(
            x, 0.128, m, color=col, transform=fig.transFigure, clip_on=False, ms=9
        )
        fig.text(x + 0.013, 0.122, t, color=ink)
    fig.text(
        0.08,
        0.063,
        "A is one checkpoint. B and C average three seeds. External references are exploratory. Native uses each method’s gene set. Shared uses the sampled genes where available.",
        color=grey,
        fontsize=11,
    )
    fig.savefig("comparison/evidence.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    s = read("runs/eval/summary.json")
    r = read("comparison/results.json")
    figure(r, s)
