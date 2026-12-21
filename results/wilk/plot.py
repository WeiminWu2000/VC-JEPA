"""Draw all donor contrasts from the verified external results."""

import json
from pathlib import Path

folder = Path(__file__).parent
data = json.loads((folder / "summary.json").read_text())
labels = {
    "B": "Matched control",
    "original_B": "P4 reconstruction",
    "pilot_B": "Pilot reconstruction",
    "pilot_C": "Pilot EMA JEPA",
    "direct_B": "Direct · control",
    "direct_C": "Direct · JEPA",
    "fusion_B": "Kang fusion · control",
    "fusion_C": "Kang fusion · JEPA",
    "A": "Frozen scGPT",
    "PCA_native": "PCA · native",
    "PCA_shared": "PCA · shared",
    "scFoundation_native": "scFoundation · native",
    "scFoundation_shared": "scFoundation · shared",
    "untrained": "Untrained fusion",
}
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="697" viewBox="0 0 950 697"><title>Differences in AvgBIO across thirteen Wilk donors</title><rect width="950" height="697" fill="#fafaf8" rx="12"/><g fill="#182f41" font-family="Arial, sans-serif">'
]


def label(x, y, t, size=15, bold=False, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{t}</text>'
    )


label(26, 37, "Wilk PBMC  /  AvgBIO difference by donor", 23, True)
label(
    26,
    65,
    "Each dot compares the primary JEPA model with one reference on one donor. Seeds are averaged first.",
    16,
)
label(26, 104, "Reference", 15, True)
label(301, 104, "Reference higher", 15, True, "middle")
label(567, 104, "JEPA higher", 15, True, "middle")
label(839, 104, "Mean Δ", 15, True, "end")
label(919, 104, "Wins", 15, True, "end")


def px(x):
    return 380 + x * 1320


for t in [-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25]:
    x = px(t)
    svg.append(
        f'<path d="M{x} 118 V652" stroke="{"#6b7880" if t == 0 else "#dee1e1"}"/>'
    )
    label(x, 676, f"{t:+.2f}" if t else "0", 13, False, "middle")
for i, (name, r) in enumerate(data["comparisons"].items()):
    y = 137 + i * 38
    label(26, y + 5, labels[name], 15, i == 0)
    label(839, y + 5, f"{r['mean']:+.4f}", 15, True, "end")
    label(919, y + 5, f"{r['wins']}/13", 15, False, "end")
    xs = [px(v) for v in r["differences"]]
    assert min(xs) > 220 and max(xs) < 775
    svg.append(
        f'<path d="M{min(xs)} {y} H{max(xs)}" stroke="#acb8be" stroke-width="1.5"/>'
    )
    for j, (x, v) in enumerate(zip(xs, r["differences"])):
        color = "#007469" if v > 0 else "#b44b25"
        svg.append(
            f'<circle cx="{x}" cy="{y + (j - 6) * 2.15}" r="3.6" fill="{color}" stroke="white" stroke-width="0.6"><title>Donor {j + 1}, {v:+.5f}</title></circle>'
        )
svg.append("</g></svg>")
(folder / "donors.svg").write_text("\n".join(svg) + "\n")
