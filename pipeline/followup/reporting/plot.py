"""Draw paired donor-level AvgBIO differences from the audited summaries."""
import json
from pathlib import Path

folder = Path(__file__).resolve().parents[3] / "results/followup"
stats = json.loads((folder / "fit/summary.json").read_text())
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="390" viewBox="0 0 900 390">',
       '<rect width="900" height="390" fill="#f8fafc" rx="16"/>',
       '<g font-family="Arial, sans-serif" fill="#162638">']


def label(x, y, content, size=15, weight=400, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{content}</text>')


def px(value):
    return 509 + value * 1850


label(27, 36, "Where did JEPA help?", 23, 700)
label(27, 62, "Each dot shows one donor’s AvgBIO difference after averaging three seeds.", 16)
label(27, 97, "Comparator", 14, 700)
label(380, 97, "Comparator higher", 14, 700, "middle")
label(648, 97, "JEPA higher", 14, 700, "middle")
label(871, 97, "Mean", 14, 700, "end")
for tick in [-.1, -.05, 0, .05, .1, .15]:
    x = px(tick)
    color = "#637485" if tick == 0 else "#d6dfe8"
    svg.append(f'<path d="M{x} 110 V350" stroke="{color}"/>')
    label(x, 373, f"{tick:+.2f}" if tick else "0", 13, 400, "middle")
names = ["Matched adapter", "Original reconstruction", "Frozen scGPT", "PCA · native", "PCA · shared", "scFoundation · native", "scFoundation · shared"]
for i, (name, record) in enumerate(zip(names, stats["comparisons"].values(), strict=True)):
    y = 127 + 34*i
    label(27, y+5, name, 15, 700 if not i else 400)
    label(871, y+5, f'{record["mean"]:+.5f}', 15, 700, "end")
    xs = [px(v) for v in record["differences"]]
    svg.append(f'<path d="M{min(xs)} {y} H{max(xs)}" stroke="#8297ac" stroke-width="2"/>')
    for j, (x, diff) in enumerate(zip(xs, record["differences"])):
        color = "#00796f" if diff > 0 else "#ad5136"
        svg.append(f'<circle cx="{x}" cy="{y+(j-2)*3}" r="5" fill="{color}" stroke="white"><title>Donor {j+1}, {diff:+.5f}</title></circle>')
svg.append('</g></svg>')
(folder / 'donors.svg').write_text('\n'.join(svg)+'\n')
