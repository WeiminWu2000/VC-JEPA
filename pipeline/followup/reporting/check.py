"""Recompute reported effects from the score tables using only the standard library."""
import csv
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean

import sys
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
for name, n in [('fit', 5), ('train', 2)]:
    folder = root / name if len(sys.argv) > 1 else root / "results" / name
    data = json.loads((folder / 'summary.json').read_text())
    with (folder / 'scores.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == n * 14
    assert len({(r['method'], r['donor']) for r in rows}) == len(rows)
    methods = list(data['averages'])
    scores = {k: [] for k in methods}
    for i in range(1, n+1):
        group = [r for r in rows if int(r['donor']) == i]
        assert len({r['n_cells'] for r in group}) == 1
        for k in methods:
            keys = [k+str(s) for s in (17,42,73)] if k in ('B','C','original_B') else [k]
            runs = [r for r in group if r['method'] in keys]
            assert len(runs) == len(keys)
            for r in runs:
                v = mean([float(r['NMI']), float(r['ARI']), (1+float(r['ASW_raw']))/2])
                assert isclose(v, float(r['AvgBIO']), abs_tol=1e-12)
            scores[k].append(mean(float(r['AvgBIO']) for r in runs))
    for k in methods:
        assert isclose(mean(scores[k]), data['averages'][k]['AvgBIO'])
    ps = []
    for k,c in data['comparisons'].items():
        d = [a-b for a,b in zip(scores['C'],scores[k])]
        assert all(isclose(a,b,abs_tol=1e-12) for a,b in zip(d,c['differences']))
        assert isclose(mean(d), c['mean'], abs_tol=1e-12)
        wins = sum(x>0 for x in d)
        assert wins == c['wins']
        if n == 5:
            p = mean(sum(bits)>=wins for bits in product([0,1],repeat=n))
            assert p == c['p_sign'] and c['passes'] == (mean(d)>0 and p<.05)
            ps.append(p)
        print(name,k,round(mean(scores[k]),6),round(mean(d),6),wins)
    if ps:
        assert max(ps) == data['global_p']
        assert data['primary'] == data['comparisons']['B']['passes']
        assert data['all_pass'] == all(v['passes'] for v in data['comparisons'].values())
    print(name,'JEPA',mean(scores['C']))
