from pathlib import Path
import hashlib, json
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, x):
    p = Path(path)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def sha(path, alg="sha256"):
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**22), b""):
            h.update(b)
    return h.hexdigest()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rng(key):
    return np.random.default_rng(int(digest(key)[:16], 16))


def split(donors):
    order = np.random.default_rng(42).permutation(sorted(set(donors))).tolist()
    assert len(order) == 8 and all(order)
    return dict(train=order[:5], validation=order[5:6], test=order[6:])


def masks(ids, lengths, seed, epoch):
    m = np.zeros((len(ids), 601), bool)
    for i, (cid, n) in enumerate(zip(ids, lengths)):
        m[
            i,
            1
            + rng(f"mask/{seed}/{epoch}/{cid}").choice(
                int(n), int(n) * 2 // 5, replace=False
            ),
        ] = True
    return m
