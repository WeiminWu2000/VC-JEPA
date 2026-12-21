"""Run the original evaluator with JSON support for NumPy booleans."""
import json
from pathlib import Path
import numpy as np
import evaluate_once

original = json.JSONEncoder.default


def encode(self, value):
    if isinstance(value, np.bool_):
        return bool(value)
    return original(self, value)


if __name__ == "__main__":
    json.JSONEncoder.default = encode
    if not Path("followup/fixed.json").exists():
        from adapt import inference
        inference("fit", "fresh")
        inference("train", "test")
    evaluate_once.lock()
    for role in ("fit", "train"):
        evaluate_once.evaluate(role)
