"""CTC forced-alignment cases for CtcForcedAligner: log-probabilities and targets, with the labels and scores of the torchaudio-style
kernel written out in official_ref.py (`forced_align`, `merge_tokens`; a re-implementation of torchaudio's CPU kernel, float32).

The cases are chosen to make ties: all-equal frames (every path scores the same), free frames after the last label, repeated labels that need a
blank between them, a lattice with spare frames (multi-chunk audio produces these), plus random lattices.

usage: python make_ctc_cases.py <out.json>
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from official_ref import forced_align, merge_tokens  # noqa: E402


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return (x - np.log(np.exp(x).sum(-1, keepdims=True))).astype(np.float32)


def case(name, log_probs, targets, blank):
    lp = torch.from_numpy(log_probs.astype(np.float32))[None]
    labels, scores = forced_align(lp, torch.tensor([targets]), blank=blank)
    spans = merge_tokens(labels[0], scores[0], blank=blank)
    return {
        "name": name, "frames": int(log_probs.shape[0]), "classes": int(log_probs.shape[1]), "blank": blank, "targets": targets,
        "logProbs": log_probs.reshape(-1).astype(np.float32).tolist(), "labels": labels[0].tolist(), "scores": scores[0].tolist(),
        "spans": [[s.token, s.start, s.end, s.score] for s in spans],
    }


def main():
    rng = np.random.default_rng(1216)
    cases = []
    uniform = np.full((9, 4), np.log(0.25), dtype=np.float32)
    cases.append(case("uniform frames, free frames", uniform, [1, 2, 3], 0))
    cases.append(case("uniform frames, repeated labels", np.full((8, 3), np.log(1 / 3), dtype=np.float32), [1, 1, 2], 0))
    cases.append(case("uniform frames, exact fit", np.full((5, 3), np.log(1 / 3), dtype=np.float32), [1, 1, 2], 0))
    cases.append(case("uniform frames, one label", np.full((6, 3), np.log(1 / 3), dtype=np.float32), [2], 0))
    peaky = np.full((10, 4), -9.0, dtype=np.float32)
    peaky[:, 0] = -0.01
    peaky[3, 1] = peaky[3, 0] = -0.7
    cases.append(case("blank and label tie on one frame", log_softmax(peaky), [1, 2], 0))
    # two equally good segmentations: the label may start on frame 2 or 3
    flat = np.full((6, 3), -9.0, dtype=np.float32)
    flat[:, 0] = -0.5
    flat[2:4, 1] = -0.5
    cases.append(case("two equal segmentations", log_softmax(flat), [1], 0))
    for n, (frames, classes, length) in enumerate([(12, 5, 4), (30, 8, 9), (40, 6, 12), (25, 7, 3), (60, 9, 20)]):
        lp = log_softmax(rng.normal(size=(frames, classes)) * 2.0)
        targets = [int(v) for v in rng.integers(1, classes, size=length)]
        cases.append(case(f"random {n}", lp, targets, 0))
    cases.append(case("blank not zero", log_softmax(rng.normal(size=(20, 6)) * 2.0), [0, 1, 1, 2], 5))
    json.dump(cases, open(sys.argv[1], "w"))
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
