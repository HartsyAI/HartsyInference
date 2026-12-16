"""Word-boundary placement cases for Cohere Transcribe 2: random scores and anchors run through the upstream dynamic program.

`_place_word_boundaries` below is copied unchanged from transformers @ 1d95f4f02a6d2dbfbbe5373b8af2325449259d3a,
models/cohere_asr_v2/processing_cohere_asr_v2.py (Apache-2.0, Copyright 2026 Cohere and the HuggingFace Inc. team).

usage: python make_boundaries.py <out.json>
"""
import json
import math
import sys

import numpy as np

def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """
    Dynamic program which places the start and end of every word, `start_1 < end_1 <= start_2 < end_2 <= ...` with each
    word at least `min_duration` frames long, each boundary within `window` frames of its anchor, maximizing the sum of
    the boundary scores minus `penalty` per frame away from the anchors. Returns the frame indices, or `None` if no
    placement satisfies the constraints.
    """
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[low : high + 1] - penalty * np.abs(
            positions - anchor
        )
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            # an end comes at least `min_duration` frames after its start, a start no earlier than the previous end
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, previous_start + len(previous_values) - 1) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((previous_start, np.where(reachable, previous_best_index[latest], 0)))
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        # among equal running maxima, the latest position
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


def main():
    rng = np.random.default_rng(1216)
    cases = []
    for index, (positions, words, window, penalty, minimum) in enumerate(
        [(120, 4, 12, 0.05, 3), (300, 9, 48, 0.05, 6), (300, 20, 48, 0.05, 6), (80, 3, 20, 0.2, 5), (60, 6, 8, 0.05, 6), (400, 12, 30, 0.01, 2), (30, 6, 4, 0.05, 6)]
    ):
        starts = np.log(1 / (1 + np.exp(-rng.normal(-1.5, 2.0, positions))))
        ends = np.log(1 / (1 + np.exp(-rng.normal(-1.5, 2.0, positions))))
        # anchors: increasing, spread over the positions, each word at least a few frames long
        cuts = np.sort(rng.choice(np.arange(2, positions - 2), size=2 * words, replace=False)).astype(float)
        anchors = [(float(cuts[2 * w]), float(cuts[2 * w + 1])) for w in range(words)]
        placed = _place_word_boundaries(starts, ends, anchors, window, penalty, minimum)
        cases.append({"starts": starts.tolist(), "ends": ends.tolist(), "anchors": anchors, "window": window, "penalty": penalty,
                      "minDuration": minimum, "placed": None if placed is None else [list(p) for p in placed]})
    json.dump(cases, open(sys.argv[1], "w"))
    print([None if c["placed"] is None else len(c["placed"]) for c in cases])


if __name__ == "__main__":
    main()
