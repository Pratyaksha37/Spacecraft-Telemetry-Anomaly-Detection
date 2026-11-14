import numpy as np


def mask_to_intervals(mask: np.ndarray, offset: int = 0) -> list[list[int]]:
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [[int(a + offset), int(b - 1 + offset)] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def event_counts(truth: list, predicted: list) -> dict:
    """Maximum bipartite matching under inclusive nonempty overlap, zero tolerance."""
    adjacency = [[j for j, p in enumerate(predicted) if max(t[0], p[0]) <= min(t[1], p[1])] for t in truth]
    matched = {}

    def augment(i, visited):
        for j in adjacency[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or augment(matched[j], visited):
                matched[j] = i
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(truth)))
    return {"tp": int(tp), "fp": len(predicted) - tp, "fn": len(truth) - tp}
