"""
Isolation Forest scoring for single rows.

scikit-learn walks the trees one at a time from Python, which costs about 2 ms for
one row and was most of the /predict budget. Here all trees sit in flat arrays and
are walked together, one level per step.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def _average_path_length(n: np.ndarray) -> np.ndarray:
    """Expected path length of an unsuccessful BST search over n samples."""
    n = np.asarray(n, dtype=np.float64)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return out


class FlatIsolationForest:
    """Read-only copy of a fitted IsolationForest with the same decision_function."""

    def __init__(self, forest: IsolationForest) -> None:
        trees = [e.tree_ for e in forest.estimators_]
        starts = np.cumsum([0] + [t.node_count for t in trees])
        self._roots = starts[:-1]
        self._levels = max(t.max_depth for t in trees)

        n_nodes = int(starts[-1])
        self._feature = np.zeros(n_nodes, dtype=np.intp)
        self._threshold = np.full(n_nodes, np.inf)
        # children[2*i] is node i's left child, children[2*i + 1] its right. Leaves
        # point at themselves, so a finished walk stays where it is.
        self._children = np.repeat(np.arange(n_nodes), 2)
        self._path_length = np.zeros(n_nodes)

        for tree, columns, start in zip(trees, forest.estimators_features_, starts):
            nodes = slice(start, start + tree.node_count)
            split = np.flatnonzero(tree.children_left != -1)
            self._feature[nodes][split] = columns[tree.feature[split]]
            self._threshold[nodes][split] = tree.threshold[split]
            self._children[2 * (start + split)] = start + tree.children_left[split]
            self._children[2 * (start + split) + 1] = start + tree.children_right[split]

            depth = np.zeros(tree.node_count)
            for node in split:  # parents always precede their children
                depth[tree.children_left[node]] = depth[tree.children_right[node]] = depth[node] + 1
            self._path_length[nodes] = depth + _average_path_length(tree.n_node_samples)

        self._scale = len(trees) * float(_average_path_length(np.array([forest.max_samples_]))[0])
        self._offset = float(forest.offset_)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Same values as IsolationForest.decision_function; lower is more anomalous."""
        x = np.asarray(X, dtype=np.float32)  # scikit-learn compares in float32 too
        rows = np.arange(len(x))[:, None]
        node = np.broadcast_to(self._roots, (len(x), len(self._roots)))
        for _ in range(self._levels):
            right = x[rows, self._feature[node]] > self._threshold[node]
            node = self._children[2 * node + right]
        return -(2.0 ** (-self._path_length[node].sum(axis=1) / self._scale)) - self._offset
