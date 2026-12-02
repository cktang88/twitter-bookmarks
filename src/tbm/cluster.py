"""Folder tree from the MaxSim matrix.

Top-down: a set of notes larger than ``leaf_max`` is split into k groups by
spectral clustering on a k-nearest-neighbour graph of MaxSim similarities, with
k chosen per split by silhouette score (penalising tiny groups); groups smaller
than ``leaf_min`` are folded into their most similar sibling. Recurse until
every folder is small enough or ``max_depth`` is reached. So the tree's depth
and fan-out follow the data instead of two fixed distance thresholds.

The tree is saved (``tree.json``) with stable folder ids. Later runs put new
bookmarks into the most similar existing folder, so folders don't reshuffle
every time you bookmark something; ``--recluster`` rebuilds it.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score


@dataclass
class Node:
    id: str
    name: str = ""
    members: list[str] = field(default_factory=list)  # leaves only
    children: list[Node] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def all_members(self) -> list[str]:
        return list(self.members) if self.is_leaf else [m for c in self.children for m in c.all_members()]

    def leaves(self):
        if self.is_leaf:
            yield self
        for c in self.children:
            yield from c.leaves()

    def to_dict(self) -> dict:
        d: dict = {"id": self.id, "name": self.name}
        if self.is_leaf:
            d["members"] = self.members
        else:
            d["children"] = [c.to_dict() for c in self.children]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Node:
        return cls(
            id=d["id"],
            name=d.get("name", ""),
            members=list(d.get("members") or []),
            children=[cls.from_dict(c) for c in d.get("children") or []],
        )


def csls(sim: np.ndarray, k: int = 10) -> np.ndarray:
    """Hubness correction (cross-domain similarity local scaling): subtract each
    note's mean similarity to its k nearest neighbours. Long or generic notes are
    "close" to everything under raw MaxSim; this stops them from swallowing
    clusters and showing up as related to every other note."""
    n = sim.shape[0]
    if n < 3:
        return sim.copy()
    k = max(1, min(k, n - 1))
    off = sim.copy()
    np.fill_diagonal(off, -np.inf)
    r = np.sort(off, axis=1)[:, -k:].mean(axis=1)
    adj = sim - (r[:, None] + r[None, :]) / 2
    return adj.astype(np.float32)


def _new_id() -> str:
    return secrets.token_hex(6)


def _affinity(sim: np.ndarray, k: int) -> np.ndarray:
    """Symmetric kNN graph with similarities rescaled to (0, 1]."""
    n = sim.shape[0]
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    k = max(1, min(k, n - 1))
    nn = np.argpartition(-s, k - 1, axis=1)[:, :k]
    lo, hi = np.min(sim), np.max(sim)
    scaled = (sim - lo) / (hi - lo + 1e-9)
    a = np.zeros_like(sim)
    rows = np.repeat(np.arange(n), k)
    a[rows, nn.ravel()] = scaled[rows, nn.ravel()]
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 1.0)
    return a + 1e-6  # keep the graph connected


def _merge_small(labels: np.ndarray, sim: np.ndarray, min_size: int) -> np.ndarray:
    labels = labels.copy()
    while True:
        ids, counts = np.unique(labels, return_counts=True)
        small = [g for g, c in zip(ids, counts, strict=False) if c < min_size]
        big = [g for g, c in zip(ids, counts, strict=False) if c >= min_size]
        if not small or not big:
            return labels
        g = small[0]
        rows = labels == g
        target = max(big, key=lambda b: sim[np.ix_(rows, labels == b)].mean())
        labels[rows] = target


def split_once(sim: np.ndarray, leaf_min: int, max_k: int = 12, seed: int = 0) -> np.ndarray:
    """Labels for one split of the set described by ``sim`` (≥ 2 groups when possible)."""
    n = sim.shape[0]
    dist = np.clip(sim.max() - sim, 0, None)
    np.fill_diagonal(dist, 0)
    aff = _affinity(sim, k=min(15, max(5, n // 10)))
    best, best_score = None, -np.inf
    for k in range(2, max(2, min(max_k, n // max(2, leaf_min))) + 1):
        labels = SpectralClustering(
            n_clusters=k, affinity="precomputed", random_state=seed, assign_labels="cluster_qr"
        ).fit_predict(aff)
        labels = _merge_small(labels, sim, leaf_min)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(dist, labels, metric="precomputed")
        # Mild preference for more, evenly sized folders over one giant + crumbs.
        sizes = np.bincount(labels)[np.unique(labels)]
        balance = 1.0 - (sizes.max() / n)
        score += 0.05 * balance
        if score > best_score:
            best, best_score = labels, score
    if best is None:
        return np.zeros(n, dtype=int)
    _, best = np.unique(best, return_inverse=True)
    return best


def build_tree(ids: list[str], sim: np.ndarray, leaf_max: int, leaf_min: int, max_depth: int) -> Node:
    def rec(idx: np.ndarray, depth: int) -> Node:
        node = Node(id=_new_id())
        if len(idx) <= leaf_max or depth >= max_depth:
            node.members = [ids[i] for i in idx]
            return node
        labels = split_once(sim[np.ix_(idx, idx)], leaf_min, max_k=14 if depth == 0 else 8)
        groups = [idx[labels == g] for g in np.unique(labels)]
        if len(groups) < 2:
            node.members = [ids[i] for i in idx]
            return node
        node.children = [rec(g, depth + 1) for g in groups]
        return node

    return rec(np.arange(len(ids)), 0)


def assign_new(tree: Node, ids: list[str], sim: np.ndarray) -> list[str]:
    """Put ids not yet in ``tree`` into their most similar leaf; drop ids that are gone.
    Returns the newly placed ids."""
    pos = {b: i for i, b in enumerate(ids)}
    present = set(ids)
    for leaf in tree.leaves():
        leaf.members = [m for m in leaf.members if m in present]
    placed = {m for leaf in tree.leaves() for m in leaf.members}
    leaves = [leaf for leaf in tree.leaves() if leaf.members]
    new = [b for b in ids if b not in placed]
    if not leaves:
        return new
    for b in new:
        i = pos[b]
        best = max(leaves, key=lambda leaf: float(np.mean([sim[i, pos[m]] for m in leaf.members])))
        best.members.append(b)
    return new


def representatives(members: list[str], ids: list[str], sim: np.ndarray, limit: int = 15) -> list[str]:
    """Members ordered by how central they are to the group (most typical first)."""
    pos = {b: i for i, b in enumerate(ids)}
    idx = [pos[m] for m in members if m in pos]
    if not idx:
        return []
    sub = sim[np.ix_(idx, idx)]
    order = np.argsort(-sub.mean(axis=1))
    return [ids[idx[o]] for o in order[:limit]]


def related(ids: list[str], sim: np.ndarray, per_note: int, quantile: float = 0.9) -> dict[str, list[str]]:
    """Up to ``per_note`` most similar other notes, only above the corpus's 90th
    percentile of similarity (so weakly related notes aren't linked)."""
    n = len(ids)
    if n < 2:
        return {b: [] for b in ids}
    off = sim[~np.eye(n, dtype=bool)]
    floor = float(np.quantile(off, quantile))
    out = {}
    for i, b in enumerate(ids):
        row = sim[i].copy()
        row[i] = -np.inf
        order = np.argsort(-row)[:per_note]
        out[b] = [ids[j] for j in order if row[j] >= floor]
    return out
