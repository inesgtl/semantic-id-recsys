"""Evaluation unique, utilisee par TOUS les modeles (SASRec compris)."""
import numpy as np


def long_tail_mask(train_seqs, n_items: int, head_fraction: float = 0.2) -> np.ndarray:
    """True pour les items hors des `head_fraction` plus populaires dans le train."""
    pop = np.zeros(n_items, dtype=np.int64)
    for seq in train_seqs:
        np.add.at(pop, seq, 1)
    head = np.argsort(-pop, kind="stable")[: int(round(head_fraction * n_items))]
    mask = np.ones(n_items, dtype=bool)
    mask[head] = False
    return mask


def evaluate(topk, targets, tail_mask, k: int = 10) -> dict:
    """topk : (n_users, >=k) ids tries par score ; -1 pour les places vides."""
    topk = np.asarray(topk)[:, :k]
    targets = np.asarray(targets)
    hits = topk == targets[:, None]
    found = hits.any(axis=1)
    ndcg = (hits / np.log2(np.arange(2, topk.shape[1] + 2))).sum(axis=1)
    tail = tail_mask[targets]
    return {
        f"recall@{k}": float(found.mean()),
        f"ndcg@{k}": float(ndcg.mean()),
        f"recall@{k}_longtail": float(found[tail].mean()) if tail.any() else float("nan"),
        "n_users": int(len(targets)),
        "n_longtail": int(tail.sum()),
    }
