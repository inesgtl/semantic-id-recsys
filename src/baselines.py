"""Baseline Pop : sert aussi a verifier toute la chaine."""
import numpy as np
import pandas as pd

from src.metrics import evaluate, long_tail_mask


def popularity_topk(train_seqs, histories, n_items: int, k: int = 10) -> np.ndarray:
    counts = np.zeros(n_items, dtype=np.int64)
    for seq in train_seqs:
        np.add.at(counts, seq, 1)
    ranking = np.argsort(-counts, kind="stable").tolist()
    result = np.full((len(histories), k), -1)
    for u, history in enumerate(histories):
        seen, row = set(history), []
        for item in ranking:
            if item not in seen:
                row.append(item)
                if len(row) == k:
                    break
        result[u, : len(row)] = row
    return result


def main():
    users = pd.read_json("data/processed/users.jsonl", lines=True)
    n_items = sum(1 for _ in open("data/processed/items.jsonl", encoding="utf-8"))
    tail = long_tail_mask(users.train, n_items)
    for name in ("valid", "test"):
        histories = users.train if name == "valid" else [t + [v] for t, v in zip(users.train, users.valid)]
        top = popularity_topk(users.train, histories, n_items)
        print(name, evaluate(top, users[name], tail))


if __name__ == "__main__":
    main()
