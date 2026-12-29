"""item-kNN (co-occurrences) et content kNN (embeddings)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.metrics import evaluate, long_tail_mask

def matrix(seqs, n_items):
    rows = np.repeat(np.arange(len(seqs)), [len(s) for s in seqs])
    cols = np.concatenate([np.asarray(s) for s in seqs])
    m = sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(seqs), n_items))
    m.data[:] = 1  # binaire
    return m


def similarity(train, n_items, neighbors):
    x = matrix(train, n_items)
    norm = np.sqrt(np.asarray(x.sum(0)).ravel())
    d = sp.diags(1 / np.maximum(norm, 1))
    s = (d @ (x.T @ x) @ d).tocsr()
    s.setdiag(0)
    s.eliminate_zeros()
    for i in range(n_items):  # garder les `neighbors` plus proches
        a, b = s.indptr[i], s.indptr[i + 1]
        if b - a > neighbors:
            row = s.data[a:b]
            row[np.argpartition(row, -neighbors)[:-neighbors]] = 0
    s.eliminate_zeros()
    return s


def top_k(scores, k):
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, 1)
    return idx, np.take_along_axis(scores, idx, 1)


def item_knn(sim, histories, k=10, batch=2000):
    h = matrix(histories, sim.shape[0])
    out = []
    for i in range(0, h.shape[0], batch):
        block = h[i:i + batch]
        scores = (block @ sim).toarray()
        scores[block.nonzero()] = -1
        idx, val = top_k(scores, k)
        idx[val <= 0] = -1  # pas de recommandation arbitraire
        out.append(idx)
    return np.vstack(out)


def content_knn(emb, histories, last, k=10, batch=1024):
    out = []
    for i in range(0, len(histories), batch):
        block = histories[i:i + batch]
        profile = np.stack([emb[h[-last:]].mean(0) for h in block])
        scores = profile @ emb.T
        for r, h in enumerate(block):
            scores[r, h] = -np.inf
        out.append(top_k(scores, k)[0])
    return np.vstack(out)


def main():
    users = pd.read_json("data/processed/users.jsonl", lines=True)
    emb = np.load("data/processed/embeddings.npy")
    n_items = len(emb)
    train = users.train.tolist()
    full = [t + [v] for t, v in zip(train, users.valid)]
    tail = long_tail_mask(train, n_items)

    models = {
        "item-kNN": ([20, 100, 500],
                     lambda p: (lambda s: lambda h: item_knn(s, h))(similarity(train, n_items, p))),
        "content-kNN": ([1, 3, 10],
                        lambda p: lambda h: content_knn(emb, h, p)),
    }
    rows = []
    for name, (grid, build) in models.items():
        best = None
        for p in grid:  # choix sur la validation uniquement
            model = build(p)
            res = evaluate(model(train), users.valid, tail)
            print(name, "param", p, "valid", res)
            if best is None or res["ndcg@10"] > best[0]:
                best = (res["ndcg@10"], p, model)
        res = evaluate(best[2](full), users.test, tail)
        print(name, "TEST", res)
        rows.append({"model": name, "param": best[1], **res})
    pd.DataFrame(rows).to_csv("results/knn.csv", index=False)


if __name__ == "__main__":
    main()
