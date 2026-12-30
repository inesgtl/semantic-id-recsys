"""Semantic IDs (residual k-means), analyse des codes et recommandeur par prefixe."""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.metrics import evaluate, long_tail_mask


def residual_kmeans(emb, k, levels, seed=42):
    residual = emb.astype(np.float64)
    codes, errors = [], []
    for level in range(levels):
        km = KMeans(n_clusters=k, n_init=3, random_state=seed + level).fit(residual)
        codes.append(km.labels_)
        residual = residual - km.cluster_centers_[km.labels_]
        errors.append(float((residual ** 2).sum(1).mean()))
        print(f"niveau {level + 1} : erreur de reconstruction = {errors[-1]:.4f}", flush=True)
    return np.stack(codes, axis=1), errors


def add_collision_token(codes):
    seen, last = Counter(), np.zeros(len(codes), dtype=int)
    for i, c in enumerate(map(tuple, codes)):
        last[i] = seen[c]
        seen[c] += 1
    collision_rate = sum(n for n in seen.values() if n > 1) / len(codes)
    return np.column_stack([codes, last]), collision_rate


def shared_prefix(codes, train, levels, seed=42):
    """Items consecutifs contre paires melangees (meme popularite)."""
    a = np.concatenate([s[:-1] for s in train]).astype(int)
    b = np.concatenate([s[1:] for s in train]).astype(int)
    shuffled = np.random.default_rng(seed).permutation(b)
    out = {}
    for name, other in (("consecutifs", b), ("aleatoires", shuffled)):
        same = np.cumprod(codes[a, :levels] == codes[other, :levels], axis=1)
        out[name] = [float(x) for x in 100 * same.mean(0)]
    return out


def purity(first_token, categories):
    """Part de la categorie majoritaire (2e niveau) dans les groupes de niveau 1."""
    groups, total = defaultdict(Counter), Counter()
    for token, path in zip(first_token, categories):
        parts = str(path).split(" > ")
        if len(parts) > 1:
            groups[token][parts[1]] += 1
            total[parts[1]] += 1
    n = sum(total.values())
    if n == 0:
        return {}
    return {"niveau1": sum(max(g.values()) for g in groups.values()) / n,
            "reference_sans_groupes": max(total.values()) / n}


def prefix_topk(codes, levels, train, histories, k=10):
    """Trier par longueur du prefixe commun avec le dernier item, puis popularite."""
    counts = np.bincount(np.concatenate(train).astype(int), minlength=len(codes))
    ranking = np.argsort(-counts, kind="stable").tolist()
    keys = [tuple(c) for c in codes[:, :levels].tolist()]
    buckets = defaultdict(list)
    for item in ranking:
        for n in range(1, levels + 1):
            buckets[keys[item][:n]].append(item)
    out = np.full((len(histories), k), -1)
    for u, history in enumerate(histories):
        seen, row, last = set(history), [], keys[history[-1]]
        for n in range(levels, -1, -1):
            for item in (buckets[last[:n]] if n else ranking):
                if item not in seen:
                    seen.add(item)
                    row.append(item)
                    if len(row) == k:
                        break
            if len(row) == k:
                break
        out[u, :len(row)] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--levels", type=int, default=3)
    args = ap.parse_args()

    emb = np.load("data/processed/embeddings.npy")
    items = pd.read_json("data/processed/items.jsonl", lines=True)
    users = pd.read_json("data/processed/users.jsonl", lines=True)
    train = users.train.tolist()
    full = [t + [v] for t, v in zip(train, users.valid)]

    codes, errors = residual_kmeans(emb, args.k, args.levels)
    codes4, collision_rate = add_collision_token(codes)
    tag = f"k{args.k}_L{args.levels}"
    np.save(f"data/processed/codes_{tag}.npy", codes4)

    tail = long_tail_mask(train, len(items))
    report = {
        "erreurs_reconstruction": errors,
        "taux_collision": collision_rate,
        "4e_token_max": int(codes4[:, -1].max()),
        "prefixe_partage_pct": shared_prefix(codes, train, args.levels),
        "purete_categorie": purity(codes[:, 0], items.categories),
        "prefixe_valid": evaluate(prefix_topk(codes, args.levels, train, train), users.valid, tail),
        "prefixe_test": evaluate(prefix_topk(codes, args.levels, train, full), users.test, tail),
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/semantic_ids_{tag}.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
