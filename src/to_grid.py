"""Convertit les sequences et les Semantic IDs au format de GRID (env GRID)."""
import os

import numpy as np
import pandas as pd
import tensorflow as tf
import torch

users = pd.read_json("data/processed/users.jsonl", lines=True)
codes = np.load("data/processed/codes_k128_L3.npy")
os.makedirs("data/grid", exist_ok=True)
torch.save(torch.tensor(codes.T, dtype=torch.long), "data/grid/semantic_ids.pt")

splits = {
    "training": list(users.train),
    "evaluation": [t + [v] for t, v in zip(users.train, users.valid)],
    "testing": [t + [v, x] for t, v, x in zip(users.train, users.valid, users.test)],
}


def ints(values):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(i) for i in values]))


N_FILES = 8
for name, seqs in splits.items():
    os.makedirs(f"data/grid/{name}", exist_ok=True)
    for part in range(N_FILES):
        path = f"data/grid/{name}/part-{part}.tfrecord.gz"
        with tf.io.TFRecordWriter(path, "GZIP") as writer:
            for u in range(part, len(seqs), N_FILES):
                features = tf.train.Features(feature={
                    "user_id": ints([u]), "sequence_data": ints(seqs[u])})
                writer.write(tf.train.Example(features=features).SerializeToString())
    print(name, len(seqs))
print("codes :", codes.T.shape, "max :", codes.max())
