"""Embeddings MiniLM des textes (CPU)."""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def main():
    items = pd.read_json("data/processed/items.jsonl", lines=True)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb = model.encode(items.text.fillna("").tolist(), batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save("data/processed/embeddings.npy", emb.astype(np.float32))
    print(emb.shape)


if __name__ == "__main__":
    main()
