"""Test du modele GRID, note avec le meme metrics.py que les baselines.

python grid_eval.py patch   # une fois : charger le checkpoint et sauver les predictions
python grid_eval.py score   # apres le test GRID
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DUMP = "/content/grid_preds"


def patch(root="/content/GRID"):
    edits = {
        "src/train.py": [
            ("            ckpt_path = None\n            # Check",
             '            ckpt_path = cfg.get("ckpt_path")\n            # Check'),
            ('getattr(checkpoint_callback, "best_model_path", None)\n',
             'getattr(checkpoint_callback, "best_model_path", None) or ckpt_path\n'),
        ],
        "src/models/modules/semantic_id/tiger_generation_model.py": [
            ("        self.evaluator(\n            marginal_probs=marginal_probs,",
             '''        dump = __import__("os").environ.get("GRID_DUMP")
        if dump:  # sauver les predictions du test
            import numpy, os, uuid
            os.makedirs(dump, exist_ok=True)
            numpy.savez(
                f"{dump}/{uuid.uuid4().hex}.npz",
                users=model_input.transformed_sequences["user_id"].reshape(len(generated_ids), -1)[:, 0].cpu().numpy(),
                beams=generated_ids.cpu().numpy(),
                labels=list(label_data.labels.values())[0].reshape(len(generated_ids), -1).cpu().numpy(),
            )

        self.evaluator(
            marginal_probs=marginal_probs,'''),
        ],
    }
    for name, changes in edits.items():
        path = Path(root, name)
        text = path.read_text()
        if "GRID_DUMP" in text or 'cfg.get("ckpt_path")\n            # Check' in text:
            print(name, ": deja corrige")
            continue
        for old, new in changes:
            assert text.count(old) == 1, f"{name} : code different"
            text = text.replace(old, new)
        path.write_text(text)
        print(name, ": corrige")


def score(dump=DUMP, data="data/processed", k=10):
    from src.metrics import evaluate, long_tail_mask

    users = pd.read_json(f"{data}/users.jsonl", lines=True)
    codes = np.load(f"{data}/codes_k128_L3.npy")
    code2item = {tuple(c): i for i, c in enumerate(codes.tolist())}
    top = np.full((len(users), k), -1)
    done = np.zeros(len(users), dtype=bool)
    for f in glob.glob(f"{dump}/*.npz"):
        z = np.load(f)
        for u, beams, label in zip(z["users"], z["beams"], z["labels"]):
            assert code2item[tuple(label.tolist())] == users.test[u], "cible differente"
            seen = set(users.train[u]) | {users.valid[u]}
            row = []
            for beam in beams.tolist():  # deja tries par probabilite
                item = code2item.get(tuple(beam))
                if item is not None and item not in seen and item not in row:
                    row.append(item)
            top[u, :len(row[:k])] = row[:k]
            done[u] = True
    assert done.all(), f"{(~done).sum()} utilisateurs sans prediction"
    tail = long_tail_mask(users.train, len(codes))
    res = evaluate(top, users.test, tail)
    print("generatif TEST", res)
    os.makedirs("results", exist_ok=True)
    Path("results/generative.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"patch": patch, "score": score}[sys.argv[1]]()
