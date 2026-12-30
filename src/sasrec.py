"""SASRec (RecBole) avec les memes decoupages, note avec metrics.py."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.model.sequential_recommender import SASRec
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

from src.metrics import evaluate, long_tail_mask

MAX_LEN = 50
ROOT = "data/recbole"


def export(users):
    """Fichiers RecBole : un historique (50 derniers items) et sa cible par ligne."""
    os.makedirs(f"{ROOT}/vg", exist_ok=True)
    rows = {"train": [], "valid": [], "test": []}
    for u, (train, valid, test) in enumerate(zip(users.train, users.valid, users.test)):
        for i in range(1, len(train)):
            rows["train"].append((u, train[:i], train[i]))
        rows["valid"].append((u, train, valid))
        rows["test"].append((u, train + [valid], test))
    for name, data in rows.items():
        with open(f"{ROOT}/vg/vg.{name}.inter", "w") as f:
            f.write("user_id:token\titem_id_list:token_seq\titem_id:token\n")
            for u, hist, target in data:
                f.write(f"{u}\t{' '.join(map(str, hist[-MAX_LEN:]))}\t{target}\n")
        print(name, len(data), flush=True)


def topk_items(model, dataset, histories, n_items, k=10, batch=512):
    """Top-k en identifiants d'origine, items deja vus exclus."""
    tokens = dataset.field2id_token["item_id"]  # id RecBole -> id d'origine
    r2o = np.array([-1] + [int(t) for t in tokens[1:]])
    o2r = np.zeros(n_items, dtype=np.int64)
    o2r[r2o[1:]] = np.arange(1, len(r2o))
    device = next(model.parameters()).device
    model.eval()
    out = []
    for start in range(0, len(histories), batch):
        block = histories[start:start + batch]
        seq = np.zeros((len(block), MAX_LEN), dtype=np.int64)
        length = np.zeros(len(block), dtype=np.int64)
        for i, h in enumerate(block):
            last = o2r[h[-MAX_LEN:]]
            seq[i, :len(last)] = last
            length[i] = len(last)
        inter = Interaction({model.ITEM_SEQ: torch.from_numpy(seq),
                             model.ITEM_SEQ_LEN: torch.from_numpy(length)}).to(device)
        with torch.no_grad():
            scores = model.full_sort_predict(inter).view(len(block), -1)
        scores[:, 0] = -float("inf")  # padding
        rows = np.repeat(np.arange(len(block)), [len(h) for h in block])
        cols = o2r[np.concatenate([np.asarray(h) for h in block])]
        scores[torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)] = -float("inf")
        out.append(r2o[scores.topk(k, dim=1).indices.cpu().numpy()])
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--checkpoint-dir", default="saved")
    args = ap.parse_args()

    users = pd.read_json("data/processed/users.jsonl", lines=True)
    n_items = sum(1 for _ in open("data/processed/items.jsonl", encoding="utf-8"))
    export(users)

    config = Config(model="SASRec", dataset="vg", config_dict={
        "data_path": ROOT, "checkpoint_dir": args.checkpoint_dir,
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {"inter": ["user_id", "item_id_list", "item_id"]},
        "alias_of_item_id": ["item_id_list"],
        "MAX_ITEM_LIST_LENGTH": MAX_LEN,
        "n_layers": 2, "n_heads": 4, "hidden_size": 128, "inner_size": 256,
        "loss_type": "CE", "train_neg_sample_args": None,
        "epochs": args.epochs, "stopping_step": 5, "learning_rate": 0.001,
        "train_batch_size": 1024, "eval_batch_size": 4096,
        "eval_args": {"mode": "full", "order": "TO"},
        "metrics": ["Recall", "NDCG"], "topk": [10], "valid_metric": "NDCG@10",
        "seed": 42, "reproducibility": True,
    })
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    train_data, valid_data, _ = data_preparation(config, dataset)
    model = SASRec(config, train_data.dataset).to(config["device"])
    print("device :", config["device"], flush=True)
    trainer = Trainer(config, model)
    trainer.fit(train_data, valid_data, saved=True, show_progress=False)

    best = torch.load(trainer.saved_model_file, map_location=config["device"], weights_only=False)
    model.load_state_dict(best["state_dict"])
    train = users.train.tolist()
    full = [t + [v] for t, v in zip(train, users.valid)]
    tail = long_tail_mask(train, n_items)
    report = {}
    for name, histories, target in (("valid", train, users.valid), ("test", full, users.test)):
        report[name] = evaluate(topk_items(model, dataset, histories, n_items), target, tail)
        print("SASRec", name.upper(), report[name])
    os.makedirs("results", exist_ok=True)
    with open("results/sasrec.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
