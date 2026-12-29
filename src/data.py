"""Telechargement, textes des items et split leave-last-out (Video_Games 5-core)."""
import gzip
import html
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
URLS = {
    "ratings": f"{BASE}/benchmark/5core/rating_only/Video_Games.csv.gz",
    "meta": f"{BASE}/raw/meta_categories/meta_Video_Games.jsonl.gz",
}


def download(url: str, path: Path) -> Path:
    if not path.exists():
        tmp = path.with_name(path.name + ".part")  # evite un fichier tronque
        print("Telechargement", url)
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def clean(value) -> str:
    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    text = re.sub(r"<[^>]+>", " ", html.unescape(str(value or "")))
    return re.sub(r"\s+", " ", text).strip()


def item_text(meta: dict) -> str:
    parts = (clean(meta.get(k)) for k in ("title", "features", "description"))
    return ". ".join(p for p in parts if p)


def split(ratings: pd.DataFrame):
    """Une ligne par utilisateur : train (N-2 premiers), valid (N-1), test (N)."""
    items = sorted(ratings.parent_asin.unique())
    item2id = {a: i for i, a in enumerate(items)}
    df = ratings.assign(item=ratings.parent_asin.map(item2id))
    df = df.sort_values(["user_id", "timestamp"], kind="stable")
    seqs = df.groupby("user_id", sort=True)["item"].agg(list)
    seqs = seqs[seqs.str.len() >= 3]
    out = pd.DataFrame({
        "user_id": seqs.index,
        "train": [s[:-2] for s in seqs],
        "valid": [s[-2] for s in seqs],
        "test": [s[-1] for s in seqs],
    })
    return out, items


def main(data_dir: str = "data"):
    raw, processed = Path(data_dir, "raw"), Path(data_dir, "processed")
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(download(URLS["ratings"], raw / "ratings.csv.gz"))
    users, items = split(ratings)

    wanted, meta = set(items), {}
    with gzip.open(download(URLS["meta"], raw / "meta.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["parent_asin"] in wanted:
                meta[row["parent_asin"]] = row

    table = pd.DataFrame({
        "item": range(len(items)),
        "parent_asin": items,
        "text": [item_text(meta.get(a, {})) for a in items],
        "categories": [" > ".join(meta.get(a, {}).get("categories") or []) for a in items],
    })
    table.to_json(processed / "items.jsonl", orient="records", lines=True, force_ascii=False)
    users.to_json(processed / "users.jsonl", orient="records", lines=True)
    print(f"users={len(users)} items={len(items)} interactions={len(ratings)} "
          f"textes_vides={(table.text == '').sum()}")


if __name__ == "__main__":
    main()
