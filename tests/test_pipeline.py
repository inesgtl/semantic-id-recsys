import numpy as np
import pandas as pd

from src.baselines import popularity_topk
from src.data import item_text, split
from src.metrics import evaluate, long_tail_mask


def test_split_is_chronological():
    df = pd.DataFrame({"user_id": ["u"] * 4, "parent_asin": list("dcba"),
                       "timestamp": [4, 3, 2, 1]})
    users, items = split(df)
    assert [items[i] for i in users.train[0]] == ["a", "b"]
    assert items[users.valid[0]] == "c" and items[users.test[0]] == "d"


def test_metrics():
    tail = np.array([False, True, True])
    res = evaluate([[0, 1], [0, 2]], [1, 1], tail, k=2)
    assert res["recall@2"] == 0.5
    assert np.isclose(res["ndcg@2"], 0.5 / np.log2(3))
    assert res["recall@2_longtail"] == 0.5


def test_long_tail_and_pop_excludes_seen():
    train = [[0, 0, 1], [0]]
    assert long_tail_mask(train, 5).tolist() == [False, True, True, True, True]
    assert popularity_topk(train, [[0]], 3, k=2).tolist() == [[1, 2]]


def test_item_text():
    assert item_text({"title": "Zelda", "features": ["<b>RPG</b>"], "description": []}) == "Zelda. RPG"
