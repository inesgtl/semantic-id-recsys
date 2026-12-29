# Recommandation generative avec Semantic IDs (variante C)

Amazon Reviews 2023 Video_Games (5-core) + all-MiniLM-L6-v2, sur CPU. Voir PLAN.md.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt pytest
```

## Execution (depuis la racine)
```bash
python -m pytest -q
python -m src.data        # telecharge et prepare les donnees
python -m src.baselines   # Pop, valid et test
python -m src.encode      # embeddings
```

## Protocole
Leave-last-out, classement sur tout le catalogue, items deja vus exclus.
Long-tail : items hors des 20 % les plus populaires dans le train.
