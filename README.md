# Recommandation generative avec Semantic IDs (variante C)

Amazon Reviews 2023 Video_Games (5-core), encodeur all-MiniLM-L6-v2.
94 762 utilisateurs, 25 612 items, 814 586 interactions.

## Execution
Ouvrir `run_all.ipynb` dans Google Colab (GPU T4), remplacer `REPO_URL`, puis executer toutes les cellules.

## Organisation
| Fichier | Role |
|---|---|
| src/data.py, src/encode.py | donnees, split leave-last-out, embeddings |
| src/metrics.py | evaluation commune a tous les modeles |
| src/baselines.py, src/knn.py | Pop, item-kNN, content kNN |
| src/semantic_ids.py | residual k-means, analyse, prefixe |
| src/to_grid.py, grid_eval.py, patch_grid.py | adaptation et evaluation de GRID |
| src/sasrec.py | SASRec (RecBole 1.2.0) |

## Protocole
Classement sur tout le catalogue, items deja vus exclus.
Long-tail : items hors des 20 % les plus populaires dans le train.

## Resultats (test)
| Modele | Recall@10 | NDCG@10 | Recall@10 long-tail |
|---|---|---|---|
| SASRec | 0.1011 | 0.0572 | 0.0259 |
| item-kNN | 0.0544 | 0.0304 | 0.0261 |
| Generatif (GRID) | 0.0472 | 0.0248 | 0.0026 |
| content kNN | 0.0282 | 0.0155 | 0.0299 |
| Pop | 0.0249 | 0.0126 | 0.0000 |
| Prefixe (k=128) | 0.0240 | 0.0125 | 0.0122 |

Les scores peuvent varier un peu d'une execution a l'autre (k-means, GPU).

## Limites
- GRID utilise les 30 derniers items, SASRec les 50 derniers.
- Entrainement de GRID plafonne a 15 000 pas.
- Une seule variante : l'effet des donnees et de l'encodeur n'est pas mesure.
- RQ-VAE et le generatif a 4 niveaux ne sont pas testes.

## GRID
Code de Snap Research (https://github.com/snap-research/GRID), sous sa propre licence
(recherche et etude non commerciales). Modifications : voir patch_grid.py et grid_eval.py.
