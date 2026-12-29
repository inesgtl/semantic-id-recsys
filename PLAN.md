# Recommandation générative avec Semantic IDs : plan de travail

**Variante C** : Amazon Reviews 2023, Video_Games (5-core) + `all-MiniLM-L6-v2`, sur CPU.

## Questions de recherche
1. Les Semantic IDs issus des descriptions regroupent-ils des items similaires ?
2. Un petit modèle génératif rivalise-t-il avec SASRec, surtout sur les items rares ?
3. Quel est le poids des données et de l'encodeur ? (avec une seule variante, on ne peut répondre qu'en comparant avec les groupes A, B et D)

## Structure du dépôt
```
semantic-id-recsys/
├── README.md            # objectif, installation, commandes, résultats
├── PLAN.md
├── requirements.txt     # versions figées
├── .gitignore           # data/, outputs/, *.npy, *.pt, *.ckpt, saved/, log*/
├── configs/             # k, niveaux, seed, chemins (YAML)
├── src/
│   ├── data.py          # 5-core, textes, split leave-last-out
│   ├── encode.py        # embeddings MiniLM
│   ├── semantic_ids.py  # residual k-means + 4e token
│   ├── analyze.py       # analyse des codes
│   ├── metrics.py       # évaluation unique pour TOUS les modèles
│   ├── baselines.py     # Pop, item-kNN, content kNN, préfixe
│   ├── generative/      # adaptation de GRID, beam search
│   └── sasrec.py        # RecBole
├── notebooks/           # exploration et figures
├── results/             # tableaux CSV et figures (versionnés)
└── report/
```

## Protocole d'évaluation (à fixer dès le jour 1)
- Tri par temps. Test = dernier item, validation = avant-dernier, train = le reste.
- Classement sur **tout le catalogue**, sans négatifs échantillonnés.
- Items déjà vus exclus, de la même façon pour tous les modèles.
- Long-tail : par exemple les 80 % d'items les moins populaires, calculés sur le train seul. Écrire la définition dans le README.
- Recall@10, NDCG@10, Recall@10 long-tail.
- SASRec : mêmes splits, exporter son top-10 et le noter avec `metrics.py`.
- Hyperparamètres choisis sur la validation, jamais sur le test.

## Planning sur 7 jours

| Jour | Travail | Terminé quand |
|---|---|---|
| 1 | Dépôt, environnement, téléchargement, textes (titre + features + description), split | Statistiques users / items / interactions affichées |
| 1 bis | Installer GRID et RecBole et faire un essai minuscule sur CPU | Les deux tournent |
| 2 | Encodage, `metrics.py`, Pop, item-kNN, content kNN | Premier tableau de résultats |
| 3 | Residual k-means, collisions, analyse des codes, recommandeur par préfixe | Figures et tableau d'analyse |
| 4 | Séquences de tokens, Transformer (GRID) : surapprendre 100 séquences, puis lancer l'entraînement de nuit | La loss baisse, le beam search sort des codes valides |
| 5 | SASRec (de nuit), évaluation du génératif | Scores sur le test |
| 6 | Extension : 4 niveaux et différents k (RQ-VAE seulement s'il reste du temps) | Tableau d'ablation |
| 7 | Rapport, README, relecture, relance propre des scripts | Tag `v1.0` |

## Détails techniques

**Residual k-means.** Le catalogue compte environ 25 000 items (à vérifier après chargement).
- k = 64 donne 262 144 codes, environ 10 fois le nombre d'items : bon point de départ.
- k = 32 donne 32 768 codes : trop juste, utile comme contre-exemple.
- k = 128 pour l'extension.
- k-means sur les embeddings normalisés, puis deux fois sur les résidus. Le 4e token numérote les items qui ont le même code.

**Analyse.** Erreur de reconstruction par niveau, taux de collision, part des paires d'items consécutifs partageant 1, 2, 3 tokens (contre des paires aléatoires), pureté des catégories au niveau 1.

**Tokens.** Un vocabulaire avec un décalage par niveau, plus un token de padding. Historique tronqué (20 items par exemple).

**Beam search.** Largeur 20, avec un arbre des préfixes existants pour masquer les codes absents du catalogue. Traiter les utilisateurs par lots.

## Risques
| Risque | Parade |
|---|---|
| GRID difficile à faire tourner sur CPU | Le tester le jour 1. Demander à l'enseignant avant de le remplacer par un petit Transformer maison, car l'énoncé demande de partir de GRID |
| Licence de GRID | La lire avant de copier son code dans un dépôt public ; citer la source |
| Conflits de versions RecBole / numpy / torch | Environnements séparés pour RecBole et GRID |
| Entraînement trop long | Mesurer une époque, puis fixer l'arrêt anticipé et la taille de batch |
| Génératif sous SASRec | C'est un résultat valable : l'analyser (long-tail, collisions) |

## Git
```bash
git init semantic-id-recsys && cd semantic-id-recsys
# ajouter README.md, PLAN.md, .gitignore
git add . && git commit -m "Initialisation du projet"
git branch -M main
git remote add origin <url-du-depot>
git push -u origin main
```
Une branche par étape (`data`, `semantic-ids`, `baselines`, `generative`), avec des commits petits et clairs. Ne jamais versionner les données ni les modèles.

## Références
- TIGER : Rajput et al., NeurIPS 2023
- GRID : https://github.com/snap-research/GRID (article : https://arxiv.org/abs/2507.22224)
- Données : https://amazon-reviews-2023.github.io/
