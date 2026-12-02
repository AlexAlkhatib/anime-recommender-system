# 🎌 Anime Recommender System

Notebook d'exploration et de modélisation d'un système de recommandation d'animés à partir du dataset **Anime Dataset 2023** (MyAnimeList). Le travail couvre l'analyse exploratoire, le **filtrage collaboratif** (8 algorithmes comparés), le **content-based filtering** sur les caractéristiques des animés et une **recommandation par voisins utilisateurs**.

Le notebook est conçu pour tourner de bout en bout sur Google Colab ou en local, avec un mode `QUICK_RUN` qui réduit les grilles d'hyperparamètres et échantillonne les données.

---

## 🎯 Objectif du projet

Construire et comparer plusieurs familles d'approches de recommandation sur des données réelles, très creuses :

* ✔️ **Analyse exploratoire** : qualité des données, doublons, distribution des notes, densité de la matrice utilisateur × animé, genres
* ✔️ **Filtrage collaboratif** : KNN (4 variantes), factorisation de matrice (SVD, SVD++), Slope One, Co-Clustering
* ✔️ **Content-based filtering** : similarité entre animés à partir de genres, studios, producteurs, type, durée, dates et classification
* ✔️ **Voisins utilisateurs** : recommandation par les k utilisateurs les plus proches sur la matrice de notes
* ✔️ **Évaluation** : MAE, RMSE, Cumulative Hit Rate, ARHR, User Coverage, et recommandation Top-N par utilisateur

---

## 📂 Dataset

Dataset : **Anime Dataset 2023** — Kaggle [`dbdmobile/myanimelist-dataset`](https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset), téléchargé automatiquement via `kagglehub`.

| Fichier | Contenu | Dimensions chargées |
|---|---|---|
| `anime-dataset-2023.csv` | Fiches animés : `anime_id`, `Name`, `Genres`, `Type`, `Episodes`, `Aired`, `Premiered`, `Producers`, `Studios`, `Duration`, `Rating`, `Score`, `Rank`, `Popularity`, `Members`, `Favorites`… | 24 905 × 24 |
| `users-details-2023.csv` | Profils utilisateurs MyAnimeList (`Mal ID`, `Username`, `Gender`, `Birthday`, `Location`, `Joined`, `Days Watched`, `Mean Score`, `Watching`, `Completed`…) | 731 290 × 16 |
| `users-score-2023.csv` | Notes `user_id` / `anime_id` / `rating` (1 à 10) | 24 325 191 × 5 |

> Les dimensions ci-dessus correspondent à l'exécution du notebook (`QUICK_RUN = True`). Le dataset complet reste le même ; seuls les sous-ensembles de notes utilisés pour l'entraînement sont réduits.

### Mode local

Si les CSV sont déjà présents sur la machine, il suffit de définir `DATA_DIR` vers leur dossier dans la cellule de configuration. Le notebook vérifie leur présence avant tout chargement et lève un `FileNotFoundError` explicite avec la marche à suivre.

### Prérequis Kaggle

`kagglehub.dataset_download(...)` nécessite une authentification Kaggle (token `~/.kaggle/kaggle.json` ou variables d'environnement `KAGGLE_USERNAME` / `KAGGLE_KEY`). Sur Colab, l'authentification est généralement déjà configurée ou demandée au premier téléchargement.

---

## 🧹 Prétraitement des données

### ✔️ Nettoyage et doublons

* Vérification des valeurs manquantes sur les trois datasets
* Détection des animés présents sous plusieurs `anime_id` (mêmes titres)
* Suppression des 4 fiches les moins renseignées (`54618`, `55351`, `55610`, `55582`), y compris leurs notes, via une fonction réutilisable `remove_duplicates`

### ✔️ Restriction du dataset de notes

Le dataset est extrêmement creux, d'où un filtrage avant l'entraînement :

```python
QUICK_RUN         = True
MIN_USER_RATINGS  = 50
MIN_ANIME_RATINGS = 200 if QUICK_RUN else 10_000
MAX_RATINGS       = 300_000 if QUICK_RUN else None
```

* Utilisateurs conservés : ≥ 50 notes
* Animés conservés : ≥ 200 notes (10 000 en mode complet)
* Échantillonnage reproductible plafonné à 300 000 notes (`SEED = 42`)

### ✔️ Normalisation des variables animés (Partie 3)

* **Durée** : `convert_to_minutes` gère `1 hr 25 min`, `24 min per ep`, `2 hr`, `Unknown` et les valeurs manquantes
* **Dates de diffusion** : `Aired` découpé en `Aired_start` / `Aired_end` puis converti en années
* **Saison** : `Premiered` (`spring 2013`) → année ; `UNKNOWN` → `NaN`
* **Classification** : `G`, `PG`, `PG-13`, `R`, `R+`, `Rx`, `Unknown` → entier de 0 à 6
* **Genres, producteurs, studios** : encodage multi-label via **MultiLabelBinarizer**, modalités rares regroupées sous `Other` (seuil 1 pour les genres, 10 pour producteurs et studios)
* **Type** (TV, Movie, OVA…) : **OneHotEncoder** (`handle_unknown="ignore"`)
* **Imputation** : `KNNImputer(n_neighbors=10)` sur les features numériques
* **Normalisation** : `MinMaxScaler`

---

## 🤖 Approches de recommandation

### 🔷 1. Filtrage collaboratif (Partie 2)

Bibliothèque **Surprise**, avec `Reader(rating_scale=(1, 10))` et un split 80 / 20.

| Modèle | Rôle |
|---|---|
| `KNNBasic` | KNN utilisateur sur similarité cosine |
| `KNNWithMeans` | KNN en tenant compte de la moyenne de chaque utilisateur |
| `KNNWithZScore` | KNN centré-réduit (z-score) |
| `KNNBaseline` | KNN avec biais utilisateur / item (SGD) |
| `SVD` | Factorisation de matrice par descente de gradient |
| `SVD++` | SVD avec feedbacks implicites |
| `SlopeOne` | Modèle de différence de notes entre items |
| `CoClustering` | Co-clustering utilisateurs × items |

Chaque modèle est réglé par `GridSearchCV` (MAE pour les KNN, RMSE/MAE pour les modèles de factorisation), puis évalué sur le jeu de test et sur un jeu **anti-test** (paires utilisateur/animé non observées) borné à 2 000 000 de candidats en mode `QUICK_RUN`.

### 📊 Métriques

| Métrique | Signification |
|---|---|
| **MAE** | Erreur absolue moyenne sur l'estimation des notes |
| **RMSE** | Erreur quadratique moyenne |
| **Cumulative Hit Rate** | Part des notes de test présentes dans le Top-N de leur utilisateur |
| **ARHR** | Hit rate pondéré par `1/rang` (1er résultat = poids 1) |
| **User Coverage** | Part des utilisateurs dont le Top-N contient au moins une estimation ≥ seuil (4) |

Les résultats sont rassemblés dans un DataFrame `comparison` trié par RMSE, puis visualisés (barres) sur RMSE, CHR et User Coverage.

### 🔷 2. Content-based filtering (Partie 3)

Matrice de features par animé (numériques + genres + producteurs + studios + type), puis :

```python
NearestNeighbors(n_neighbors=TOP_N, metric="euclidean")
```

Deux fonctions d'usage :

* `similar_anime(index, n)` — voisins d'un animé par sa position
* `similar_anime_by_title(titre, n)` — recherche exacte puis partielle par titre, avec message explicite si l'animé est introuvable

Chaque voisin est affiché avec un score de similarité (`100 / (1 + distance)`), son type et ses genres.

### 🔷 3. Voisins utilisateurs (Partie 4)

* Matrice `user_id × anime_id` (0 = non noté) sur les utilisateurs ayant ≥ 20 notes (`MIN_NOTES_MATRICE`)
* `NearestNeighbors` (euclidienne) sur les vecteurs de notes
* `similar_users(user_id, n)` — utilisateurs les plus proches avec distance, similarité et nombre d'animés notés
* `recommend_from_neighbours(user_id, n, k)` — animés bien notés par les k voisins, déjà vus exclus, avec note moyenne des voisins

### 🔷 Recommandation Top-N pour un utilisateur

```python
top_n_for_user(user_id, svd_model, n=TOP_N, rating_min=6)
```

Retourne un DataFrame `Titre` / `Note estimée` / `Nombre de notes`, en excluant les animés déjà notés par l'utilisateur et en ne gardant que les estimations ≥ `rating_min`.

---

## 📊 Exemples d'utilisation

```python
# Recommandations personnalisées (filtrage collaboratif)
top_n_for_user(exemple_user, svd_model, n=10, rating_min=6)

# Animés similaires (content-based)
similar_anime_by_title("Naruto", n=9)

# Voisins utilisateurs et recommandations associées
similar_users(exemple_user_matrice, n=10)
recommend_from_neighbours(exemple_user_matrice, n=10)
```

---

## 🚀 Technologies utilisées

* Python 3
* pandas / numpy
* scikit-learn (`KNNImputer`, `NearestNeighbors`, `MinMaxScaler`, `MultiLabelBinarizer`, `OneHotEncoder`, `ColumnTransformer`)
* scikit-surprise (`SVD`, `SVDpp`, `KNN*`, `SlopeOne`, `CoClustering`, `GridSearchCV`, `accuracy`)
* matplotlib / seaborn
* kagglehub (téléchargement du dataset)
* Jupyter Notebook / Google Colab

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scikit-surprise kagglehub
```

---

## ▶️ Lancer le projet

### 1. Cloner le projet

```bash
git clone https://github.com/username/anime-recommender.git
cd anime-recommender
```

### 2. Installer les dépendances

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scikit-surprise kagglehub
```

### 3. Lancer le notebook

```bash
jupyter notebook Anime_Recommender_System.ipynb
```

ou l'ouvrir directement dans Google Colab.

### 4. Exécuter

Exécuter les cellules dans l'ordre. Le notebook télécharge le dataset via `kagglehub`, charge les trois CSV, puis déroule les 4 parties. En mode `QUICK_RUN = True`, l'exécution complète prend quelques minutes ; passer à `QUICK_RUN = False` lance les grilles complètes (plusieurs heures).

---

## 📁 Structure du notebook

| Section | Contenu |
|---|---|
| **0. Configuration** | Imports, téléchargement du dataset, chemins, paramètres globaux, chargement |
| **1. Analyse exploratoire** | Animés, utilisateurs, notes, doublons, distribution des notes, densité, Top animés notés et mieux notés, genres et note moyenne par genre |
| **2. Filtrage collaboratif** | Restriction du dataset, Surprise, anti-test, métriques Top-N, 8 modèles, comparaison, recommandation Top-N |
| **3. Content-based** | Durée, dates, saison, classification, encodages multi-label, `KNNImputer`, `MinMaxScaler`, plus proches voisins |
| **4. Voisins utilisateurs** | Matrice de notes, KNN utilisateurs, recommandation par voisins |
| **Conclusion** | Récapitulatif des performances et du pipeline |

---

## 🛠️ Corrections apportées par rapport à la version d'origine

* `convert_to_minutes` : la gestion des valeurs manquantes passe **avant** le test `in`, ce qui évite `TypeError: argument of type 'float' is not iterable`
* Classification : les préfixes sont testés du plus spécifique au plus général — `if "g" in rating` classait à tort tous les `PG-13` en `G`
* `user_coverage` : division par le nombre d'utilisateurs couverts et non par `len(test)`, ce qui pouvait dépasser 100 %
* Anti-test borné (`build_capped_antitest`) au lieu de générer des centaines de millions de tuples
* Suppression effective des doublons (4 `anime_id`) dans les datasets animés **et** notes
* Top des animés mieux notés filtré à ≥ 50 notes (`MIN_NOTES_TOP`) pour éviter les animés à une seule note
* Remplacement des `user_id` codés en dur (`1`) par un utilisateur réellement présent dans les données
* Nettoyage mémoire (`gc.collect()`) après le filtrage du dataset de notes

---

## ⚠️ Limites connues

* Le notebook ne construit **pas** de modèle hybride combinant explicitement contenu et collaboratif : les deux familles sont évaluées séparément
* Les résultats dépendent fortement du filtrage : les utilisateurs et animés peu notés sont exclus
* Le mode `QUICK_RUN` ne teste qu'une seule configuration par grille (`k=20`, `min_k=3`, similarité cosine) : les scores ne sont pas ceux d'un réglage complet
* `SVD++` et `CoClustering` sont coûteux : en mode complet, l'exécution peut durer plusieurs heures
* La similarité content-based est une distance euclidienne sur des features normalisées : elle ne capture pas le sens des synopsis

---

## ✨ Améliorations futures

* Modèle **hybride** pondéré : `α × score content-based + (1-α) × score collaboratif`
* Embeddings de synopsis (**BERT / Sentence-Transformers**) pour une similarité sémantique
* Pondération dynamique des features (score, popularité, genres…)
* Modèle **LightFM** (hybride collaboratif/contenu)
* Réduction de dimension et visualisation des animés (PCA / t-SNE)
* Déploiement d'une interface via **Streamlit** ou **FastAPI**

---

## 👤 Auteur

**Alex Alkhatib**
Projet Machine Learning — Anime Recommendation System

---

## 📄 Licence

MIT License
Copyright (c) 2025 Alex Alkhatib
