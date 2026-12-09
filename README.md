# TP Streamlit : Bank Marketing - Machine Learning

Application web qui analyse les données d'une campagne marketing bancaire et prédit si un client va souscrire à un dépôt à terme.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure

```
TP_BankMarketing/
├── app.py            # toute l'application (une section par exercice)
├── data/
│   └── bank-full.csv # données UCI Bank Marketing (séparateur ;)
├── requirements.txt
└── README.md
```

Le menu à gauche donne accès aux 6 pages : **Accueil, Données, Visualisation, Apprentissage, Évaluation, Prédiction**.

## Comment ça marche

1. **Données** : `pd.read_csv(..., sep=";")`, puis `head`, `shape`, `describe`, `isnull`, et un slider pour filtrer par âge.
2. **Visualisation** : 4 graphiques Plotly (camembert, histogramme, barres, boîtes).
3. **Prétraitement** : 7 variables (`age, balance, job, marital, education, housing, loan`). La cible `y` est convertie en 0/1. Les numériques passent par un `StandardScaler`, les catégorielles par un `OneHotEncoder`. Split 80 / 20 stratifié.
4. **Apprentissage** : on choisit un modèle et son hyperparamètre (C, max_depth ou n_estimators). Un `Pipeline` relie le prétraitement au modèle. Les modèles entraînés sont gardés dans `st.session_state`.
5. **Évaluation** : accuracy, precision, recall, F1, matrice de confusion et graphique de comparaison.
6. **Prédiction** : un formulaire construit un DataFrame d'un seul client, puis `predict` et `predict_proba` donnent la réponse et la probabilité.

## Réponses aux questions

### Exercice 2 : les données
- **45 211 clients**, 17 colonnes.
- Variables **numériques** : age, balance, day, duration, campaign, pdays, previous.
- Variables **catégorielles** : job, marital, education, default, housing, loan, contact, month, poutcome, y.
- **11,7 %** des clients ont souscrit.

### Exercice 3 : les graphiques
- La classe majoritaire est **« no »** (88,3 %). Les données sont très déséquilibrées.
- Les professions qui souscrivent le plus : **étudiants (28,7 %)** et **retraités (22,8 %)**.
- Oui : les souscripteurs ont en général un solde plus élevé (médiane ≈ 733 € contre 417 € pour les non-souscripteurs).

### Exercice 4 : pourquoi séparer train et test ?
Pour évaluer le modèle sur des clients qu'il **n'a jamais vus**. Si on le testait sur ses données d'entraînement, il pourrait avoir appris « par cœur » et paraître meilleur qu'il ne l'est. Pour la même raison, le scaler et l'encodeur n'apprennent que sur le train (c'est le rôle du `Pipeline`).

### Exercice 6 : résultats (paramètres par défaut : C=1, max_depth=5, n_estimators=100)

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Régression logistique | 0,883 | 0,000 | 0,000 | 0,000 |
| Arbre de décision | 0,883 | 1,000 | 0,001 | 0,002 |
| Forêt aléatoire | 0,876 | 0,449 | 0,262 | 0,331 |

- **Meilleure accuracy** : régression logistique et arbre (0,883).
- **Meilleur F1-score** : forêt aléatoire (0,331).
- **Pourquoi l'accuracy seule ne suffit pas** : 88 % des clients répondent « non ». Un modèle qui répond **toujours « non »** obtient donc 88 % d'accuracy sans rien avoir appris. C'est exactement ce que fait la régression logistique ici : son recall est de 0, elle ne trouve aucun souscripteur.
- **Modèle retenu : la forêt aléatoire**. C'est le seul modèle qui détecte vraiment des souscripteurs (meilleur recall et meilleur F1), alors que c'est justement ce que la banque cherche.

Avec seulement 7 variables (sans `duration`, `poutcome`, etc.), la prédiction reste difficile. Les scores sont modestes, ce qui est normal.
