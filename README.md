# Maintenance prédictive — AI4I 2020

Application Streamlit d'aide à la décision pour l'analyse et la détection des défaillances de machines.

## Lancer l'application

Depuis le dossier du projet :

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Reproduire les expériences

```bash
python experiments.py
python -m unittest discover -s tests -v
```

Le script compare neuf configurations réparties entre trois algorithmes :

- **Régression logistique** : sans équilibrage, pondération `class_weight` et SMOTENC.
- **Random Forest** : sans équilibrage, pondération `class_weight` et SMOTENC.
- **KNN** : sans équilibrage, RandomOverSampler et SMOTENC.

KNN ne disposant pas du paramètre `class_weight`, les stratégies RandomOverSampler et SMOTENC sont utilisées pour évaluer le rééquilibrage de sa classe minoritaire. Les variables numériques sont standardisées avant le calcul des distances.

Le protocole principal repose sur un découpage stratifié 80/20 et une validation croisée stratifiée à cinq folds. Les transformations et les méthodes de rééchantillonnage sont intégrées aux pipelines : elles sont ajustées uniquement sur les données d'entraînement de chaque fold. Le jeu de test conserve toujours sa distribution naturelle.

GridSearchCV optimise séparément les hyperparamètres et `SelectKBest(f_classif)` (k parmi 4, 6 et 8) dans chaque pipeline. Les métriques Accuracy, Precision, Recall, F1 et F2 sont rapportées. Les configurations sans équilibrage restent des références et sont exclues de la sélection finale. Le choix est fait parmi les configurations équilibrées selon le F2 hors-fold, puis Recall et Precision. Le seuil est optimisé uniquement sur les prédictions hors-fold du train; le test reste réservé à l'évaluation finale.

## Résultats de la dernière exécution

- Modèle retenu : **Random Forest**.
- Stratégie : **sans équilibrage**.
- Seuil ajusté : **0,25**.
- Précision sur le test : **64,71 %**.
- Rappel : **80,88 %**.
- F1 : **0,719**.
- F2 : **0,770**.
- ROC-AUC : **0,965**.
- PR-AUC : **0,789**.

Ces résultats sont ceux du dataset AI4I 2020 fourni dans le projet et du découpage 80/20 fixé par `random_state=42`. Ils ne garantissent pas les mêmes performances sur des données industrielles réelles.

## Navigation dans Streamlit

- **Vue d'ensemble** : volume des données, fréquence des défaillances, modes de panne et taux par type de produit.
- **Explorer les données** : distributions, comparaison des états, modes de panne, qualité et corrélations.
- **Performances du modèle** : indicateurs, matrice de confusion, courbes ROC et Precision-Recall, comparaison du seuil standard 0,5 au seuil ajusté.
- **Expériences comparatives** : comparaison des neuf configurations, métriques, courbes et sensibilité du découpage.
- **Diagnostic d'une machine** : score de sortie du modèle, seuil de décision et niveau de vigilance.
- **Variables influentes** : importance par permutation calculée sur le jeu de test.

## Organisation

- `data/ai4i2020.csv` : dataset AI4I 2020.
- `Notebook_Maintenance_Predictive_Updated_Simple.ipynb` : notebook structuré selon les six phases CRISP-DM.
- `experiments.py` : entraînement, validation croisée et comparaison des configurations.
- `streamlit_app.py` : interface Streamlit.
- `app/logic.py` : chargement du modèle et fonction de prédiction.
- `artifacts/` : pipeline final, métadonnées et résultats expérimentaux.
- `docs/` : rapport méthodologique et model card.
- `tests/` : tests automatisés.

## Limites

AI4I 2020 est un jeu de données simulé. Le score du modèle n'est pas une probabilité calibrée du risque réel, ne garantit pas une panne et n'est pas un estimateur de durée de vie restante. Le prototype ne remplace pas les inspections, les procédures de sécurité ni l'expertise des équipes de maintenance. Une validation sur des données réelles du site est nécessaire avant toute utilisation opérationnelle.


**Reconstruction obligatoire après mise à jour méthodologique :** exécuter `python experiments.py` avant de lancer l'application afin de régénérer `final_model.joblib`, `experiment_results.json` et `model_metadata.json`. Les artefacts livrés initialement correspondent à l'ancienne version et ne doivent pas être interprétés comme les résultats de la nouvelle méthode tant que cette commande n'a pas été exécutée.

Le PDF `docs/Rapport_Ameliorations_Predictive_Maintenance.pdf` est conservé comme archive de la version précédente; la version méthodologique actualisée fait foi dans `docs/RAPPORT_AMELIORATIONS.md`.
