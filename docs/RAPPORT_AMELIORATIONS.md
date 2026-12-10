# Rapport méthodologique — Maintenance prédictive AI4I 2020

## 1. Compréhension métier

Le projet s'inscrit dans le contexte de l'industrie 4.0. Une défaillance non anticipée peut provoquer un arrêt de production, des coûts d'intervention et des risques opérationnels. La problématique consiste à identifier les défaillances à partir des paramètres de fonctionnement d'une machine.

Il s'agit d'un problème de **classification binaire** : `Machine failure = 0` indique un fonctionnement sans défaillance observée et `Machine failure = 1` indique une défaillance.

## 2. Compréhension des données

Le dataset AI4I 2020 contient 10 000 observations et 14 colonnes. La cible comprend 339 défaillances, soit 3,39 % des observations. La classe normale représente 96,61 %.

Les variables opérationnelles utilisées sont `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]` et `Tool wear [min]`.

Les identifiants `UDI` et `Product ID` sont exclus. Les indicateurs `TWF`, `HDF`, `PWF`, `OSF` et `RNF` sont également exclus des variables explicatives car ils décrivent des modes de panne et risquent de divulguer directement des informations sur la cible.

## 3. Préparation des données

Le découpage principal est stratifié à 80 % pour l'apprentissage et 20 % pour le test, avec `random_state=42`. Il comprend 271 défaillances dans l'ensemble d'apprentissage et 68 dans l'ensemble de test.

Les variables numériques sont standardisées et `Type` est encodée en one-hot. Les transformations sont intégrées aux pipelines afin d'éviter d'apprendre les paramètres de prétraitement à partir du jeu de test.

La gestion du déséquilibre est adaptée à chaque modèle :
- **Sans équilibrage** : conservation de la distribution originale.
- **class_weight** : pondération des classes minoritaires pour la régression logistique et Random Forest.
- **RandomOverSampler** : duplication aléatoire d'observations minoritaires pour KNN.
- **SMOTENC** : génération d'exemples minoritaires synthétiques en tenant compte de la variable catégorielle `Type`.

KNN ne prend pas en charge `class_weight`. RandomOverSampler et SMOTENC permettent donc de tester deux approches de rééchantillonnage. Les méthodes sont intégrées dans les pipelines et appliquées uniquement aux sous-ensembles d'apprentissage de chaque fold. Le jeu de test conserve toujours sa distribution naturelle.

Les effectifs sur le train principal (80 %) avant traitement sont de 7 729 observations normales (96,61 %) et 271 défaillances (3,39 %). Avec SMOTENC ou RandomOverSampler, la distribution après rééchantillonnage devient 7 729 observations par classe (50 % / 50 %). Avec `class_weight`, les effectifs ne changent pas : le modèle accorde simplement un poids plus important à la classe minoritaire.

## 4. Modélisation

Trois algorithmes sont étudiés :
1. **Régression logistique** : modèle de référence linéaire adapté à la classification binaire.
2. **Random Forest** : ensemble d'arbres de décision capable de représenter des relations non linéaires.
3. **KNN** : classification fondée sur la proximité entre observations. La standardisation des variables numériques est indispensable pour rendre les distances comparables.

Les hyperparamètres et le nombre de variables retenues sont optimisés par GridSearchCV stratifié pour chaque couple modèle/stratégie. `SelectKBest(f_classif)` est inclus dans le pipeline après encodage; k est recherché parmi 4, 6 et 8. Ainsi, le prétraitement, la sélection et le rééchantillonnage sont réajustés à l'intérieur de chaque fold.

## 5. Évaluation

La validation croisée stratifiée utilise cinq folds. Les configurations sont comparées par F1 hors-fold calculé au seuil standard de 0,5. Le seuil ajusté est ensuite choisi en maximisant F2 sur les prédictions hors-fold du jeu d'apprentissage. Le jeu de test n'est utilisé ni pour sélectionner le modèle ni pour choisir le seuil.

### Comparaison des neuf configurations et règle de sélection

Les neuf expériences sont conservées : trois modèles et trois stratégies adaptées à chaque algorithme. Les expériences sans équilibrage sont affichées comme références descriptives; elles sont exclues de la sélection finale.

Les cinq métriques rapportées sont Accuracy, Precision, Recall, F1-score et F2-score. Compte tenu du taux de panne de 3,39 %, l'Accuracy ne suffit pas à juger la qualité du détecteur. Le F2 accorde davantage de poids au rappel, ce qui correspond à l'objectif de limiter les pannes manquées.

La sélection finale est restreinte aux six configurations équilibrées (`class_weight`, `SMOTENC` ou `RandomOverSampler`, selon l'algorithme). Le critère principal est le F2 hors-fold sur le train; le Recall puis la Precision servent de critères de départage. Le seuil est optimisé exclusivement sur les prédictions hors-fold du train. Le jeu de test reste intact et n'intervient ni dans la sélection des variables, ni dans l'optimisation, ni dans le choix du seuil.

**Important — résultats à recalculer :** les chiffres du précédent artefact et les tableaux historiques décrivent l'ancienne pipeline, dont la sélection finale pouvait retenir une expérience sans équilibrage. Ils ne doivent pas être présentés comme résultats de la version méthodologique corrigée. Exécuter `python experiments.py` pour générer les nouveaux résultats, le seuil, le pipeline final et les métadonnées cohérentes. Aucun résultat corrigé n'est anticipé ou inventé dans ce rapport.

### Sensibilité aux trois découpages

Les découpages stratifiés 80/20, 75/25 et 70/30 sont conservés. 80/20 maximise la quantité de données disponible pour apprendre; 75/25 et 70/30 augmentent le nombre d'exemples de panne dans le test et rendent l'estimation des métriques de test potentiellement moins dépendante d'un petit nombre de cas, au prix d'un apprentissage sur moins d'observations. Les proportions de classe restent proches grâce à la stratification. Cette analyse mesure la sensibilité au découpage; elle ne sert pas à choisir a posteriori le split donnant le meilleur résultat.

## 6. Déploiement et valorisation

Le pipeline final est exporté dans `artifacts/final_model.joblib`. Les métadonnées, le seuil et les métriques sont consignés dans `artifacts/model_metadata.json`. L'application Streamlit comprend :
- une vue d'ensemble du dataset ;
- une exploration des variables et de la qualité des données ;
- une page de performance avec matrice de confusion, courbes et comparaison des seuils ;
- une comparaison des neuf configurations ;
- un diagnostic interactif à partir des paramètres d'une machine ;
- une analyse de l'importance des variables par permutation.

Le score affiché correspond à la sortie du modèle et ne doit pas être interprété comme une probabilité calibrée du risque réel.

## Limites et conditions d'utilisation

AI4I 2020 est un dataset simulé. Les résultats ne garantissent pas les mêmes performances sur une installation industrielle réelle. Le modèle n'est ni un système certifié de sécurité, ni un modèle de durée de vie restante. Une utilisation opérationnelle nécessite une validation sur des données réelles du site, un contrôle de la qualité des capteurs, une surveillance de la dérive, une revue du seuil selon les coûts métier et une supervision humaine.
