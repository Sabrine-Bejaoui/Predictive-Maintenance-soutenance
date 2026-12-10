# Model card — Maintenance prédictive AI4I 2020

## Usage prévu
Prototype pédagogique et outil d'aide à la décision pour une classification binaire ligne par ligne. Le modèle n'est pas un système de sécurité certifié, un contrôleur autonome, ni un estimateur de durée de vie restante.

## Données et cible
- Dataset : AI4I 2020 Predictive Maintenance, UCI ID 601.
- Taille : 10 000 observations, 14 colonnes.
- Cible : `Machine failure`.
- Défaillances : 339 (3,39 %).
- Variables d'entrée : Type, température de l'air, température du procédé, vitesse de rotation, couple et usure de l'outil.
- Exclusions : UDI, Product ID et indicateurs TWF/HDF/PWF/OSF/RNF afin d'éviter la fuite d'information.

## Modèles et stratégies comparés
- Régression logistique : sans équilibrage, `class_weight` et SMOTENC.
- Random Forest : sans équilibrage, `class_weight` et SMOTENC.
- KNN : sans équilibrage, RandomOverSampler et SMOTENC.

KNN ne prend pas en charge `class_weight`. RandomOverSampler et SMOTENC sont donc utilisés comme méthodes de rééchantillonnage dans son pipeline. Le prétraitement et le rééchantillonnage sont exécutés dans chaque fold d'entraînement uniquement.

## Protocole
- Découpage stratifié : 80 % apprentissage / 20 % test.
- Validation croisée : 5 folds stratifiés.
- Recherche des hyperparamètres : GridSearchCV sur le train.
- Sélection des configurations : F1 hors-fold calculé au seuil standard 0,5.
- Seuil ajusté : maximisation de F2 sur les prédictions hors-fold du train.
- Le jeu de test n'est jamais rééchantillonné et n'est pas utilisé pour choisir le seuil ou le modèle.

## Modèle livré
- Algorithme : **Random Forest**.
- Stratégie : **sans équilibrage**.
- Seuil de décision : **0.25**.
- Paramètres : consignés dans `artifacts/model_metadata.json`.

## Évaluation sur le jeu de test
Les quatre métriques principales sont :
- Précision : 0.6471
- Rappel : 0.8088
- F1 : 0.7190
- F2 : 0.7703

Matrice de confusion : TN=1902, FP=30, FN=13, TP=55.

## Comparaison des seuils
Pour la configuration retenue, le seuil standard 0,50 donne un rappel de 0.5294 et un F2 de 0.5769. Le seuil ajusté 0.25 donne un rappel de 0.8088 et un F2 de 0.7703. Le seuil ajusté augmente la détection des défaillances, au prix d'un nombre plus élevé de fausses alertes.

## Limites et risques
- AI4I 2020 est un benchmark simulé.
- Les scores ne garantissent pas une panne réelle et ne sont pas des probabilités calibrées.
- L'importance des variables décrit une utilité prédictive et non une causalité.
- Une validation sur les données réelles du site, une surveillance de la dérive, une revue du seuil et une supervision humaine sont nécessaires avant un usage opérationnel.
