# Notes de mise à jour — interface Streamlit

Cette révision conserve la structure générale, les six pages, la palette et le style de l'interface existante. Les changements fonctionnels et visuels sont les suivants :

1. Conservation des trois algorithmes : Régression logistique, Random Forest et KNN.
2. Ajout des stratégies de rééquilibrage adaptées à chaque algorithme : `class_weight` et SMOTENC pour les deux premiers ; RandomOverSampler et SMOTENC pour KNN.
3. Remplacement des noms techniques des stratégies par des libellés explicites dans les sélecteurs et les graphiques.
4. Suppression de l'encadré qui exposait les hyperparamètres et les paramètres internes sous forme de dictionnaire.
5. Ajout du tableau comparant le seuil standard 0,50 au seuil ajusté, sur les mêmes scores du jeu de test.
6. Conservation des matrices de confusion, courbes ROC et Precision-Recall, graphiques comparatifs et analyse de sensibilité des découpages.
7. Le diagnostic précise que le score est une sortie du modèle et qu'un résultat faible ne garantit pas l'absence de panne.

## Précautions méthodologiques

- Le découpage principal est stratifié à 80/20 et la validation croisée utilise cinq folds.
- Le prétraitement et le rééchantillonnage sont intégrés aux pipelines et appliqués uniquement aux données d'entraînement de chaque fold.
- KNN ne prend pas en charge `class_weight` ; RandomOverSampler et SMOTENC sont donc évalués pour ce modèle.
- Le seuil ajusté est déterminé par maximisation de F2 sur les prédictions hors-fold du train. Le test n'est pas utilisé pour sélectionner le seuil.
- Le jeu de test conserve sa distribution d'origine.
- Les découpages 75/25 et 70/30 restent des analyses de sensibilité et ne servent pas à sélectionner le modèle final.
