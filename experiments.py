"""Entraînement reproductible des modèles de maintenance prédictive AI4I 2020."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
import imblearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, roc_curve, precision_recall_curve
)

ROOT = Path(__file__).resolve().parent
TARGET = "Machine failure"
NUMERIC = [
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
]
CATEGORICAL = ["Type"]
EXCLUDED = ["UDI", "Product ID", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"]
MODEL_NAMES = ["Régression logistique", "Random Forest", "KNN"]
STRATEGIES_BY_MODEL = {
    "Régression logistique": ["sans équilibrage", "class_weight", "SMOTENC"],
    "Random Forest": ["sans équilibrage", "class_weight", "SMOTENC"],
    "KNN": ["sans équilibrage", "RandomOverSampler", "SMOTENC"],
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_pipeline(model_name, strategy):
    """Construit le prétraitement, le rééquilibrage éventuel et le modèle dans une pipeline anti-fuite."""
    if model_name not in MODEL_NAMES or strategy not in STRATEGIES_BY_MODEL[model_name]:
        raise ValueError(f"Stratégie '{strategy}' non disponible pour {model_name}.")

    if strategy == "SMOTENC":
        before = ColumnTransformer([
            ("numerique", StandardScaler(), NUMERIC),
            ("type", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)
        ], remainder="drop", verbose_feature_names_out=False)
        after = ColumnTransformer([
            ("numerique", "passthrough", list(range(len(NUMERIC)))),
            ("type", OneHotEncoder(handle_unknown="ignore"), [len(NUMERIC)])
        ], remainder="drop")
        sampler = SMOTENC(
            categorical_features=[len(NUMERIC)],
            sampling_strategy=1.0,
            random_state=42,
            k_neighbors=5
        )
        steps = [
            ("preparation_avant_smote", before),
            ("reequilibrage", sampler),
            ("encodage_final", after)
        ]
    else:
        prep = ColumnTransformer([
            ("numerique", StandardScaler(), NUMERIC),
            ("type", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
        ], remainder="drop")
        steps = [("pretraitement", prep)]
        if strategy == "RandomOverSampler":
            steps.append(("reequilibrage", RandomOverSampler(random_state=42)))

    if strategy == "class_weight":
        weights = "balanced"
    else:
        weights = None

    if model_name == "Régression logistique":
        estimator = LogisticRegression(class_weight=weights, max_iter=2500, random_state=42)
        grid = {"modele__C": [0.1, 1.0, 10.0], "selection__k": [4, 6, 8]}
    elif model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=100, class_weight=weights,
            random_state=42, n_jobs=-1
        )
        grid = {
            "modele__max_depth": [None, 10],
            "modele__min_samples_leaf": [1, 3],
            "selection__k": [4, 6, 8]
        }
    else:
        estimator = KNeighborsClassifier(n_jobs=-1)
        grid = {
            "modele__n_neighbors": [5, 11, 21],
            "modele__weights": ["uniform", "distance"],
            "selection__k": [4, 6, 8]
        }

    # La sélection est ajustée dans chaque fold, après encodage/rééchantillonnage.
    steps.append(("selection", SelectKBest(score_func=f_classif)))
    steps.append(("modele", estimator))
    pipeline = ImbPipeline(steps) if strategy in ("SMOTENC", "RandomOverSampler") else SkPipeline(steps)
    return pipeline, grid


def calculate_metrics(y_true, scores, threshold):
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }


def choose_threshold(y_true, oof_scores):
    """Choisit le seuil maximisant F2 sur les seules prédictions hors-fold du train."""
    candidates = np.unique(np.quantile(oof_scores, np.linspace(0.01, 0.99, 199)))
    f2_values = [
        fbeta_score(y_true, (oof_scores >= threshold).astype(int), beta=2, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(f2_values))])


def class_distribution(counts):
    """Retourne les effectifs et pourcentages des deux classes."""
    total = int(sum(counts.values()))
    return {
        str(label): {
            "count": int(counts.get(label, 0)),
            "percentage": float(counts.get(label, 0) / total * 100) if total else 0.0
        }
        for label in (0, 1)
    }


def expected_resampled_counts(y_train, strategy):
    """Distribution après rééquilibrage sur le train complet (stratégie 1:1)."""
    counts = y_train.value_counts().to_dict()
    before = {0: int(counts.get(0, 0)), 1: int(counts.get(1, 0))}
    after = before.copy()
    if strategy in ("RandomOverSampler", "SMOTENC"):
        majority_count = max(before.values())
        after = {0: majority_count, 1: majority_count}
    return class_distribution(before), class_distribution(after)


def _json_safe(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Type non sérialisable : {type(value)}")


def main():
    df = pd.read_csv(ROOT / "data" / "ai4i2020.csv")
    X = df.drop(columns=EXCLUDED)
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    initial_counts = y.value_counts().sort_index()
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()

    results = []
    fitted_models = {}
    for model_name in MODEL_NAMES:
        for strategy in STRATEGIES_BY_MODEL[model_name]:
            print(f"Optimisation et évaluation : {model_name} / {strategy}", flush=True)
            pipeline, grid = make_pipeline(model_name, strategy)
            search = GridSearchCV(
                estimator=pipeline, param_grid=grid, scoring="f1",
                cv=CV, n_jobs=1, refit=True, error_score="raise"
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_

            # OOF scores sur le train uniquement : seuil déterminé sans consulter le test.
            oof_raw = cross_val_predict(
                best_model, X_train, y_train,
                cv=CV, method="predict_proba", n_jobs=1
            )
            oof_scores = oof_raw[:, 1]
            threshold = choose_threshold(y_train.to_numpy(), oof_scores)
            cv_metrics = calculate_metrics(y_train.to_numpy(), oof_scores, threshold)

            test_scores = best_model.predict_proba(X_test)[:, 1]
            metrics = calculate_metrics(y_test, test_scores, threshold)
            standard_metrics = calculate_metrics(y_test, test_scores, 0.5)
            fpr, tpr, _ = roc_curve(y_test, test_scores)
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_scores)

            distribution_before, distribution_after = expected_resampled_counts(y_train, strategy)
            row = {
                "model": model_name,
                "strategy": strategy,
                "is_balanced": strategy != "sans équilibrage",
                "class_distribution_before": distribution_before,
                "class_distribution_after": distribution_after,
                "cv_accuracy": cv_metrics["accuracy"],
                "cv_precision": cv_metrics["precision"],
                "cv_recall": cv_metrics["recall"],
                "cv_f1_oof": cv_metrics["f1"],
                "cv_f2_oof": cv_metrics["f2"],
                "best_params": search.best_params_,
                **metrics,
                "standard_metrics": standard_metrics,
                "confusion_matrix": [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                "roc_curve": {"fpr": [float(v) for v in fpr], "tpr": [float(v) for v in tpr]},
                "pr_curve": {
                    "recall": [float(v) for v in recall_curve],
                    "precision": [float(v) for v in precision_curve]
                }
            }
            results.append(row)
            fitted_models[f"{model_name} | {strategy}"] = best_model

    table = pd.DataFrame(results)
    # Les expériences sans équilibrage restent des références descriptives uniquement.
    balanced_table = table[table["is_balanced"]].copy()
    if balanced_table.empty:
        raise RuntimeError("Aucune configuration équilibrée disponible pour la sélection finale.")
    selected = balanced_table.sort_values(
        ["cv_f2_oof", "cv_recall", "cv_precision"], ascending=False
    ).iloc[0]
    selected_key = f"{selected['model']} | {selected['strategy']}"
    final_model = fitted_models[selected_key]
    final_threshold = float(selected["threshold"])

    split_sensitivity = []
    for test_size in [0.20, 0.25, 0.30]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        split_pipeline, _ = make_pipeline(str(selected["model"]), str(selected["strategy"]))
        split_pipeline.set_params(**selected["best_params"])
        split_oof = cross_val_predict(
            split_pipeline, X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=1
        )[:, 1]
        split_threshold = choose_threshold(y_tr.to_numpy(), split_oof)
        split_fitted = split_pipeline.fit(X_tr, y_tr)
        split_scores = split_fitted.predict_proba(X_te)[:, 1]
        split_metrics = calculate_metrics(y_te, split_scores, split_threshold)
        split_sensitivity.append({
            "train_percent": int((1 - test_size) * 100),
            "test_percent": int(test_size * 100),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "train_failures": int(y_tr.sum()),
            "test_failures": int(y_te.sum()),
            "train_failure_rate": float(y_tr.mean()),
            "test_failure_rate": float(y_te.mean()),
            "threshold": split_threshold,
            **split_metrics
        })

    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump(final_model, artifact_dir / "final_model.joblib", compress=3)

    payload = {
        "dataset": {
            "rows": int(len(df)), "columns": int(df.shape[1]),
            "failures": int(y.sum()), "failure_rate": float(y.mean()),
            "initial_distribution": {"0": int(initial_counts.get(0, 0)), "1": int(initial_counts.get(1, 0))},
            "train_distribution_80_20": {"0": int(train_counts.get(0, 0)), "1": int(train_counts.get(1, 0))},
            "test_distribution_80_20": {"0": int(test_counts.get(0, 0)), "1": int(test_counts.get(1, 0))}
        },
        "models": results,
        "split_sensitivity": split_sensitivity,
        "selected_model": str(selected["model"]),
        "selected_strategy": str(selected["strategy"]),
        "selection_rule": "Configurations équilibrées uniquement; maximisation du F2 hors-fold, départage par Recall puis Precision.",
        "threshold": final_threshold,
        "selected_metrics": {
            key: selected[key] for key in [
                "accuracy", "precision", "recall", "f1", "f2", "tn", "fp", "fn", "tp"
            ]
        },
        "best_params": selected["best_params"],
        "feature_columns": list(X.columns),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "random_state": 42,
        "cv_folds": 5,
        "sklearn_version": sklearn.__version__,
        "imblearn_version": imblearn.__version__,
        "methodology": {
            "model_selection": "GridSearchCV stratifié par modèle et stratégie; SelectKBest(f_classif) et son k (4, 6 ou 8) sont optimisés dans le pipeline. La sélection finale est restreinte aux stratégies équilibrées et classée par F2 hors-fold, puis Recall et Precision.",
            "threshold_selection": "Seuil optimisé uniquement sur les scores hors-fold du train par maximisation de F2; le test reste réservé à l’évaluation finale. Les métriques au seuil 0.5 sont conservées comme référence.",
            "test_set": "Jeu de test jamais rééchantillonné et utilisé uniquement pour l'évaluation finale.",
            "knn_balancing": "KNN évalué sans équilibrage, avec RandomOverSampler et avec SMOTENC. Les deux rééchantillonnages sont exécutés uniquement dans les folds d'entraînement.",
            "smotenc": "SMOTENC cible une distribution équilibrée sur les données d'entraînement uniquement."
        },
        "limitations": [
            "AI4I 2020 est un jeu de données simulé et ne représente pas un historique réel de production.",
            "Les scores ne constituent pas une garantie de panne ni une probabilité calibrée du risque réel.",
            "Le choix du seuil dépend des coûts opérationnels des fausses alertes et des défaillances manquées.",
            "La sélection repose sur la validation croisée du train; le jeu de test est réservé à l'évaluation finale."
        ]
    }
    (artifact_dir / "experiment_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_safe), encoding="utf-8"
    )

    metadata = {
        "model_name": payload["selected_model"], "strategy": payload["selected_strategy"],
        "threshold": final_threshold, "best_params": payload["best_params"],
        "feature_columns": list(X.columns), "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL, "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)), "random_state": 42, "cv_folds": 5,
        "sklearn_version": sklearn.__version__, "imblearn_version": imblearn.__version__,
        "artifact_metrics": payload["selected_metrics"],
        "reproducibility_note": "Modèle retenu selon le F1 hors-fold calculé sur le train. Le seuil est déterminé sans utiliser le jeu de test."
    }
    (artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_safe), encoding="utf-8"
    )

    print("\nComparaison des neuf configurations")
    print(table[["model", "strategy", "accuracy", "precision", "recall", "f1", "f2", "cv_f2_oof"]].to_string(index=False))
    print(f"\nModèle retenu : {selected_key} | seuil : {final_threshold:.4f}")


if __name__ == "__main__":
    main()
