import json
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    GROUP_COL,
    MORPH_COLS,
    RANDOM_STATE,
    TARGET_COL,
    get_project_root,
    load_clean_avonet,
)
from features_and_pipelines import build_pipeline
from split_and_baseline import create_family_holdout_split, get_scoring_dict


def get_model_configs():
    return {
        "Dummy (Most Frequent)": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": None,
        },
        "LogisticRegression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "DecisionTree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__max_depth": [5, 10, 15, None],
                "clf__min_samples_leaf": [1, 5, 10],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": [1, 5],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "HistGradientBoosting": {
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__max_depth": [5, 10, None],
                "clf__learning_rate": [0.05, 0.1],
                "clf__l2_regularization": [0.0, 1.0],
            },
        },
        "MLP": {
            "estimator": MLPClassifier(
                max_iter=500, early_stopping=True, random_state=RANDOM_STATE
            ),
            "param_grid": {
                "clf__hidden_layer_sizes": [(64,), (128, 64)],
                "clf__alpha": [0.0001, 0.01],
            },
        },
    }


def evaluate_model(model_name, config, X, y, groups, cv_name, cv, scoring):
    pipe = build_pipeline(config["estimator"], add_ratios=True, use_scaling=True)
    param_grid = config["param_grid"]
    cv_groups = groups if cv_name == "StratifiedGroupKFold" else None

    if param_grid is None:
        best_params = {}
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            groups=cv_groups,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )
    else:
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y, groups=cv_groups)
        best_params = search.best_params_

        scores = cross_validate(
            search.best_estimator_,
            X,
            y,
            cv=cv,
            groups=cv_groups,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

    return {
        "Model": model_name,
        "CV_Scheme": cv_name,
        "Tuned": param_grid is not None,
        "Macro_F1_Mean": round(scores["test_macro_f1"].mean(), 4),
        "Macro_F1_Std": round(scores["test_macro_f1"].std(), 4),
        "Train_Macro_F1_Mean": round(scores["train_macro_f1"].mean(), 4),
        "Overfit_Gap": round(
            scores["train_macro_f1"].mean() - scores["test_macro_f1"].mean(), 4
        ),
        "Weighted_F1_Mean": round(scores["test_weighted_f1"].mean(), 4),
        "Weighted_F1_Std": round(scores["test_weighted_f1"].std(), 4),
        "Macro_Prec_Mean": round(scores["test_macro_prec"].mean(), 4),
        "Macro_Rec_Mean": round(scores["test_macro_rec"].mean(), 4),
        "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
        "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
        "Best_Params": json.dumps(best_params),
    }


def main():
    root = get_project_root()
    tables_dir = root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_model, _ = load_clean_avonet()
    train_df, _ = create_family_holdout_split(df_model)

    X = train_df[MORPH_COLS]
    y = train_df[TARGET_COL]
    groups = train_df[GROUP_COL]
    scoring = get_scoring_dict()

    cv_schemes = [
        (
            "StratifiedKFold",
            StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        ),
        (
            "StratifiedGroupKFold",
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        ),
    ]

    results = []
    configs = get_model_configs()

    for cv_name, cv in cv_schemes:
        for model_name, config in configs.items():
            print(f"[RUN] {cv_name} -> {model_name} ...")
            row = evaluate_model(
                model_name, config, X, y, groups, cv_name, cv, scoring
            )
            results.append(row)

    out_path = tables_dir / "m3_model_comparison.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"[OK] Saved {len(results)} rows to {out_path}")


if __name__ == "__main__":
    main()