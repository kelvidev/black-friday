import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

import config
import data_loader
import preprocessing
import metrics
import persistence


def candidate_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=config.RANDOM_STATE),
    }


def adaptive_folds(y):
    min_count = np.min(np.bincount(y))
    return max(2, min(config.CV_FOLDS, int(min_count)))


def select_best(scores):
    return max(scores, key=lambda k: scores[k])


def train_target(df, target):
    print("\n" + "=" * 60)
    print("ALVO: {}".format(target))
    print("=" * 60)

    feature_cols = [c for c in df.columns if c not in config.TARGETS]
    X = df[feature_cols].copy()
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)

    numeric_cols, categorical_cols = preprocessing.split_feature_types(X_train)
    scaler, encoder = preprocessing.fit_transformers(X_train, numeric_cols, categorical_cols)
    X_train_t = preprocessing.transform(X_train, numeric_cols, categorical_cols, scaler, encoder)
    X_test_t = preprocessing.transform(X_test, numeric_cols, categorical_cols, scaler, encoder)

    n_splits = adaptive_folds(y_train)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)

    print("Validacao cruzada (StratifiedKFold k={}, metrica=f1_macro):".format(n_splits))
    scores = {}
    for name, model in candidate_models().items():
        cv_scores = cross_val_score(model, X_train_t, y_train, cv=cv,
                                    scoring="f1_macro", n_jobs=-1)
        scores[name] = cv_scores.mean()
        print("  {:<20} f1_macro = {:.4f} (+/- {:.4f})".format(
            name, cv_scores.mean(), cv_scores.std()))

    best_name = select_best(scores)
    print("Melhor metaestimador: {}".format(best_name))

    best_model = candidate_models()[best_name]
    best_model.fit(X_train_t, y_train)

    y_pred = best_model.predict(X_test_t)
    labels = list(label_encoder.classes_)
    results = metrics.evaluate(y_test, y_pred, labels)
    metrics.print_report(target, results)

    meta = {
        "model_name": best_name,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_cols": feature_cols,
        "cv_scores": scores,
    }
    persistence.save_pickle(best_model, config.model_path(target))
    persistence.save_pickle(scaler, config.scaler_path(target))
    persistence.save_pickle(encoder, config.encoder_path(target))
    persistence.save_pickle(label_encoder, config.label_encoder_path(target))
    persistence.save_pickle(meta, config.meta_path(target))
    return results


def run_training():
    df = data_loader.load_dataset()
    print("Dataset: {} linhas, colunas: {}".format(len(df), list(df.columns)))
    available = [t for t in config.TARGETS if t in df.columns]
    missing = [t for t in config.TARGETS if t not in df.columns]
    if missing:
        print("AVISO - alvos ausentes no CSV (verifique os nomes das colunas):", missing)
    for target in available:
        train_target(df, target)


if __name__ == "__main__":
    run_training()
