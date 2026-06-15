import pandas as pd

import config
import preprocessing
import persistence


def load_artifacts(target):
    model = persistence.load_pickle(config.model_path(target))
    scaler = persistence.load_pickle(config.scaler_path(target))
    encoder = persistence.load_pickle(config.encoder_path(target))
    label_encoder = persistence.load_pickle(config.label_encoder_path(target))
    meta = persistence.load_pickle(config.meta_path(target))
    return model, scaler, encoder, label_encoder, meta


def predict_one(sample, target):
    model, scaler, encoder, label_encoder, meta = load_artifacts(target)
    X = pd.DataFrame([sample])
    for col in meta["feature_cols"]:
        if col not in X.columns:
            X[col] = 0
    X = X[meta["feature_cols"]]
    X_t = preprocessing.transform(X, meta["numeric_cols"], meta["categorical_cols"], scaler, encoder)
    proba = model.predict_proba(X_t)[0]
    idx = proba.argmax()
    label = label_encoder.inverse_transform([idx])[0]
    return label, proba[idx]


def demo(samples):
    for i, sample in enumerate(samples):
        print("\n" + "-" * 60)
        print("Venda {}:".format(i + 1))
        for k, v in sample.items():
            print("  {}: {}".format(k, v))
        for target in config.TARGETS:
            try:
                label, score = predict_one(sample, target)
                print("  -> {:<18}: {:<22} (certeza {:.1%})".format(target, str(label), score))
            except FileNotFoundError:
                print("  -> {:<18}: modelo nao treinado".format(target))


def build_samples():
    return [
        {"gender": "F", "occupation": "student", "city_category": "A",
         "purchase_amount": 120.0, "quantity": 1, "discount": 0.15},
        {"gender": "M", "occupation": "engineer", "city_category": "B",
         "purchase_amount": 890.0, "quantity": 3, "discount": 0.30},
        {"gender": "F", "occupation": "retired", "city_category": "C",
         "purchase_amount": 45.0, "quantity": 2, "discount": 0.05},
    ]


if __name__ == "__main__":
    demo(build_samples())
