import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def split_feature_types(X):
    numeric_cols = list(X.select_dtypes(include=["number"]).columns)
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def fit_transformers(X, numeric_cols, categorical_cols):
    scaler = None
    encoder = None
    if numeric_cols:
        scaler = StandardScaler()
        scaler.fit(X[numeric_cols])
    if categorical_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(X[categorical_cols])
    return scaler, encoder


def transform(X, numeric_cols, categorical_cols, scaler, encoder):
    parts = []
    if numeric_cols and scaler is not None:
        num = scaler.transform(X[numeric_cols])
        parts.append(pd.DataFrame(num, columns=numeric_cols, index=X.index))
    if categorical_cols and encoder is not None:
        cat = encoder.transform(X[categorical_cols])
        names = encoder.get_feature_names_out(categorical_cols)
        parts.append(pd.DataFrame(cat, columns=names, index=X.index))
    return pd.concat(parts, axis=1)
